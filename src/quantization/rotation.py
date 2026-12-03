import functools

import torch

from quantization.lpe_bsr import quantize_weight

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


# ---------------------------------------------------------------- rotations
@functools.lru_cache(maxsize=None)
def hadamard(n, device):
    """Normalized Sylvester Hadamard matrix (n must be a power of two). Do not modify in place."""
    if n <= 0 or n & (n - 1):
        raise ValueError(f"Hadamard size must be a power of two, got {n}")
    h = torch.ones(1, 1, device=device)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return h / n ** 0.5


def random_signs(shape, generator, device):
    s = torch.randint(0, 2, shape, generator=generator).float() * 2 - 1
    return s.to(device)


def random_orthogonal(n, generator, device):
    """Haar-random orthogonal n x n matrix (QR of a Gaussian matrix, sign-fixed)."""
    a = torch.randn(n, n, generator=generator, dtype=torch.float64)
    q, r = torch.linalg.qr(a)
    return (q * torch.sign(torch.diagonal(r))).float().contiguous().to(device)


def random_hadamard(n, generator, device):
    """diag(s) H_n for n = 2^k; diag(s) (O_m kron H_{n/m}) for n = m * 2^k (m odd)."""
    m = n
    while m % 2 == 0:
        m //= 2
    base = hadamard(n // m, device)
    if m > 1:
        base = torch.kron(random_orthogonal(m, generator, device), base)
    return random_signs((n,), generator, device)[:, None] * base


# ---------------------------------------------------------------- snapshots
def save_rotation_extras(model, device="cpu"):
    """Original embed / lm_head / RMSNorm weights (rotation changes them). Call once, before any member."""
    m = model.model
    if model.lm_head.weight.data_ptr() == m.embed_tokens.weight.data_ptr():
        raise ValueError("Tied embeddings are not supported")
    copy = lambda t: t.detach().to(device, copy=True)
    extras = {
        "embed": copy(m.embed_tokens.weight),
        "lm_head": copy(model.lm_head.weight),
        "final_norm": copy(m.norm.weight),
    }
    for i, layer in enumerate(m.layers):
        extras[f"{i}.input_norm"] = copy(layer.input_layernorm.weight)
        extras[f"{i}.post_norm"] = copy(layer.post_attention_layernorm.weight)
    return extras


# ---------------------------------------------------------------- member
@torch.no_grad()
def make_rotation_member(model, originals, extras, bits, seed=0, rounding="rtn",
                         rotate_residual=True, rotate_vo=True, online_o=True, online_down=True):
    """Build one QuaRot-style member in place from the ORIGINAL weights.

    bits=None: rotations only, no rounding -> must reproduce the FP model (sanity test).
    """
    model.eval()
    cfg = model.config
    dev = model.lm_head.weight.device
    n_heads, n_kv = cfg.num_attention_heads, cfg.num_key_value_heads
    head_dim = getattr(cfg, "head_dim", None) or cfg.hidden_size // n_heads

    rot_gen = torch.Generator().manual_seed(seed)              # rotations
    round_gen = torch.Generator().manual_seed(10_000 + seed)   # only used by BSR

    get = lambda key: extras[key].to(dev, torch.float32)
    orig = lambda name: originals[name].to(dev, torch.float32)

    def finish(module, w, r_in=None):
        """Quantize (optionally in the rotated input basis r_in) and write into the model."""
        if bits is not None:
            if r_in is None:
                w = quantize_weight(w, bits, rounding, round_gen).float()
            else:
                w = quantize_weight(w @ r_in, bits, rounding, round_gen).float() @ r_in.T
        module.weight.copy_(w.to(module.weight.dtype))

    Q = random_hadamard(cfg.hidden_size, rot_gen, dev) if rotate_residual else None

    # embeddings and lm_head: rotated / norm-fused, never quantized
    embed = get("embed")
    head = get("lm_head") * get("final_norm")[None, :]
    if Q is not None:
        embed, head = embed @ Q, head @ Q
    model.model.embed_tokens.weight.copy_(embed)
    model.lm_head.weight.copy_(head)
    model.model.norm.weight.fill_(1.0)
    del embed, head

    R_o = torch.kron(hadamard(n_heads, dev), torch.eye(head_dim, device=dev)) if online_o else None

    for i, layer in enumerate(model.model.layers):
        p = f"model.layers.{i}."
        attn, mlp = layer.self_attn, layer.mlp
        g_in, g_post = get(f"{i}.input_norm"), get(f"{i}.post_norm")
        layer.input_layernorm.weight.fill_(1.0)
        layer.post_attention_layernorm.weight.fill_(1.0)

        # per-KV-head rotations R_h = diag(s_h) H_d, shape (n_kv, d, d)
        R_vo = None
        if rotate_vo:
            R_vo = random_signs((n_kv, head_dim), rot_gen, dev)[:, :, None] * hadamard(head_dim, dev)

        # q, k, v read the residual stream
        for nm in ("q_proj", "k_proj", "v_proj"):
            w = orig(p + "self_attn." + nm) * g_in[None, :]
            if Q is not None:
                w = w @ Q
            if nm == "v_proj" and R_vo is not None:              # V'_h = R_h V_h
                w = torch.bmm(R_vo, w.view(n_kv, head_dim, -1)).reshape(-1, w.shape[1])
            finish(getattr(attn, nm), w)

        # o writes the residual stream
        w = orig(p + "self_attn.o_proj")                         # (hidden, n_heads * d)
        if R_vo is not None:                                     # O'_j = O_j R_h^T
            R_q = R_vo.repeat_interleave(n_heads // n_kv, dim=0)  # same grouping as HF repeat_kv
            w = torch.einsum("ohd,hed->ohe", w.view(w.shape[0], n_heads, head_dim), R_q)
            w = w.reshape(w.shape[0], -1)
        if Q is not None:
            w = Q.T @ w
        finish(attn.o_proj, w, r_in=R_o)

        # gate, up read the residual stream
        for nm in ("gate_proj", "up_proj"):
            w = orig(p + "mlp." + nm) * g_post[None, :]
            if Q is not None:
                w = w @ Q
            finish(getattr(mlp, nm), w)

        # down writes the residual stream; its input gets QuaRot's online Hadamard
        w = orig(p + "mlp.down_proj")
        if Q is not None:
            w = Q.T @ w
        R_down = random_hadamard(w.shape[1], rot_gen, dev) if online_down else None
        finish(mlp.down_proj, w, r_in=R_down)