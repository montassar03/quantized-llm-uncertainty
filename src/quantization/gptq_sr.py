"""GPTQ (Frantar et al., 2023; github.com/IST-DASLab/gptq) with optional Bernoulli stochastic rounding.

Follows the original implementation (gptq.py `fasterquant`, llama.py `llama_sequential`) with the
settings its README recommends for LLaMA: --true-sequential and --act-order. TF32 is disabled as
in the original. Difference by design: the same symmetric per-output-channel INT-B grid as LPE-BSR
(the original defaults to an asymmetric grid), so the only difference to LPE-BSR is GPTQ's
error compensation. Each member is built from the original weights with its own seed.
"""
import torch
import torch.nn as nn

from quantization.common import restore_original_weights

torch.backends.cuda.matmul.allow_tf32 = False   # as in the original gptq.py
torch.backends.cudnn.allow_tf32 = False

# true-sequential order within a Llama block (original llama.py); each group shares one input
TRUE_SEQUENTIAL = [
    ["self_attn.k_proj", "self_attn.v_proj", "self_attn.q_proj"],
    ["self_attn.o_proj"],
    ["mlp.up_proj", "mlp.gate_proj"],
    ["mlp.down_proj"],
]


def _round(x: torch.Tensor, mode: str, generator: torch.Generator | None) -> torch.Tensor:
    """Round values given in grid units: nearest (rtn) or Bernoulli stochastic (sr)."""
    if mode == "rtn":
        return torch.round(x)
    if mode == "sr":
        low = torch.floor(x)
        u = torch.rand(x.shape, generator=generator).to(x.device)   # CPU generator: reproducible
        return low + (u < x - low).float()
    raise ValueError(f"unknown mode: {mode}")


@torch.no_grad()
def gptq_quantize_weight(W: torch.Tensor, H: torch.Tensor, bits: int, mode: str = "sr",
                         generator: torch.Generator | None = None, blocksize: int = 128,
                         percdamp: float = 0.01, act_order: bool = True) -> torch.Tensor:
    """Quantize W [out, in] with GPTQ given H [in, in] = 2 X X^T. Returns the dequantized weights."""
    W = W.detach().float().clone()
    H = H.detach().float().clone().to(W.device)
    n_cols = W.shape[1]
    qmax = 2 ** (bits - 1) - 1
    scale = (W.abs().amax(dim=1) / qmax).clamp(min=1e-12)   # per-row grid, fixed from original W

    dead = torch.diag(H) == 0                     # inputs that are always zero
    H[dead, dead] = 1
    W[:, dead] = 0

    if act_order:                                 # largest activations first
        perm = torch.argsort(torch.diag(H), descending=True)
        W, H = W[:, perm], H[perm][:, perm]
        invperm = torch.argsort(perm)

    H += percdamp * torch.mean(torch.diag(H)) * torch.eye(n_cols, device=W.device)   # damping
    Hinv = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(H)), upper=True)

    Q = torch.zeros_like(W)
    for i1 in range(0, n_cols, blocksize):         # blocks of columns ("lazy batch" updates)
        i2 = min(i1 + blocksize, n_cols)
        W1 = W[:, i1:i2].clone()
        Err1 = torch.zeros_like(W1)
        Hinv1 = Hinv[i1:i2, i1:i2]
        for i in range(i2 - i1):
            w = W1[:, i]
            q = _round(w / scale, mode, generator).clamp(-qmax, qmax) * scale
            Q[:, i1 + i] = q
            err = (w - q) / Hinv1[i, i]
            W1[:, i:] -= err.unsqueeze(1) @ Hinv1[i, i:].unsqueeze(0)   # compensate within block
            Err1[:, i] = err
        W[:, i2:] -= Err1 @ Hinv[i1:i2, i2:]                           # compensate later blocks

    if act_order:
        Q = Q[:, invperm]
    return Q


@torch.no_grad()
def make_gptq_member(model: nn.Module, originals: dict[str, torch.Tensor], calib_ids: torch.Tensor,
                     bits: int, mode: str = "sr", seed: int = 0, blocksize: int = 128,
                     percdamp: float = 0.01, act_order: bool = True,
                     true_sequential: bool = True) -> nn.Module:
    """Turn `model` (a Llama) into a GPTQ member, block by block, starting from the ORIGINAL weights."""
    model.eval()  
    restore_original_weights(model, originals)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    device = next(model.parameters()).device
    layers = model.model.layers

    # 1) capture the inputs of block 0 and the extra arguments the blocks need ("catcher" trick)
    inps, cache = [], {}

    class Catcher(nn.Module):
        def __init__(self, module):
            super().__init__()
            self.module = module

        def forward(self, hidden_states, *args, **kwargs):
            inps.append(hidden_states)
            cache["kwargs"] = kwargs
            raise ValueError("stop")               # no need to run the rest of the model

    layers[0] = Catcher(layers[0])
    for sample in calib_ids:
        try:
            model.model(sample.unsqueeze(0).to(device), use_cache=False)
        except ValueError:
            pass
    layers[0] = layers[0].module
    kwargs = cache["kwargs"]

    def run_block(layer, x):
        out = layer(x, **kwargs)
        return out[0] if isinstance(out, tuple) else out

    # 2) block by block; inside a block group by group (true-sequential)
    for layer in layers:
        linears = {n: m for n, m in layer.named_modules() if isinstance(m, nn.Linear)}
        groups = TRUE_SEQUENTIAL if true_sequential else [list(linears)]

        for group in groups:
            # one Hessian per distinct input: modules in a true-sequential group share their input
            owners = group[:1] if true_sequential else [n for n in group
                                                       if n.split(".")[-1] in ("q_proj", "o_proj", "gate_proj", "down_proj")]
            sums, counts, hooks = {}, {}, []

            def make_hook(name):
                def hook(module, inputs, output):
                    x = inputs[0].reshape(-1, inputs[0].shape[-1]).float()
                    if name not in sums:
                        sums[name] = torch.zeros(x.shape[1], x.shape[1], device=x.device)
                        counts[name] = 0
                    sums[name] += x.T @ x
                    counts[name] += x.shape[0]
                return hook

            for name in owners:
                hooks.append(linears[name].register_forward_hook(make_hook(name)))
            for x in inps:
                run_block(layer, x)                # earlier groups of this block are already quantized
            for h in hooks:
                h.remove()

            for name in group:
                own = owners[0] if true_sequential else _owner(name)
                H = 2 * sums[own] / counts[own]
                W = linears[name].weight
                W.copy_(gptq_quantize_weight(W, H, bits, mode, generator, blocksize,
                                             percdamp, act_order).to(W.dtype))
            del sums

        inps = [run_block(layer, x) for x in inps]  # outputs of the QUANTIZED block -> next block
    return model


def _owner(name: str) -> str:
    """Module whose input a linear layer shares (only used without true-sequential)."""
    shared = {"k_proj": "q_proj", "v_proj": "q_proj", "up_proj": "gate_proj"}
    short = name.split(".")[-1]
    return name.replace(short, shared.get(short, short))