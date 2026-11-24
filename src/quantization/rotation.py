import torch

from quantization.common import _quantized_linears
from quantization.lpe_bsr import quantize_weight


def random_orthogonal(n, generator, device):
    """Haar-random orthogonal n x n matrix (QR of a Gaussian matrix, sign-fixed)."""
    a = torch.randn(n, n, generator=generator, dtype=torch.float64)  # CPU -> reproducible
    q, r = torch.linalg.qr(a.to(device))
    q = q * torch.sign(torch.diagonal(r)).unsqueeze(0)  # makes the distribution uniform
    return q.float()


@torch.no_grad()
def make_rotation_member(model, originals, bits, seed=0, rounding="rtn"):
    """W_member = Q(W R) R^T with a fresh random rotation R per linear layer.

    bits=None skips quantization (sanity check: must reproduce the FP model).
    """
    generator = torch.Generator(device="cpu").manual_seed(seed)
    for name, module in _quantized_linears(model):
        w = originals[name].to(module.weight.device, torch.float32)
        R = random_orthogonal(w.shape[1], generator, w.device)  # input dim
        w_rot = w @ R
        w_q = w_rot if bits is None else quantize_weight(w_rot, bits, rounding, generator).float()
        module.weight.copy_((w_q @ R.T).to(module.weight.dtype))