"""Helpers shared by all quantization methods: which layers to quantize, save/restore originals."""
import torch
import torch.nn as nn

# Not quantized (as in the official LPE-BSR code): input embeddings and output head.
SKIP_MODULES = ("embed_tokens", "lm_head")


def _quantized_linears(model: nn.Module):
    """All linear layers that get quantized, in a fixed order."""
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear) and not any(s in name for s in SKIP_MODULES):
            yield name, module


@torch.no_grad()
def save_original_weights(model: nn.Module, device: str = "cpu") -> dict[str, torch.Tensor]:
    """Copy the full-precision weights of all quantized layers (call once, before any member)."""
    return {name: module.weight.detach().to(device, copy=True)
            for name, module in _quantized_linears(model)}


@torch.no_grad()
def restore_original_weights(model: nn.Module, originals: dict[str, torch.Tensor]) -> nn.Module:
    """Put the full-precision weights back."""
    for name, module in _quantized_linears(model):
        module.weight.copy_(originals[name].to(module.weight.device))
    return model