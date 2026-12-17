"""Shared fake-quantization primitives.

Modified for TRACER; see third_party/NOTICE.md.
"""

from __future__ import annotations
import torch


def _qrange(bits: int) -> tuple[int, int]:
    if not 2 <= bits <= 16:
        raise ValueError(f"bits must be in [2, 16], got {bits}")
    qmax = (1 << bits - 1) - 1
    return (-qmax, qmax)


@torch.no_grad()
def fake_quantize_activation(
    tensor: torch.Tensor, bits: int, granularity: str
) -> torch.Tensor:
    if not tensor.is_floating_point():
        return tensor
    qmin, qmax = _qrange(bits)
    if granularity == "token":
        reduce_dims = (-1,)
    elif granularity == "tensor":
        reduce_dims = tuple(range(tensor.ndim))
    else:
        raise ValueError(f"Unsupported activation granularity {granularity!r}")
    source = tensor.detach()
    amax = source.abs().amax(dim=reduce_dims, keepdim=True)
    tiny = torch.finfo(source.dtype).tiny
    scale = (amax / qmax).clamp_min(tiny)
    return torch.clamp(torch.round(source / scale), qmin, qmax) * scale


@torch.no_grad()
def fake_quantize_weight(
    weight: torch.Tensor, bits: int, row_chunk_size: int
) -> torch.Tensor:
    """Return per-output-channel fake-quantized weights without mutation."""
    if weight.ndim != 2:
        raise ValueError(f"Expected a matrix, got shape {tuple(weight.shape)}")
    if row_chunk_size <= 0:
        raise ValueError("row_chunk_size must be positive")
    qmin, qmax = _qrange(bits)
    quantized = torch.empty_like(weight)
    for start in range(0, weight.shape[0], row_chunk_size):
        stop = min(start + row_chunk_size, weight.shape[0])
        source = weight[start:stop].detach().float()
        amax = source.abs().amax(dim=1, keepdim=True)
        scale = (amax / qmax).clamp_min(torch.finfo(torch.float32).tiny)
        dequantized = torch.clamp(torch.round(source / scale), qmin, qmax) * scale
        quantized[start:stop].copy_(dequantized.to(weight.dtype))
    return quantized
