"""Kernel-independent Linear fake PTQ for LingBot-World-v2."""

from __future__ import annotations

import dataclasses
import logging
import math
import time
from typing import Dict, Iterator, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclasses.dataclass(frozen=True)
class PTQSpec:
    name: str
    weight_bits: Optional[int]
    activation_bits: Optional[int]

    @classmethod
    def from_name(cls, name: str) -> "PTQSpec":
        configs = {
            "bf16": cls("bf16", None, None),
            "w8a8": cls("w8a8", 8, 8),
            "w6a6": cls("w6a6", 6, 6),
            "w4a8": cls("w4a8", 4, 8),
        }
        try:
            return configs[name.lower()]
        except KeyError as exc:
            raise ValueError(
                f"Unknown PTQ config {name!r}; choose one of {sorted(configs)}"
            ) from exc


def _qrange(bits: int) -> Tuple[int, int]:
    if not 2 <= bits <= 16:
        raise ValueError(f"bits must be in [2, 16], got {bits}")
    qmax = (1 << (bits - 1)) - 1
    return -qmax, qmax


@torch.no_grad()
def fake_quantize_activation(
    x: torch.Tensor, bits: int, granularity: str = "token"
) -> torch.Tensor:
    if not x.is_floating_point():
        return x
    qmin, qmax = _qrange(bits)
    if granularity == "token":
        reduce_dims = (-1,)
    elif granularity == "tensor":
        reduce_dims = tuple(range(x.ndim))
    else:
        raise ValueError("granularity must be 'token' or 'tensor'")
    amax = x.detach().abs().amax(dim=reduce_dims, keepdim=True)
    scale = (amax / qmax).clamp_min(torch.finfo(x.dtype).tiny)
    return torch.clamp(torch.round(x / scale), qmin, qmax) * scale


@torch.no_grad()
def fake_quantize_weight_(
    weight: torch.Tensor, bits: int, row_chunk_size: int = 256
) -> Tuple[float, float]:
    if weight.ndim != 2:
        raise ValueError(f"Expected a matrix, got shape {tuple(weight.shape)}")
    qmin, qmax = _qrange(bits)
    error_terms = []
    signal_terms = []
    for start in range(0, weight.shape[0], row_chunk_size):
        stop = min(start + row_chunk_size, weight.shape[0])
        original = weight[start:stop].float()
        amax = original.abs().amax(dim=1, keepdim=True)
        scale = (amax / qmax).clamp_min(torch.finfo(torch.float32).tiny)
        dequant = torch.clamp(torch.round(original / scale), qmin, qmax) * scale
        error_terms.append(torch.sum((original - dequant) ** 2))
        signal_terms.append(torch.sum(original**2))
        weight[start:stop].copy_(dequant.to(weight.dtype))
    return (
        float(torch.stack(error_terms).sum().item()),
        float(torch.stack(signal_terms).sum().item()),
    )


class FakeQuantLinear(nn.Module):
    def __init__(
        self,
        linear: nn.Linear,
        activation_bits: int,
        activation_granularity: str,
    ):
        super().__init__()
        self.linear = linear
        self.activation_bits = activation_bits
        self.activation_granularity = activation_granularity

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = fake_quantize_activation(
            x, self.activation_bits, self.activation_granularity
        )
        return F.linear(x, self.linear.weight, self.linear.bias)


_CONTROL_MARKERS = (
    "patch_embedding_wancamctrl",
    "c2ws_hidden_states",
    "cam_injector",
    "cam_scale",
    "cam_shift",
)


def _in_scope(name: str, scope: str) -> bool:
    is_control = any(marker in name for marker in _CONTROL_MARKERS)
    if scope == "all":
        return True
    if scope == "backbone":
        return name.startswith("blocks.")
    if scope == "control":
        return is_control
    if scope == "non_control":
        return not is_control
    raise ValueError(
        f"Unknown PTQ scope {scope!r}; choose all/backbone/control/non_control"
    )


def _named_linears(model: nn.Module) -> Iterator[Tuple[str, nn.Linear]]:
    for name, module in list(model.named_modules()):
        if isinstance(module, nn.Linear):
            yield name, module


def _replace_submodule(model: nn.Module, name: str, module: nn.Module) -> None:
    if "." in name:
        parent_name, child_name = name.rsplit(".", 1)
        parent = model.get_submodule(parent_name)
    else:
        parent, child_name = model, name
    setattr(parent, child_name, module)


@torch.no_grad()
def apply_fake_ptq(
    model: nn.Module,
    spec: PTQSpec,
    *,
    scope: str = "all",
    activation_granularity: str = "token",
    weight_row_chunk_size: int = 256,
) -> Dict[str, object]:
    report: Dict[str, object] = {
        "config": spec.name,
        "weight_bits": spec.weight_bits,
        "activation_bits": spec.activation_bits,
        "scope": scope,
        "activation_granularity": activation_granularity,
        "num_quantized_linears": 0,
        "num_quantized_parameters": 0,
        "weight_sqnr_db": None,
        "weight_quant_device": None,
        "weight_quant_elapsed_seconds": 0.0,
    }
    if spec.weight_bits is None and spec.activation_bits is None:
        return report

    selected = [
        (name, module)
        for name, module in _named_linears(model)
        if _in_scope(name, scope)
    ]
    quant_device = selected[0][1].weight.device
    report["weight_quant_device"] = str(quant_device)
    if quant_device.type == "cuda":
        torch.cuda.synchronize(quant_device)
    quant_started = time.monotonic()
    total_error = 0.0
    total_signal = 0.0
    for name, linear in selected:
        if spec.weight_bits is not None:
            error, signal = fake_quantize_weight_(
                linear.weight,
                spec.weight_bits,
                row_chunk_size=weight_row_chunk_size,
            )
            total_error += error
            total_signal += signal
        if spec.activation_bits is not None:
            _replace_submodule(
                model,
                name,
                FakeQuantLinear(
                    linear, spec.activation_bits, activation_granularity
                ),
            )
        report["num_quantized_linears"] += 1
        report["num_quantized_parameters"] += linear.weight.numel()

    if total_error > 0:
        report["weight_sqnr_db"] = 10.0 * math.log10(
            total_signal / total_error
        )
    elif spec.weight_bits is not None:
        report["weight_sqnr_db"] = float("inf")
    if quant_device.type == "cuda":
        torch.cuda.synchronize(quant_device)
    report["weight_quant_elapsed_seconds"] = time.monotonic() - quant_started
    logging.info(
        "Applied fake PTQ %s to %d Linear layers (%d weights) on %s in %.2fs, "
        "SQNR=%s dB",
        spec.name,
        report["num_quantized_linears"],
        report["num_quantized_parameters"],
        report["weight_quant_device"],
        report["weight_quant_elapsed_seconds"],
        (
            f"{report['weight_sqnr_db']:.2f}"
            if isinstance(report["weight_sqnr_db"], float)
            else "n/a"
        ),
    )
    return report
