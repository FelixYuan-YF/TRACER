"""Inference wrappers for pre-fitted TRACER K/V correction factors.

The serialized names are retained for compatibility. Sensitivity collection
and calibration are not part of this inference release.
"""

from __future__ import annotations

import fnmatch
from typing import Iterable, Mapping

import torch
import torch.nn as nn
import torch.nn.functional as F

from quant.activation import ActivationQuantLinear, replace_submodule


from quant.checkpoint_compat import TRACER_FACTORS_FORMAT


def _matches(name: str, patterns: Iterable[str]) -> bool:
    return any(
        fnmatch.fnmatch(name, pattern)
        or fnmatch.fnmatch(name, f"*.{pattern}")
        or name.endswith(pattern)
        for pattern in patterns
    )


class TracerLinear(nn.Module):
    """Activation-quantized linear with an always-on low-rank correction."""

    def __init__(self, base: ActivationQuantLinear, rank: int, alpha: float):
        super().__init__()
        if rank <= 0 or alpha <= 0:
            raise ValueError("TRACER rank and alpha must be positive")
        self.base = base
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = self.alpha / self.rank
        linear = base.linear
        self.A = nn.Parameter(
            torch.zeros(
                rank,
                linear.in_features,
                device=linear.weight.device,
                dtype=linear.weight.dtype,
            )
        )
        self.B = nn.Parameter(
            torch.zeros(
                linear.out_features,
                rank,
                device=linear.weight.device,
                dtype=linear.weight.dtype,
            )
        )
        self.enabled = True

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        from quant.causal_runtime import enabled
        fused = getattr(self.base, "forward_tracer", None)
        if (self.enabled and fused is not None and not torch.is_grad_enabled()
                and enabled("TRACER_FUSE_CORRECTION")):
            return fused(value, self)
        output = self.base(value)
        if not self.enabled:
            return output
        correction = F.linear(F.linear(value, self.A), self.B) * self.scaling
        return output + correction.to(output.dtype)


def install_tracer_layers(
    model: nn.Module,
    *,
    target_patterns: Iterable[str],
    rank: int,
    alpha: float,
) -> dict[str, TracerLinear]:
    patterns = tuple(target_patterns)
    selected = [
        (name, module)
        for name, module in model.named_modules()
        if isinstance(module, ActivationQuantLinear) and _matches(name, patterns)
    ]
    adapters = {}
    for name, module in selected:
        adapter = TracerLinear(module, rank, alpha)
        replace_submodule(model, name, adapter)
        adapters[name] = adapter
    if not adapters:
        raise ValueError(f"No activation-quantized K/V linears matched {patterns}")
    return adapters




def load_tracer_state(
    adapters: Mapping[str, TracerLinear],
    state: Mapping[str, Mapping[str, torch.Tensor]],
) -> None:
    """Validate every factor before replacing any installed correction weights."""
    if not isinstance(state, Mapping):
        raise TypeError("TRACER factor state must be a mapping")
    if set(adapters) != set(state):
        raise KeyError(
            "TRACER factor module mismatch: "
            f"missing={sorted(set(adapters)-set(state))[:3]}, "
            f"extra={sorted(set(state)-set(adapters))[:3]}"
        )
    with torch.no_grad():
        prepared = {}
        for name, module in adapters.items():
            factors = state[name]
            if not isinstance(factors, Mapping):
                raise TypeError(f"TRACER factor factors for {name} must be a mapping")
            if set(factors) != {"A", "B"}:
                raise KeyError(
                    f"TRACER factor factors for {name}: "
                    f"missing={sorted({'A', 'B'}-set(factors))}, "
                    f"extra={sorted(set(factors)-{'A', 'B'})}"
                )
            prepared[name] = {}
            for key in ("A", "B"):
                factor = factors[key]
                target = getattr(module, key)
                if not isinstance(factor, torch.Tensor) or not factor.is_floating_point():
                    raise TypeError(f"TRACER factor {name}.{key} must be a floating-point tensor")
                if factor.shape != target.shape:
                    raise ValueError(
                        f"TRACER factor shape mismatch for {name}.{key}: "
                        f"{tuple(factor.shape)} != {tuple(target.shape)}"
                    )
                converted = factor.detach().to(target, copy=True)
                if not torch.isfinite(converted).all().item():
                    raise ValueError(f"TRACER factor {name}.{key} contains non-finite values")
                prepared[name][key] = converted
        for name, module in adapters.items():
            module.A.copy_(prepared[name]["A"])
            module.B.copy_(prepared[name]["B"])






