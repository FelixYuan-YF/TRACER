"""Kernel-independent weight/activation fake quantization for DiT ablations.

The implementation injects quantization error while continuing to execute the
original PyTorch operators.  It is therefore suitable for quality and
long-horizon stability experiments, but it must not be used to claim latency or
memory improvements from low-bit kernels.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import math
import os
import time
from typing import Dict, Iterator, Optional, Tuple

import torch
import torch.nn as nn


@dataclasses.dataclass(frozen=True)
class PTQSpec:
    name: str
    weight_bits: Optional[int]
    activation_bits: Optional[int]

    @classmethod
    def from_name(cls, name: str) -> "PTQSpec":
        normalized = name.lower()
        configs = {
            "bf16": cls("bf16", None, None),
            "w8a8": cls("w8a8", 8, 8),
            "w6a6": cls("w6a6", 6, 6),
            "w4a8": cls("w4a8", 4, 8),
        }
        if normalized not in configs:
            raise ValueError(
                f"Unknown WA quantization config {name!r}; "
                f"choose one of {sorted(configs)}"
            )
        return configs[normalized]


def add_wa_quantization_args(parser) -> None:
    """Add the common WA fake-PTQ CLI arguments to an argparse parser/group."""
    parser.add_argument(
        "--wa_quant_type",
        choices=("bf16", "w8a8", "w6a6", "w4a8"),
        default="bf16",
        help="DiT Linear fake-PTQ mode; independent of --quant_type (KV cache).",
    )
    parser.add_argument(
        "--wa_quant_scope",
        choices=(
            "all",
            "backbone",
            "attention",
            "qkv",
            "ffn",
            "action",
            "camera",
            "control",
            "non_control",
        ),
        default="all",
        help="Subset of DiT Linear layers to fake-quantize.",
    )
    parser.add_argument(
        "--wa_activation_granularity",
        choices=("token", "tensor"),
        default="token",
        help="Dynamic activation scale granularity.",
    )
    parser.add_argument(
        "--wa_weight_row_chunk_size",
        type=int,
        default=256,
        help="Rows processed at once during weight fake quantization.",
    )


def _qrange(bits: int) -> Tuple[int, int]:
    if not 2 <= bits <= 16:
        raise ValueError(f"bits must be in [2, 16], got {bits}")
    qmax = (1 << (bits - 1)) - 1
    return -qmax, qmax


@torch.no_grad()
def fake_quantize_activation(
    x: torch.Tensor,
    bits: int,
    granularity: str = "token",
) -> torch.Tensor:
    """Return activations dequantized back to their original dtype."""
    if not x.is_floating_point():
        return x
    qmin, qmax = _qrange(bits)
    if granularity == "token":
        reduce_dims = (-1,)
    elif granularity == "tensor":
        reduce_dims = tuple(range(x.ndim))
    else:
        raise ValueError(
            f"Unsupported activation granularity {granularity!r}; "
            "choose 'token' or 'tensor'"
        )
    amax = x.detach().abs().amax(dim=reduce_dims, keepdim=True)
    scale = (amax / qmax).clamp_min(torch.finfo(x.dtype).tiny)
    return torch.clamp(torch.round(x / scale), qmin, qmax) * scale


@torch.no_grad()
def fake_quantize_weight_(
    weight: torch.Tensor,
    bits: int,
    row_chunk_size: int = 256,
) -> Tuple[float, float]:
    """Apply symmetric per-output-channel fake quantization in place."""
    if weight.ndim != 2:
        raise ValueError(f"Expected a matrix, got shape {tuple(weight.shape)}")
    if row_chunk_size <= 0:
        raise ValueError("row_chunk_size must be positive")
    qmin, qmax = _qrange(bits)
    # Accumulate device scalars and synchronize only once per matrix. Calling
    # .item() for every row chunk serializes CUDA execution and can turn a
    # seconds-long GPU operation into a minutes-long host/device loop.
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
    squared_error = float(torch.stack(error_terms).sum().item())
    squared_signal = float(torch.stack(signal_terms).sum().item())
    return squared_error, squared_signal


_ATTENTION_MARKERS = (
    "attn",
    "attention",
    "to_q",
    "to_k",
    "to_v",
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
)
_FFN_MARKERS = ("ffn", "feed_forward", "feedforward", "mlp", ".ff.")
_ACTION_MARKERS = (
    "action",
    "keyboard",
    "mouse_mlp",
    "mouse_attn",
    "proj_mouse",
    "proj_keyboard",
)
_CAMERA_MARKERS = (
    "camera",
    "cam_",
    "c2ws",
    "plucker",
    "wancamctrl",
)


def _is_qkv_linear(name: str) -> bool:
    leaf = name.lower().rsplit(".", 1)[-1]
    return leaf in {
        "q",
        "k",
        "v",
        "to_q",
        "to_k",
        "to_v",
        "q_proj",
        "k_proj",
        "v_proj",
    }


def _in_scope(name: str, scope: str) -> bool:
    lowered = name.lower()
    is_action = any(marker in lowered for marker in _ACTION_MARKERS)
    is_camera = any(marker in lowered for marker in _CAMERA_MARKERS)
    is_control = is_action or is_camera
    if scope == "all":
        return True
    if scope == "backbone":
        return lowered.startswith("blocks.") or ".blocks." in lowered
    if scope == "attention":
        return any(marker in lowered for marker in _ATTENTION_MARKERS)
    if scope == "qkv":
        return _is_qkv_linear(lowered)
    if scope == "ffn":
        # Action modules may contain helper MLPs (for example Matrix-Game-3's
        # ``action_model.mouse_mlp``).  Keep the FFN control group disjoint
        # from explicit action/camera paths so scope ablations stay causal.
        return not is_control and any(marker in lowered for marker in _FFN_MARKERS)
    if scope == "action":
        return is_action
    if scope == "camera":
        return is_camera
    if scope == "control":
        return is_control
    if scope == "non_control":
        return not is_control
    raise ValueError(f"Unknown WA quantization scope {scope!r}")


def _named_linears(model: nn.Module) -> Iterator[Tuple[str, nn.Linear]]:
    for name, module in list(model.named_modules()):
        if isinstance(module, nn.Linear):
            yield name, module


def _activation_pre_hook(bits: int, granularity: str):
    def hook(_module: nn.Module, inputs: Tuple[object, ...]):
        if not inputs or not isinstance(inputs[0], torch.Tensor):
            return None
        return (
            fake_quantize_activation(inputs[0], bits, granularity),
            *inputs[1:],
        )

    return hook


@torch.no_grad()
def apply_fake_ptq(
    model: nn.Module,
    spec: PTQSpec,
    *,
    scope: str = "all",
    activation_granularity: str = "token",
    weight_row_chunk_size: int = 256,
) -> Dict[str, object]:
    """Apply fake PTQ to selected Linear layers and return a JSON-safe report."""
    report: Dict[str, object] = {
        "implementation": "fake-ptq-pytorch",
        "benchmark_scope": "numerical-quality-only",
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
    if not selected:
        raise ValueError(
            f"WA quantization scope {scope!r} selected no Linear layers"
        )

    devices = {str(module.weight.device) for _, module in selected}
    if len(devices) != 1:
        raise ValueError(
            "Selected Linear weights must be on one device before fake PTQ; "
            f"found {sorted(devices)}"
        )
    quant_device = selected[0][1].weight.device
    report["weight_quant_device"] = str(quant_device)
    if spec.weight_bits is not None and quant_device.type == "cpu":
        logging.warning(
            "Fake weight PTQ is running on CPU and may take many minutes. "
            "Move the DiT to CUDA before apply_fake_ptq()."
        )
    is_main_process = int(os.environ.get("RANK", "0")) == 0
    if is_main_process:
        print(
            f"[WA-PTQ] start config={spec.name} device={quant_device} "
            f"linears={len(selected)}",
            flush=True,
        )
    if quant_device.type == "cuda":
        torch.cuda.synchronize(quant_device)
    quant_started = time.monotonic()

    total_error = 0.0
    total_signal = 0.0
    for _name, linear in selected:
        if spec.weight_bits is not None:
            error, signal = fake_quantize_weight_(
                linear.weight,
                spec.weight_bits,
                row_chunk_size=weight_row_chunk_size,
            )
            total_error += error
            total_signal += signal
        if spec.activation_bits is not None:
            linear.register_forward_pre_hook(
                _activation_pre_hook(
                    spec.activation_bits,
                    activation_granularity,
                )
            )
        report["num_quantized_linears"] += 1
        report["num_quantized_parameters"] += linear.weight.numel()

    if total_error > 0:
        report["weight_sqnr_db"] = 10.0 * math.log10(total_signal / total_error)
    elif spec.weight_bits is not None:
        report["weight_sqnr_db"] = None

    if quant_device.type == "cuda":
        torch.cuda.synchronize(quant_device)
    report["weight_quant_elapsed_seconds"] = time.monotonic() - quant_started
    if is_main_process:
        print(
            f"[WA-PTQ] done config={spec.name} device={quant_device} "
            f"elapsed={report['weight_quant_elapsed_seconds']:.2f}s",
            flush=True,
        )

    logging.info(
        "Applied %s to %d DiT Linear layers (%d weights) on %s in %.2fs; "
        "weight SQNR=%s dB",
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


def apply_fake_ptq_from_args(model: nn.Module, args) -> Dict[str, object]:
    return apply_fake_ptq(
        model,
        PTQSpec.from_name(getattr(args, "wa_quant_type", "bf16")),
        scope=getattr(args, "wa_quant_scope", "all"),
        activation_granularity=getattr(
            args,
            "wa_activation_granularity",
            "token",
        ),
        weight_row_chunk_size=getattr(args, "wa_weight_row_chunk_size", 256),
    )


def write_ptq_report(report: Dict[str, object], path: str) -> None:
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
