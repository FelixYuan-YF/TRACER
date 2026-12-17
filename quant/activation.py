"""Shared activation-quantized linear wrappers and checkpoint loading."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from quant.fake_quant import fake_quantize_activation


logger = logging.getLogger(__name__)






def named_block_linears(model: nn.Module) -> Dict[str, nn.Linear]:
    return {
        name: module
        for name, module in model.named_modules()
        if isinstance(module, nn.Linear)
        and (name.startswith("blocks.") or ".blocks." in name)
        and module.weight.ndim == 2
    }


def replace_submodule(model: nn.Module, name: str, module: nn.Module) -> None:
    parent_name, child_name = name.rsplit(".", 1)
    setattr(model.get_submodule(parent_name), child_name, module)


class ActivationQuantLinear(nn.Module):
    """Committed weight plus optional token-wise activation fake quantization."""

    def __init__(self, linear: nn.Linear, bits: int, granularity: str = "token"):
        super().__init__()
        self.linear = linear
        self.bits = int(bits)
        self.granularity = granularity

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = fake_quantize_activation(x, self.bits, self.granularity)
        return F.linear(x, self.linear.weight, self.linear.bias)


@torch.no_grad()
def install_activation_quantization(
    model: nn.Module, bits: Optional[int], granularity: str = "token"
) -> int:
    if bits is None or bits >= 16:
        return 0
    selected = list(named_block_linears(model).items())
    for name, linear in selected:
        replace_submodule(model, name, ActivationQuantLinear(linear, bits, granularity))
    return len(selected)








@torch.no_grad()
def load_quantized_linears(model: nn.Module, weights: dict[str, torch.Tensor | dict]) -> None:
    from quant.packed_weights import unpack_weight, validate_packed, weight_shape
    modules = named_block_linears(model)
    missing = sorted(set(modules) - set(weights))
    unknown = sorted(set(weights) - set(modules))
    if missing or unknown:
        raise KeyError(f"Incomplete quantized checkpoint: missing={missing[:5]}, unknown={unknown[:5]}")
    for name, weight in weights.items():
        shape = weight_shape(weight)
        if shape != tuple(modules[name].weight.shape):
            raise ValueError(f"Quantized shape mismatch for {name}: {shape} != {modules[name].weight.shape}")
        if isinstance(weight, dict): validate_packed(weight)
    for name, weight in weights.items():
        target = modules[name].weight
        if isinstance(weight, torch.Tensor):
            target.copy_(weight.to(target))
        else:
            logger.info('[Packed load] %s: W%d -> %s reference compute', name, weight['bits'], target.dtype)
            chunk = max(1, min(128,262144//target.shape[1]))
            for start in range(0,target.shape[0],chunk):
                stop=min(start+chunk,target.shape[0])
                target[start:stop].copy_(unpack_weight(weight,row_start=start,row_stop=stop).to(target))














def save_json(payload, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")

def export_quantized_linears(model: nn.Module, *, bits=None, group_size=None, storage=None) -> dict:
    from quant.packed_weights import pack_weight, storage_mode, tensor_bytes
    mode = storage or (storage_mode() if bits is not None else 'floating')
    if mode not in {'packed', 'floating'}:
        raise ValueError('storage must be packed or floating')
    if mode == 'packed' and bits is None:
        raise ValueError('Packed export requires explicit weight bits')
    modules = named_block_linears(model)
    result = {}
    for index, (name, module) in enumerate(modules.items(), 1):
        if mode == 'packed':
            logger.info('[Packed export %d/%d] %s: W%d, shape=%s', index, len(modules), name, bits, tuple(module.weight.shape))
            result[name] = pack_weight(module.weight, bits, group_size)
        else:
            result[name] = module.weight.detach().cpu()
    if mode == 'packed':
        logger.info('[Packed export] %d layers, %.2f MiB tensor payload; reference floating inference', len(result), tensor_bytes(result)/2**20)
    return result
