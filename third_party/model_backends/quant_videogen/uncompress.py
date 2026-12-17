"""
Uncompress and dequantize for triton-xxx quant types (triton-nstages-kmeans-int2/int4).
Mirrors the structure of compress.py: get_dequantize_fn + uncompress_kv_cache.
"""

import re
import torch

from .compress import get_quantize_type, QuantizeFunctions
from .sim.quant.quantize_config import QuantizeConfig
from .functions import triton_prq_dequantize_tensor


########################################################
# Entrypoints (mirror compress.py)
########################################################

def extract_num_bits(quant_config: QuantizeConfig):
    m = re.search(r'int(\d+)', quant_config.quant_type)
    if m is None:
        raise ValueError(f"Cannot identify num_bits from {quant_config.quant_type}")
    return int(m.group(1))

def uncompress_one_cache(cache: torch.Tensor | dict) -> torch.Tensor:
    """Decode one K or V object, without allocating a second identical result."""
    if not isinstance(cache, dict):
        return cache
    config = cache["info"]["quant_config"]
    kind = get_quantize_type(config.quant_type)
    if kind not in (QuantizeFunctions.TRITON_PRQ, QuantizeFunctions.TRITON_PRQ_CLIP):
        raise ValueError(f"Unsupported packed KV type: {config.quant_type}")
    return triton_prq_dequantize_tensor(cache, config.quant_block_size,
        extract_num_bits(config), output_dtype=cache["info"]["output_dtype"])


def uncompress_kv_cache(k_cache, v_cache):
    return uncompress_one_cache(k_cache), uncompress_one_cache(v_cache)
