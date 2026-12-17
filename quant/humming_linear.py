"""Optional Humming INT8 CUDA backend; canonical checkpoints remain unchanged.

Humming's low-level API preserves FP32 scales and integer zero points.
Unsupported linear shapes use the Nunchaku backend.
"""
from quant.runtime_env import get_env
from functools import lru_cache
import json
import os
from pathlib import Path
import sys
import torch
from torch import nn
from quant.integer_linear import IntegerLinear


@lru_cache(maxsize=1)
def humming_api():
    root = get_env("TRACER_HUMMING_ROOT")
    if not root:
        raise RuntimeError("Set TRACER_HUMMING_ROOT to a tools/setup_humming.py installation")
    from tools.setup_humming import PIN
    root = Path(root).resolve()
    manifest_path = root / "tracer-install.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing {manifest_path}. Run tools/setup_humming.py to prepare the runtime.")
    manifest = json.loads(manifest_path.read_text())
    if manifest["commit"] != PIN:
        raise RuntimeError("Unexpected Humming source revision")
    sys.path.insert(0, str(root))
    os.environ.setdefault("HUMMING_COMPILER", "nvcc")
    os.environ.setdefault("CUDA_HOME", "/usr/local/cuda-12.4")
    os.environ.setdefault("HUMMING_CACHE_DIR", str(root.parent / "cache"))
    import humming
    if Path(humming.__file__).resolve().parent != root / "humming":
        raise RuntimeError("A different Humming install is already imported")
    from humming.ops.utils import init_humming_launcher
    init_humming_launcher()  # Build once before parallel JIT kernel registration.
    from humming import dtypes
    from humming.config import LayerConfig
    from humming.forward import humming_forward
    from humming.transform import transform_humming_weight, transform_humming_weight_scale, transform_humming_zero_point
    return dtypes, LayerConfig, humming_forward, transform_humming_weight, transform_humming_weight_scale, transform_humming_zero_point


class HummingLinear(IntegerLinear):
    def __init__(self, value, bias=None, *, device=None, activation_bits=8):
        super().__init__(value, bias, device=device, backend="nunchaku-cuda", activation_bits=activation_bits)
        if self.group_size != self.in_features or self.in_features % 64 or self.out_features % 64:
            raise ValueError("Humming adapter requires aligned, per-channel W3/W4 weights")
        self._humming_config = None
        self.register_buffer("_humming_bias", None, persistent=False)

    def _prepare(self, x):
        if x.device != self.device or x.device.type != "cuda":
            raise ValueError("Input and Humming layer must share a CUDA device")
        if x.requires_grad and torch.is_grad_enabled():
            raise RuntimeError("Humming backend is inference-only")
        if x.shape[-1] != self.in_features:
            raise ValueError("Humming input width mismatch")
        key = tuple((t.data_ptr(), None if t.is_inference() else t._version)
                    for t in (self.qweight, self.scales, self.zeros) + (() if self.bias is None else (self.bias,)))
        if self._cuda_weight is not None and self._cuda_weight_version == key:
            return
        dtypes, Config, _, pack, scales, zeros = humming_api()
        from quant.packed_weights import unpack_codes
        major, minor = torch.cuda.get_device_capability(x.device)
        if (major,minor) != (8,9):
            raise ValueError("Humming FP32-scale adapter is validated for SM89 only")
        with torch.cuda.device(x.device):
            cfg = Config(shape_n=self.out_features, shape_k=self.in_features,
                a_dtype=dtypes.int8, b_dtype=dtypes.DataType.from_str(f"uint{self.bits}"),
                c_dtype=dtypes.DataType.from_torch_dtype(self.source_dtype),
                bs_dtype=dtypes.float32, as_dtype=dtypes.float32,
                weight_scale_group_size=0, use_int_weight_scale=False,
                has_zero_point=True, has_bias=self.bias is not None, sm_version=major*10+minor)
            codes = unpack_codes(self.qweight, self.bits, self.in_features).to(device=x.device, dtype=torch.int32)
            self._cuda_weight = pack(codes, cfg.b_dtype, cfg.a_dtype)
            self._cuda_scales = scales(self.scales.to(x.device), to_apply_on_c=True)
            self._humming_bias = None if self.bias is None else scales(self.bias[:,None], to_apply_on_c=True).reshape(-1)
            self._cuda_zeros = zeros(self.zeros.to(device=x.device,dtype=torch.int32), cfg.b_dtype)
        self._humming_config = cfg
        self._cuda_weight_version = key

    def quantize(self, x, *, gelu=False):
        if self._cast_activation_to_source:
            x = x.to(self.source_dtype)
        self._prepare(x)
        matrix = x.contiguous().reshape(-1, self.in_features)
        if gelu and matrix.dtype == torch.float32:
            matrix = torch.nn.functional.gelu(matrix, approximate="tanh")
            gelu = False
        if self.in_features in (128,1024,1536,3072,4096,5120,8960,13824,14336):
            from quant.kernels.nunchaku_cuda import extension
            return extension().humming_input(matrix, gelu, self.activation_bits)
        if gelu:
            matrix = torch.nn.functional.gelu(matrix, approximate="tanh")
        # Exact legacy rounding, also used as a portable shape fallback.
        qmax = (1 << (self.activation_bits - 1)) - 1
        scale = (matrix.float().abs().amax(-1, keepdim=True) / qmax).clamp_min(torch.finfo(matrix.dtype).tiny).to(matrix.dtype).float()
        codes = (matrix.float() / scale).to(matrix.dtype).float().round().clamp(-qmax, qmax).to(torch.int8)
        return codes, scale

    def forward_quantized(self, x, codes, scales):
        self._prepare(x)
        if not codes.numel():
            return torch.empty((*x.shape[:-1], self.out_features), dtype=self.source_dtype, device=x.device)
        fn = humming_api()[2]
        with torch.cuda.device(x.device):
            y = fn(self._humming_config, codes, self._cuda_weight, self._cuda_scales,
                   self._cuda_zeros, self._humming_bias, input_scale=scales, compute_config='{"use_batch_invariant": true}')
        return y.reshape(*x.shape[:-1], self.out_features)

    def forward(self, x):
        return self.forward_quantized(x, *self.quantize(x))

    def forward_gelu(self, x):
        return self.forward_quantized(x, *self.quantize(x, gelu=True))

    def _adapter_quantize(self, x, adapters):
        from quant.causal_runtime import enabled
        # BF16 autocast makes a separate FP32->BF16 copy at each low-rank GEMM.
        # Preserve the FP32 input for token quantization and the BF16 cast for TRACER.
        if (enabled("TRACER_FUSE_CORRECTION") and self.in_features in (1536,3072,5120)
                and not self._cast_activation_to_source
                and x.dtype == torch.float32 and torch.is_autocast_enabled("cuda")
                and torch.get_autocast_dtype("cuda") == torch.bfloat16
                and any(a.enabled for a in adapters)):
            self._prepare(x)
            from quant.kernels.nunchaku_cuda import extension
            codes, scales, value = extension().humming_input_adapter(
                x.contiguous().reshape(-1, self.in_features), self.activation_bits)
            return codes, scales, value.reshape(x.shape)
        codes, scales = self.quantize(x)
        return codes, scales, x

    @staticmethod
    def _tracer_correct(output, value, adapter):
        if not adapter.enabled:
            return output
        from torch.nn import functional as F
        from quant.causal_runtime import enabled
        correction = F.linear(F.linear(value, adapter.A), adapter.B)
        if (enabled("TRACER_FUSE_CORRECTION") and not torch.is_grad_enabled()
                and output.dtype == correction.dtype and output.is_contiguous()
                and correction.is_contiguous()):
            from quant.kernels.nunchaku_cuda import extension
            return extension().humming_adapter_add(output, correction, adapter.scaling)
        return output + (correction * adapter.scaling).to(output.dtype)

    def forward_tracer(self, x, adapter):
        codes, scales, value = self._adapter_quantize(x, (adapter,))
        return self._tracer_correct(self.forward_quantized(x, codes, scales), value, adapter)

    def forward_shared(self, x, layers):
        from quant.causal_runtime import enabled
        from quant.tracer import TracerLinear
        adapters = [a for a in layers if type(a) is TracerLinear]
        bases = [a.base if type(a) is TracerLinear else a for a in layers]
        if (not all(type(base) is HummingLinear and base.in_features == self.in_features
                    and base.activation_bits == self.activation_bits for base in bases)
                or any(a._forward_hooks or a._forward_pre_hooks for a in layers)
                or (adapters and (torch.is_grad_enabled() or not enabled("TRACER_FUSE_CORRECTION")))):
            return tuple(layer(x) for layer in layers)
        if not adapters:
            codes, scales = self.quantize(x)
            return tuple(base.forward_quantized(x, codes, scales) for base in bases)
        codes, scales, value = self._adapter_quantize(x, adapters)
        result=[]
        for layer, base in zip(layers, bases):
            output=base.forward_quantized(x, codes, scales)
            result.append(self._tracer_correct(output,value,layer) if type(layer) is TracerLinear else output)
        return tuple(result)


class HummingFFN(nn.Sequential):
    def forward(self, x):
        return self[2].forward_gelu(self[0](x))


class HummingDiffusersFFN(nn.Module):
    """Keep Diffusers net.* checkpoint paths while fusing GELU with activation packing."""
    def __init__(self, ffn):
        super().__init__()
        self.net = ffn.net
        self.train(ffn.training)

    def forward(self, x, *args, **kwargs):
        # Preserve hooks added after installation, deprecated arguments and
        # training behavior instead of bypassing observable submodule calls.
        if (self.training or torch.is_grad_enabled() or args or kwargs
                or any(m._forward_hooks or m._forward_pre_hooks for m in self.net)):
            from diffusers.models.attention import FeedForward
            return FeedForward.forward(self, x, *args, **kwargs)
        return self.net[2].forward_gelu(self.net[0].proj(x))


def fuse_humming_ffns(model):
    count = 0
    for module in model.modules():
        ffn = getattr(module, "ffn", None)
        if (type(ffn) is nn.Sequential and len(ffn)==3 and
            isinstance(ffn[1], nn.GELU) and ffn[1].approximate=="tanh" and
            type(ffn[2]) is HummingLinear):
            module.ffn = HummingFFN(*ffn)
            count += 1
        elif ffn is not None and get_env('TRACER_FUSE_DIFFUSERS_FFN', '1') != '0':
            from diffusers.models.attention import FeedForward
            from diffusers.models.activations import GELU
            if (type(ffn) is FeedForward and len(ffn.net) == 3
                    and type(ffn.net[0]) is GELU and ffn.net[0].approximate == 'tanh'
                    and type(ffn.net[1]) is nn.Dropout and ffn.net[1].p == 0
                    and type(ffn.net[2]) is HummingLinear
                    and not any(m._forward_hooks or m._forward_pre_hooks
                                for m in (ffn, *ffn.net))):
                module.ffn = HummingDiffusersFFN(ffn)
                count += 1
    return count
