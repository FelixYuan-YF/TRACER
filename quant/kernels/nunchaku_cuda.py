"""Direct CUDA derivative of pinned Nunchaku W8A8. See cuda/PROVENANCE.md.

Weights are converted once to low-bit MMA fragment order, without requantization.
The build is lazy; ordinary CPU imports and reference inference need no toolkit.
"""
from functools import lru_cache
import os
from pathlib import Path
import torch
from quant.integer_weights import PLAIN_PRECISIONS
from quant.runtime_env import get_env


@lru_cache(maxsize=1)
def extension():
    from torch.utils import cpp_extension
    toolkit = get_env('TRACER_CUDA_HOME', os.environ.get('CUDA_HOME'))
    if toolkit is None and Path('/usr/local/cuda-12.4').exists():
        toolkit = '/usr/local/cuda-12.4'
    if toolkit is not None:
        cpp_extension.CUDA_HOME = toolkit
    default = Path.home()/'.cache/tracer_cuda'
    build = Path(get_env('TRACER_CUDA_BUILD_DIR', str(default)))
    build.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault('MAX_JOBS', '2')
    # Build for the selected GPU; callers can request a multi-arch build explicitly.
    major, minor = torch.cuda.get_device_capability()
    os.environ.setdefault('TORCH_CUDA_ARCH_LIST', f'{major}.{minor}')
    root = Path(__file__).parent/'cuda'
    return cpp_extension.load(name='tracer_nunchaku_cuda',
        sources=[str(root/'bindings.cpp'), str(root/'kernels.cu'), str(root/'dvd.cu'), str(root/'dvd_input.cu'), str(root/'humming_input.cu')],
        extra_cflags=['-O3'], extra_cuda_cflags=['-O3', '-lineinfo', '--expt-relaxed-constexpr', '--fmad=false'],
        build_directory=str(build), verbose=get_env('TRACER_CUDA_VERBOSE') == '1')


def prepare_weight(qweight, k, bits):
    return extension().prepare(qweight, k, bits)[0]


def _select_tile(m, n, k, group_size, capability):
    # Ada measurements: smaller N tiles reduce register pressure for grouped
    # scales and underfilled small-M grids. Keep large ungrouped tiles for reuse.
    # Other architectures retain the pre-optimization dispatch until measured.
    if capability != (8, 9):
        return (64 if m < 256 or group_size < k else 256), 128
    if m < 1024:
        return (256, 64) if group_size < k and m >= 512 and n >= 4096 else (64, 64)
    return (256, 64) if group_size < k else (256, 128)


def packed_linear(x, packed_weight, scales, zeros, bits, group_size, bias=None,
                  activation_group_size=None, legacy=True, *, output_dtype=None, tile=None, tile_n=None,
                  prepared_parameters=None, activation_bits=8):
    if (bits, activation_bits) not in PLAIN_PRECISIONS:
        raise ValueError('Expected W3A8, W4A8 or W4A6')
    if x.requires_grad and torch.is_grad_enabled():
        raise RuntimeError('CUDA integer linear is inference-only')
    if x.device.type != 'cuda' or x.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError('Expected CUDA FP16/BF16/FP32 input')
    if x.ndim < 1 or x.shape[-1] <= 0:
        raise ValueError('Expected nonempty feature dimension')
    capability = torch.cuda.get_device_capability(x.device)
    if capability[0] < 8:
        raise ValueError('Nunchaku CUDA derivative requires SM80+')
    k, n = x.shape[-1], scales.shape[0]
    ag = k if activation_group_size is None else activation_group_size
    if not 0 < group_size <= k or (group_size != k and group_size % 32) or ag not in (k, group_size):
        raise ValueError('Invalid weight/activation group')
    output_dtype = x.dtype if output_dtype is None else output_dtype
    dtype = {torch.float16: 5, torch.float32: 6, torch.bfloat16: 15}[output_dtype]
    m = x.numel()//k
    selected_m, selected_n = _select_tile(m, n, k, group_size, capability)
    bm = selected_m if tile is None else tile
    bn = (selected_n if tile is None else 128) if tile_n is None else tile_n
    with torch.cuda.device(x.device):
        ext = extension()
        a, ascales = ext.quantize(x.contiguous().reshape(m,k), ag, legacy, bm, activation_bits)
        if prepared_parameters is None:
            ws = scales.T.contiguous().reshape_as(scales)
            zs = zeros.T.contiguous().reshape_as(zeros)
        else:
            ws, zs = prepared_parameters
        y = ext.gemm_tiled(a, packed_weight, ascales, ws, zs, bias, m, k,
                     group_size, ag, bits, bm, dtype, bn)
    return y.reshape(*x.shape[:-1], n)






