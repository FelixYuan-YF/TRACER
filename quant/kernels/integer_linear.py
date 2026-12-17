"""Packed W3A8/W4A8/W4A6 integer Tensor Core inference for SM80+.

The integer MMA and scaled-epilogue design follows Nunchaku's W8A8 path
(src/kernels/zgemm/gemm_w8a8.cuh, commit 302e0e97024ebd68688fe890e5df83731edf7b54).
This is an independent Triton implementation: weights remain packed in global
memory and are unpacked to INT8 in registers, never to floating weights.
"""
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice
from quant.integer_weights import PLAIN_PRECISIONS


@triton.jit
def _quantize(X, Q, S, K: tl.constexpr, GROUP: tl.constexpr,
              GROUPS: tl.constexpr, LEGACY: tl.constexpr,
              TINY: tl.constexpr, BLOCK: tl.constexpr, QMAX: tl.constexpr):
    row, group = tl.program_id(0), tl.program_id(1)
    col = group * GROUP + tl.arange(0, BLOCK)
    mask = (col < K) & (tl.arange(0, BLOCK) < GROUP)
    raw = tl.load(X + row * K + col, mask, 0)
    value = raw.to(tl.float32)
    amax = tl.max(tl.abs(value), 0)
    # Match the correctly rounded CUDA A6 scale while retaining the A8 path.
    if QMAX == 31.:
        scale = tl.maximum(tl.div_rn(amax, QMAX), TINY)
    else:
        scale = tl.maximum(amax / QMAX, TINY)
    if LEGACY:
        scale = scale.to(raw.dtype).to(tl.float32)
    scaled = tl.div_rn(value, scale)
    if LEGACY:
        scaled = scaled.to(raw.dtype).to(tl.float32)
    quant = tl.minimum(tl.maximum(libdevice.nearbyint(scaled), -QMAX), QMAX).to(tl.int8)
    tl.store(Q + row * K + col, quant, mask)
    tl.store(S + row * GROUPS + group, scale)


@triton.jit
def _gemm(A, W, AS, WS, Z, BIAS, Y,
          M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
          BITS: tl.constexpr, STRIDE: tl.constexpr,
          WG: tl.constexpr, AG: tl.constexpr, NWG: tl.constexpr, NAG: tl.constexpr,
          HAS_BIAS: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    mi = tl.program_id(0) * BM + tl.arange(0, BM)
    ni = tl.program_id(1) * BN + tl.arange(0, BN)
    ki = tl.arange(0, BK)
    result = tl.full((BM, BN), 0, tl.float32)
    # A groupwise scale must be applied before combining different groups.
    for group in range(tl.cdiv(K, WG)):
        accum = tl.full((BM, BN), 0, tl.int32)
        zero = tl.load(Z + ni * NWG + group, ni < N, 0).to(tl.int32)
        for tile in range(tl.cdiv(WG, BK)):
            kk = group * WG + tile * BK + ki
            valid_k = (kk < K) & (tile * BK + ki < WG)
            a = tl.load(A + mi[:, None] * K + kk[None, :],
                        (mi[:, None] < M) & valid_k[None, :], 0)
            byte, shift = (kk * BITS) // 8, (kk * BITS) % 8
            low = tl.load(W + ni[None, :] * STRIDE + byte[:, None],
                          (ni[None, :] < N) & valid_k[:, None], 0).to(tl.int32)
            if BITS == 3:
                high = tl.load(W + ni[None, :] * STRIDE + byte[:, None] + 1,
                               (ni[None, :] < N) & valid_k[:, None] &
                               (byte[:, None] + 1 < STRIDE) & (shift[:, None] > 5), 0).to(tl.int32)
                low = low | (high << 8)
            code = (low >> shift[:, None]) & ((1 << BITS) - 1)
            w = tl.where(valid_k[:, None], code - zero[None, :], 0).to(tl.int8)
            accum = tl.dot(a, w, accum)
        ws = tl.load(WS + ni * NWG + group, ni < N, 0)
        ai = group * WG // AG
        asc = tl.load(AS + mi * NAG + ai, mi < M, 0)
        result += accum.to(tl.float32) * asc[:, None] * ws[None, :]
    if HAS_BIAS:
        result += tl.load(BIAS + ni, ni < N, 0).to(tl.float32)[None, :]
    tl.store(Y + mi[:, None] * N + ni[None, :], result,
             (mi[:, None] < M) & (ni[None, :] < N))


def quantize_activation(x, group_size=None, legacy=True, *, activation_bits=8):
    if activation_bits not in (6, 8):
        raise ValueError('Expected A6 or A8')
    if x.device.type != 'cuda' or x.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError('Integer inference requires CUDA FP16/BF16/FP32 activations')
    if x.ndim < 1 or x.shape[-1] <= 0:
        raise ValueError('Expected a nonempty feature dimension')
    x = x.contiguous()
    k = x.shape[-1]
    group = k if group_size is None else int(group_size)
    if group <= 0 or group > k:
        raise ValueError('Invalid activation group size')
    m = x.numel() // k
    q = torch.empty((m, k), dtype=torch.int8, device=x.device)
    scales = torch.empty((m, triton.cdiv(k, group)), dtype=torch.float32, device=x.device)
    if m:
        with torch.cuda.device(x.device):
            _quantize[(m, scales.shape[1])](x, q, scales, k, group, scales.shape[1], legacy,
                torch.finfo(x.dtype).tiny if legacy else 1e-8, triton.next_power_of_2(group),
                float((1 << (activation_bits - 1)) - 1), num_warps=4 if group <= 4096 else 8)
    return q, scales


def packed_linear(x, qweight, scales, zeros, bits, group_size, bias=None,
                  activation_group_size=None, legacy=True, *, tile=(32, 64, 64), output_dtype=None,
                  activation_bits=8):
    if (bits, activation_bits) not in PLAIN_PRECISIONS:
        raise ValueError('Expected W3A8, W4A8 or W4A6')
    if x.requires_grad and torch.is_grad_enabled():
        raise RuntimeError('Native integer linear is inference-only')
    if x.device.type != "cuda" or x.dtype not in (torch.float16, torch.bfloat16, torch.float32) or x.ndim < 1 or x.shape[-1] <= 0:
        raise ValueError("Expected CUDA FP16/BF16/FP32 activations with a nonempty feature dimension")
    if qweight.ndim != 2 or qweight.shape[0] == 0:
        raise ValueError("Expected nonempty 2D packed weights")
    k, n = x.shape[-1], qweight.shape[0]
    if not 0 < group_size <= k:
        raise ValueError("Invalid weight group size")
    if group_size != k and (group_size < 32 or group_size % 32):
        raise ValueError('Grouped native weights require a multiple-of-32 group size')
    ag = k if activation_group_size is None else activation_group_size
    if ag not in (k, group_size):
        raise ValueError('Activation groups must match weight groups or span the row')
    if k > 1_000_000:
        raise ValueError('Reduction is too wide for safe INT32 accumulation')
    if torch.cuda.get_device_capability(x.device)[0] < 8:
        raise ValueError('Native integer kernels require SM80 or newer')
    stride = triton.cdiv(k * bits, 8)
    ng = triton.cdiv(k, group_size)
    for tensor, dtype, shape in ((qweight, torch.uint8, (n, stride)),
                                 (scales, torch.float32, (n, ng)),
                                 (zeros, torch.int8, (n, ng))):
        if tensor.device != x.device or tensor.dtype != dtype or tuple(tensor.shape) != shape or not tensor.is_contiguous():
            raise ValueError('Invalid packed tensor shape/dtype/device/layout')
    output_dtype = x.dtype if output_dtype is None else output_dtype
    if output_dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError("Invalid output dtype")
    if bias is not None and (bias.device != x.device or bias.shape != (n,) or bias.dtype != output_dtype):
        raise ValueError('Invalid native bias')
    q, ascales = quantize_activation(x, ag, legacy, activation_bits=activation_bits)
    m = q.shape[0]
    y = torch.empty((*x.shape[:-1], n), dtype=output_dtype, device=x.device)
    if m:
        bm, bn, bk = tile
        with torch.cuda.device(x.device):
            _gemm[(triton.cdiv(m, bm), triton.cdiv(n, bn))](
                q, qweight, ascales, scales, zeros, bias if bias is not None else y, y,
                m, n, k, bits, stride, group_size, ag, ng, ascales.shape[1], bias is not None,
                bm, bn, bk, num_warps=4, num_stages=3)
    return y
