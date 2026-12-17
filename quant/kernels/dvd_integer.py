"""DVDQuant packed integer products with reduction-axis activation scales.

Channel ARQ has a distinct scale for every reduction channel. Integer products
must be scaled BEFORE reduction, so this path uses SIMT integer multiplication
and FP32 scaled reduction, not a falsely claimed single INT8 Tensor Core GEMM.
Neither activations nor weights are dequantized into a floating GEMM matrix.
"""
import torch
import triton
import triton.language as tl


from quant.kernels.dvd_arq import quantize_arq


@triton.jit
def _products(A, W, AS, WS, Z, P,
              M: tl.constexpr, N: tl.constexpr, K: tl.constexpr, T: tl.constexpr,
              BITS: tl.constexpr, STRIDE: tl.constexpr, WG: tl.constexpr, NWG: tl.constexpr,
              TB: tl.constexpr, CB: tl.constexpr, NT: tl.constexpr, NC: tl.constexpr,
              BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, CHUNK: tl.constexpr):
    mi = tl.program_id(0) * BM + tl.arange(0, BM)
    ni = tl.program_id(1) * BN + tl.arange(0, BN)
    split = tl.program_id(2)
    result = tl.full((BM, BN), 0, tl.float32)
    for tile in range(CHUNK // BK):
        kk = split * CHUNK + tile * BK + tl.arange(0, BK)
        a = tl.load(A + mi[:, None] * K + kk[None, :], (mi[:, None] < M) & (kk[None, :] < K), 0).to(tl.int32)
        byte, shift = kk * BITS // 8, kk * BITS % 8
        low = tl.load(W + ni[:, None] * STRIDE + byte[None, :],
                      (ni[:, None] < N) & (kk[None, :] < K), 0).to(tl.int32)
        if BITS == 3:
            high = tl.load(W + ni[:, None] * STRIDE + byte[None, :] + 1,
                           (ni[:, None] < N) & (kk[None, :] < K) &
                           (byte[None, :] + 1 < STRIDE) & (shift[None, :] > 5), 0).to(tl.int32)
            low = low | (high << 8)
        zero = tl.load(Z + ni[:, None] * NWG + kk[None, :] // WG,
                       (ni[:, None] < N) & (kk[None, :] < K), 0).to(tl.int32)
        w = ((low >> shift[None, :]) & ((1 << BITS) - 1)) - zero
        asc = tl.load(AS + (mi[:, None] // T * NT + mi[:, None] % T // TB) * NC + kk[None, :] // CB,
                      (mi[:, None] < M) & (kk[None, :] < K), 0)
        ws = tl.load(WS + ni[:, None] * NWG + kk[None, :] // WG,
                     (ni[:, None] < N) & (kk[None, :] < K), 0)
        # Both multiplicands and the product are integer. Float scales cannot
        # be factored across K for channel ARQ; retain the original formula.
        product = a[:, None, :] * w[None, :, :]
        result += tl.sum(product.to(tl.float32) * asc[:, None, :] * ws[None, :, :], 2)
    tl.store(P + (split * M + mi[:, None]) * N + ni[None, :], result,
             (mi[:, None] < M) & (ni[None, :] < N))


@triton.jit
def _finish(P, B, Y, M: tl.constexpr, N: tl.constexpr, S: tl.constexpr,
            HAS_BIAS: tl.constexpr, BS: tl.constexpr, BLOCK: tl.constexpr):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    split = tl.arange(0, BS)
    value = tl.sum(tl.load(P + split[:, None] * M * N + index[None, :],
                         (split[:, None] < S) & (index[None, :] < M * N), 0), 0)
    if HAS_BIAS:
        value += tl.load(B + index % N, index < M * N, 0).to(tl.float32)
    tl.store(Y + index, value, index < M * N)


def dvd_linear(rotated, qweight, scales, zeros, bits, group_size, activation_bits, config, bias, output_dtype):
    if rotated.requires_grad and torch.is_grad_enabled():
        raise RuntimeError('Native DVDQuant is inference-only')
    if rotated.device.type != 'cuda' or rotated.dtype != torch.float32:
        raise ValueError('Expected CUDA FP32 rotated activations')
    if torch.cuda.get_device_capability(rotated.device)[0] < 8:
        raise ValueError('Native DVDQuant requires SM80 or newer')
    if bits not in (3, 4) or output_dtype not in (torch.float16, torch.bfloat16):
        raise ValueError('Expected packed W3/W4 and FP16/BF16 output')
    k, n = rotated.shape[-1], qweight.shape[0]
    ng = triton.cdiv(k, group_size)
    for tensor, dtype, shape in ((qweight, torch.uint8, (n, triton.cdiv(k * bits, 8))),
                                 (scales, torch.float32, (n, ng)), (zeros, torch.int8, (n, ng))):
        if tensor.dtype != dtype or tensor.device != rotated.device or tuple(tensor.shape) != shape or not tensor.is_contiguous():
            raise ValueError('Invalid native DVDQuant weight tensor')
    if bias is not None and (bias.dtype != output_dtype or bias.device != rotated.device or bias.shape != (n,)):
        raise ValueError('Invalid native DVDQuant bias')
    q, asc, tb, cb = quantize_arq(rotated, activation_bits, config)
    b, t, _ = q.shape
    m = b * t
    y = torch.empty((*rotated.shape[:-1], n), dtype=output_dtype, device=rotated.device)
    if not m:
        return y
    chunk, bm, bn, bk = 1024, 4, 8, 128
    splits = triton.cdiv(k, chunk)
    partial = torch.empty((splits, m, n), device=rotated.device, dtype=torch.float32)
    with torch.cuda.device(rotated.device):
        _products[(triton.cdiv(m, bm), triton.cdiv(n, bn), splits)](
            q, qweight, asc, scales, zeros, partial, m, n, k, t, bits, qweight.shape[1],
            group_size, ng, tb, cb, asc.shape[1], asc.shape[2], bm, bn, bk, chunk,
            num_warps=4, enable_fp_fusion=False)
        _finish[(triton.cdiv(m*n, 128),)](partial, bias if bias is not None else y, y,
            m, n, splits, bias is not None, triton.next_power_of_2(splits), 128, num_warps=4)
    return y
