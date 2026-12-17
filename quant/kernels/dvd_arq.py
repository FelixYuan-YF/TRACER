"""Shared DVDQuant activation quantization, independent of kernel backend."""
import math
import torch
import torch.nn.functional as F


def quantize_arq(x, bits, config):
    if not 2 <= bits <= 8:
        raise ValueError('Native DVDQuant requires activation bits in [2, 8]')
    if x.ndim < 1 or x.shape[-1] <= 0:
        raise ValueError('Expected a nonempty feature dimension')
    k = x.shape[-1]
    t = x.shape[-2] if x.ndim >= 2 else 1
    b = math.prod(x.shape[:-2]) if x.ndim >= 2 else 1
    rows = x.reshape(b, t, k).float()
    qmax = (1 << (bits - 1)) - 1
    if not t or not b:
        return rows.to(torch.int8), torch.empty((b, 0, 0), device=x.device), 1, 1
    if config.scale_mode == 'channel':
        scale = rows.abs().amax(1, keepdim=True).clamp_min(torch.finfo(torch.float32).tiny) / qmax
        codes = (rows / scale).round().clamp(-qmax-1, qmax).to(torch.int8)
        return codes.contiguous(), scale.contiguous(), t, 1
    tb, cb = config.token_block_size, config.channel_block_size
    nt, nc = (t + tb - 1) // tb, (k + cb - 1) // cb
    tiles = F.pad(rows, (0, nc * cb - k, 0, nt * tb - t)).reshape(b, nt, tb, nc, cb)
    scale = tiles.abs().amax((2, 4)).clamp_min(torch.finfo(torch.float32).tiny) / qmax
    codes = (tiles / scale[:, :, None, :, None]).round().clamp(-qmax-1, qmax).to(torch.int8)
    return codes.reshape(b, nt * tb, nc * cb)[:, :t, :k].contiguous(), scale.contiguous(), tb, cb
