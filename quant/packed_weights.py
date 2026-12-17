"""Lossless bit-packed quantized weights; NOT a native integer GEMM backend.

Existing checkpoints contain rounded floating dequantized values, not their
original qparams. Store exact per-row/group value codebooks plus b-bit indices
instead of guessing scales or applying a second quantization pass.
"""
from __future__ import annotations

import math
import os

import numpy as np
import torch

from quant.checkpoint_compat import PACKED_CODEBOOK_FORMAT as FORMAT, canonical_format

INT_DTYPES = {torch.float16: torch.int16, torch.bfloat16: torch.int16,
              torch.float32: torch.int32, torch.float64: torch.int64}


def storage_mode():
    mode = os.environ.get('QUANT_STORAGE', 'floating')
    if mode not in {'packed', 'floating'}:
        raise ValueError('QUANT_STORAGE must be packed or floating')
    return mode


def pack_codes(codes, bits):
    """Each row is a separate little-endian bit stream (not one uint8/code)."""
    if not 2 <= bits <= 8: raise ValueError('Packed bits must be 2..8')
    if codes.dtype != torch.uint8 or codes.ndim != 2:
        raise ValueError('Codes must be a two-dimensional uint8 tensor')
    array = codes.detach().cpu().numpy()
    if np.any(array >= (1 << bits)): raise ValueError('Index exceeds bit range')
    planes = ((array[..., None] >> np.arange(bits, dtype=np.uint8)) & 1)
    return torch.from_numpy(np.packbits(planes.reshape(len(array), -1), axis=1, bitorder='little'))


def unpack_codes(packed, bits, width):
    if not 2 <= bits <= 8 or width <= 0: raise ValueError('Invalid bits/width')
    if packed.dtype != torch.uint8 or packed.ndim != 2 or packed.shape[1] != (width*bits+7)//8:
        raise ValueError('Invalid packed index shape/dtype')
    array = packed.detach().cpu().numpy()
    if bits == 4:
        # Decode nibbles directly. Expanding each bit then reducing bit planes
        # is expensive when preparing all linears of a 14B model on the host.
        if width % 2 and np.any(array[:, -1] & 0xF0):
            raise ValueError('Nonzero packed row padding')
        values = np.empty((len(array), array.shape[1] * 2), dtype=np.uint8)
        values[:, 0::2] = array & 0x0F
        values[:, 1::2] = array >> 4
        return torch.from_numpy(np.ascontiguousarray(values[:, :width]))
    if bits == 3:
        remainder = (width * 3) % 8
        if remainder and np.any(array[:, -1] >> remainder):
            raise ValueError('Nonzero packed row padding')
        groups = (width + 7) // 8
        if array.shape[1] != groups * 3:
            padded = np.zeros((len(array), groups * 3), dtype=np.uint8)
            padded[:, :array.shape[1]] = array
            array = padded
        a, b, c = array[:, 0::3], array[:, 1::3], array[:, 2::3]
        values = np.empty((len(array), groups * 8), dtype=np.uint8)
        values[:, 0::8] = a & 7
        values[:, 1::8] = (a >> 3) & 7
        values[:, 2::8] = ((a >> 6) | (b << 2)) & 7
        values[:, 3::8] = (b >> 1) & 7
        values[:, 4::8] = (b >> 4) & 7
        values[:, 5::8] = ((b >> 7) | (c << 1)) & 7
        values[:, 6::8] = (c >> 2) & 7
        values[:, 7::8] = c >> 5
        return torch.from_numpy(np.ascontiguousarray(values[:, :width]))
    raw = np.unpackbits(array, axis=1, bitorder='little')
    if np.any(raw[:, width*bits:]): raise ValueError('Nonzero packed row padding')
    values = raw[:, :width*bits].reshape(len(raw), width, bits)
    values = np.sum(values << np.arange(bits, dtype=np.uint8), axis=2, dtype=np.uint16).astype(np.uint8)
    return torch.from_numpy(values)


@torch.no_grad()
def pack_weight(weight, bits, group_size=None, row_chunk_size=32):
    if weight.ndim != 2 or weight.dtype not in INT_DTYPES or min(weight.shape) <= 0:
        raise ValueError('Expected a nonempty 2D floating linear weight')
    if not 2 <= bits <= 8 or row_chunk_size <= 0: raise ValueError('Invalid packed bits/chunk size')
    rows, width = weight.shape
    group = width if group_size is None or group_size == -1 else int(group_size)
    if group <= 0: raise ValueError('group_size must be positive or -1')
    group = min(group, width)
    groups, levels = math.ceil(width/group), 1 << bits
    packed = torch.empty((rows, (width*bits+7)//8), dtype=torch.uint8)
    books = torch.zeros((rows, groups, levels), dtype=weight.dtype)
    counts = torch.empty((rows, groups), dtype=torch.int16)
    integer_dtype = INT_DTYPES[weight.dtype]
    zero_counts = torch.empty(rows, dtype=torch.int64)
    zero_signs = []
    # Bound temporary sorting/bit-plane memory even for very wide projections.
    chunk = min(row_chunk_size, max(1, 262144//width))
    for start in range(0, rows, chunk):
        value = weight[start:start+chunk].detach().contiguous()
        if not bool(torch.isfinite(value).all()): raise ValueError('Cannot pack non-finite weights')
        raw = value.view(integer_dtype)
        zeros = value == 0
        zero_counts[start:start+len(value)] = zeros.sum(dim=1).cpu()
        zero_signs.append((raw[zeros] < 0).cpu().numpy())
        # Quantizers can emit both +0 and -0 for the SAME integer zero. Keep
        # one zero in the LUT and store only zero-entry sign bits separately.
        raw = raw.masked_fill(zeros, 0)
        count = len(raw)
        padding = groups*group-width
        if padding:
            raw = torch.cat((raw, raw[:, (groups-1)*group:(groups-1)*group+1].expand(-1,padding)), dim=1)
        raw = raw.reshape(-1,group)
        ordered, order = raw.sort(dim=1)
        first = torch.ones_like(ordered, dtype=torch.bool)
        first[:, 1:] = ordered[:, 1:] != ordered[:, :-1]
        ranks = first.cumsum(dim=1)-1
        cardinality = ranks[:, -1]+1
        if bool((cardinality > levels).any()):
            actual = int(cardinality.max())
            raise ValueError(f'Weight has {actual} distinct bit patterns per group, above {levels} for W{bits}; '
                             'not a valid quantized grid at this grouping. Specify the original group_size; '
                             'refusing to requantize or silently fall back to float.')
        codes = torch.empty_like(order, dtype=torch.uint8)
        codes.scatter_(1, order, ranks.to(torch.uint8))
        codebook = torch.zeros((len(raw),levels), device=raw.device, dtype=integer_dtype)
        row_ids = torch.arange(len(raw),device=raw.device)[:,None].expand_as(raw)
        codebook[row_ids[first],ranks[first]] = ordered[first]
        books[start:start+count] = codebook.view(weight.dtype).reshape(count,groups,levels).cpu()
        counts[start:start+count] = cardinality.reshape(count,groups).to(device='cpu',dtype=torch.int16)
        packed[start:start+count] = pack_codes(codes.reshape(count,-1)[:,:width],bits)
    result = dict(format=FORMAT, bits=int(bits), shape=[rows,width], group_size=group,
                  qweight=packed, codebooks=books, counts=counts)
    signs = np.concatenate(zero_signs)
    if signs.any():
        result['zero_signs'] = torch.from_numpy(np.packbits(signs, bitorder='little'))
        result['zero_offsets'] = torch.cat((torch.zeros(1,dtype=torch.int64),zero_counts.cumsum(0)))
    # Export is accepted only after exact storage-bit equality, including -0.
    for start in range(0,rows,chunk):
        restored = unpack_weight(result,row_start=start,row_stop=min(start+chunk,rows))
        original = weight[start:start+chunk].detach().contiguous().cpu()
        if not torch.equal(restored.view(integer_dtype),original.view(integer_dtype)):
            raise RuntimeError('Packed weight roundtrip failed')
    return result


def weight_shape(value):
    if isinstance(value, torch.Tensor): return tuple(value.shape)
    if not isinstance(value,dict) or canonical_format(value.get('format')) != FORMAT:
        raise ValueError('Unsupported quantized weight encoding')
    shape = value.get('shape')
    if not isinstance(shape,(list,tuple)) or len(shape)!=2 or any(type(n)!=int or n<=0 for n in shape):
        raise ValueError('Invalid packed shape')
    return tuple(shape)


def validate_packed(value):
    rows,width = weight_shape(value)
    bits,group = value.get('bits'),value.get('group_size')
    if type(bits)!=int or not 2<=bits<=8 or type(group)!=int or not 0<group<=width:
        raise ValueError('Invalid packed bits/group_size')
    books,counts,packed = value.get('codebooks'),value.get('counts'),value.get('qweight')
    groups=math.ceil(width/group)
    if not isinstance(books,torch.Tensor) or books.dtype not in INT_DTYPES or tuple(books.shape)!=(rows,groups,1<<bits):
        raise ValueError('Invalid codebook dtype/shape')
    if not isinstance(counts,torch.Tensor) or counts.dtype!=torch.int16 or tuple(counts.shape)!=(rows,groups):
        raise ValueError('Invalid codebook counts')
    if bool(((counts<=0)|(counts>(1<<bits))).any()): raise ValueError('Invalid codebook cardinality')
    if not isinstance(packed,torch.Tensor) or packed.dtype!=torch.uint8 or tuple(packed.shape)!=(rows,(width*bits+7)//8):
        raise ValueError('Invalid qweight dtype/shape')
    if 'zero_signs' in value or 'zero_offsets' in value:
        signs,offsets=value.get('zero_signs'),value.get('zero_offsets')
        if not isinstance(offsets,torch.Tensor) or offsets.dtype!=torch.int64 or tuple(offsets.shape)!=(rows+1,):
            raise ValueError('Invalid signed-zero offsets')
        if int(offsets[0])!=0 or bool(((offsets[1:]-offsets[:-1]<0)|(offsets[1:]-offsets[:-1]>width)).any()):
            raise ValueError('Invalid signed-zero counts')
        if not isinstance(signs,torch.Tensor) or signs.dtype!=torch.uint8 or tuple(signs.shape)!=((int(offsets[-1])+7)//8,):
            raise ValueError('Invalid signed-zero bits')
    return rows,width,bits,group


@torch.no_grad()
def unpack_weight(value, row_start=0, row_stop=None):
    if isinstance(value,torch.Tensor): return value[row_start:row_stop]
    rows,width,bits,group=validate_packed(value)
    stop=rows if row_stop is None else row_stop
    if not 0<=row_start<stop<=rows: raise ValueError('Invalid packed row range')
    codes=unpack_codes(value['qweight'][row_start:stop],bits,width).long()
    groups=torch.arange(width)//group
    books=value['codebooks'][row_start:stop].cpu()
    counts=value['counts'][row_start:stop].cpu()
    if bool((codes>=counts[:,groups]).any()): raise ValueError('Packed index refers to an unused codebook entry')
    integer_dtype=INT_DTYPES[books.dtype]
    result=books.contiguous().view(integer_dtype)[torch.arange(stop-row_start)[:,None],groups[None,:],codes]
    if 'zero_signs' in value:
        offsets=value['zero_offsets']
        first,last=int(offsets[row_start]),int(offsets[stop])
        packed_signs=value['zero_signs'][first//8:(last+7)//8].cpu().numpy()
        signs=np.unpackbits(packed_signs,bitorder='little')[first%8:first%8+last-first]
        zeros=result==0
        if not torch.equal(zeros.sum(1),offsets[row_start+1:stop+1].cpu()-offsets[row_start:stop].cpu()):
            raise ValueError('Signed-zero count does not match decoded weights')
        result[zeros]=torch.from_numpy(signs.astype(np.int64)).to(integer_dtype)*(-(1<<(books.element_size()*8-1)))
    return result.contiguous().view(books.dtype)


def tensor_bytes(value):
    if isinstance(value,torch.Tensor): return value.numel()*value.element_size()
    if isinstance(value,dict): return sum(tensor_bytes(item) for item in value.values())
    return 0


def storage_metadata(weights):
    packed=[value for value in weights.values() if isinstance(value,dict)]
    parameters=sum(math.prod(weight_shape(value)) for value in weights.values())
    floating_bytes=sum(math.prod(weight_shape(value))*value['codebooks'].element_size()
                       if isinstance(value,dict) else tensor_bytes(value) for value in weights.values())
    size=tensor_bytes(weights)
    return dict(encoding=FORMAT if packed else 'floating-dequantized',
                packed_layers=len(packed), tensor_bytes=size, floating_tensor_bytes=floating_bytes,
                effective_storage_bits_per_weight=8*size/parameters if parameters else 0.,
                tensor_compression_ratio=floating_bytes/size if size else 1.,
                runtime='unpack-to-floating-reference', native_integer_compute=False)
