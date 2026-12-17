"""Checked recovery of integer grids from rounded legacy quantized weights.

A recovered scale is not necessarily the original calibration scale. Export
requires exact numerical reconstruction in the source dtype (signed zero is
canonicalized). Native integer accumulation has different rounding from fake
quantization followed by a floating GEMM.
"""
from __future__ import annotations

import math
import torch
from quant.checkpoint_compat import (
    canonical_format,
    DVDQUANT_FORMAT,
    INTEGER_GRID_FORMAT as FORMAT,
    INTEGER_LINEARS_FORMAT as LINEARS_FORMAT,
    MATRIXGAME2_FORMAT,
    SVDQUANT_FORMAT,
)
from quant.packed_weights import pack_codes, unpack_codes, unpack_weight, weight_shape

PLAIN_PRECISIONS = ((3, 8), (4, 8), (4, 6))


@torch.no_grad()
def recover_weight(weight, bits, group_size=None, *, device='cpu', chunk_rows=32):
    rows, width = weight_shape(weight)
    if bits not in (3, 4) or chunk_rows <= 0:
        raise ValueError('Expected W3/W4 and a positive chunk size')
    group = width if group_size in (None, -1) else min(int(group_size), width)
    if group <= 0:
        raise ValueError('Invalid weight group size')
    ng, levels = math.ceil(width / group), 1 << bits
    packed = torch.empty((rows, (width * bits + 7) // 8), dtype=torch.uint8)
    scales = torch.empty((rows, ng), dtype=torch.float32)
    zeros = torch.empty((rows, ng), dtype=torch.int8)
    source_dtype = None
    for start in range(0, rows, chunk_rows):
        original = unpack_weight(weight, row_start=start, row_stop=min(start + chunk_rows, rows)).to(device)
        if original.dtype not in (torch.float16, torch.bfloat16):
            raise ValueError('Exact grid recovery currently requires FP16/BF16 source weights')
        if not torch.isfinite(original).all():
            raise ValueError('Non-finite source weight')
        source_dtype = original.dtype
        count = len(original)
        padded = torch.nn.functional.pad(original, (0, ng * group - width)).reshape(-1, group)
        values = padded.float()
        nonzero = values != 0
        unit = torch.where(nonzero, values.abs(), float('inf')).amin(1)
        all_zero = ~nonzero.any(1)
        unit[all_zero] = 1
        # Rounding bins determine all positive scales consistent with the
        # already-rounded source. The final cast/equality check is authoritative.
        lower = (torch.nextafter(padded, torch.full_like(padded, -float('inf'))).float() + values) * .5
        upper = (torch.nextafter(padded, torch.full_like(padded, float('inf'))).float() + values) * .5
        found = all_zero.clone()
        out_q = torch.zeros_like(values, dtype=torch.int16)
        out_s = torch.ones(len(values), device=device)
        for divisor in range(1, levels):
            pending = (~found).nonzero().flatten()
            if pending.numel() == 0:
                break
            v = values[pending]
            q = torch.round(v / (unit[pending, None] / divisor))
            safe_q = torch.where(q != 0, q, 1)
            lo = torch.where(q > 0, lower[pending], upper[pending]) / safe_q
            hi = torch.where(q > 0, upper[pending], lower[pending]) / safe_q
            lo = torch.where(q != 0, lo, -float('inf')).amax(1)
            hi = torch.where(q != 0, hi, float('inf')).amin(1)
            midpoint = (lo + hi) * .5
            candidate = torch.where(torch.isfinite(midpoint), midpoint,
                                    torch.maximum(lo, unit[pending] / divisor))
            zero = -q.amin(1).clamp(max=0)
            span = q.amax(1).clamp(min=0) + zero
            reconstructed = (q * candidate[:, None]).to(source_dtype)
            ok = ((lo <= hi) & (candidate > 0) & torch.isfinite(candidate) &
                  (span < levels) & (reconstructed == padded[pending]).all(1))
            accepted = pending[ok]
            out_q[accepted] = q[ok].to(torch.int16)
            out_s[accepted] = candidate[ok]
            found[accepted] = True
        if not found.all():
            failed = (~found).nonzero().flatten()
            first = int(failed[0])
            raise ValueError(f'No exact W{bits} integer grid: row {start + first // ng}, '
                             f'group {first % ng}; refusing to requantize ({len(failed)} failed groups in chunk)')
        zero = -out_q.amin(1).clamp(max=0)
        codes = (out_q + zero[:, None]).reshape(count, -1)[:, :width].to(torch.uint8)
        packed[start:start + count] = pack_codes(codes, bits)
        scales[start:start + count] = out_s.reshape(count, ng).cpu()
        zeros[start:start + count] = zero.reshape(count, ng).to(device='cpu', dtype=torch.int8)
    result = dict(format=FORMAT, bits=bits, shape=[rows, width], group_size=group,
                  qweight=packed, scales=scales, zeros=zeros,
                  source_dtype=str(source_dtype).removeprefix('torch.'),
                  reconstruction='exact-source-dtype-except-signed-zero')
    # Check the serialized representation, including bit packing, independently.
    for start in range(0, rows, chunk_rows):
        stop = min(rows, start + chunk_rows)
        decoded = restore_weight(result, row_start=start, row_stop=stop)
        original = unpack_weight(weight, row_start=start, row_stop=stop).cpu()
        if not torch.equal(decoded, original):
            raise RuntimeError('Serialized integer grid failed exact reconstruction')
    return result


def validate_weight(value):
    if not isinstance(value, dict) or canonical_format(value.get('format')) != FORMAT:
        raise ValueError('Unsupported integer weight format')
    shape = value.get('shape')
    if not isinstance(shape, (tuple, list)) or len(shape) != 2 or any(type(v) != int or v <= 0 for v in shape):
        raise ValueError('Invalid integer weight shape')
    n, k = shape
    bits, group = value.get('bits'), value.get('group_size')
    if bits not in (3, 4) or type(group) != int or not 0 < group <= k:
        raise ValueError('Invalid integer bit width/group size')
    ng = math.ceil(k / group)
    for key, dtype, expected in (('qweight', torch.uint8, (n, (k * bits + 7) // 8)),
                                 ('scales', torch.float32, (n, ng)), ('zeros', torch.int8, (n, ng))):
        t = value.get(key)
        if not isinstance(t, torch.Tensor) or t.dtype != dtype or tuple(t.shape) != expected:
            raise ValueError(f'Invalid integer {key}')
    if not torch.isfinite(value['scales']).all() or not (value['scales'] > 0).all():
        raise ValueError('Integer scales must be finite and positive')
    if not ((value['zeros'] >= 0) & (value['zeros'] < 1 << bits)).all():
        raise ValueError('Integer zero points exceed the code range')
    if value.get('source_dtype') not in ('float16', 'bfloat16'):
        raise ValueError('Unsupported source dtype')
    return n, k, bits, group


def restore_weight(value, row_start=0, row_stop=None):
    n, k, bits, group = validate_weight(value)
    stop = n if row_stop is None else row_stop
    if not 0 <= row_start < stop <= n:
        raise ValueError('Invalid row range')
    codes = unpack_codes(value['qweight'][row_start:stop], bits, k).float()
    index = torch.arange(k) // group
    zero = value['zeros'][row_start:stop].cpu()[:, index]
    scale = value['scales'][row_start:stop].cpu()[:, index]
    return ((codes - zero) * scale).to(getattr(torch, value['source_dtype']))


def storage_bytes(value):
    return sum(value[key].numel() * value[key].element_size() for key in ('qweight', 'scales', 'zeros'))


@torch.no_grad()
def convert_checkpoint(checkpoint, *, device='cpu', chunk_rows=32, progress=None):
    """Convert existing weights without recalibration; never modify the input."""
    bits = checkpoint.get('weight_bits')
    activation_bits = checkpoint.get('activation_bits')
    if (bits, activation_bits) not in PLAIN_PRECISIONS:
        raise ValueError('Checkpoint conversion supports W3A8, W4A8 and W4A6')
    # MG2 GPTQ/TurboBoA uses `weights`; optional baselines use `linears`.
    model_format = canonical_format(checkpoint.get('format'))
    payload_key = 'weights' if model_format == MATRIXGAME2_FORMAT and 'weights' in checkpoint else 'linears'
    if payload_key == 'weights' and 'linears' in checkpoint:
        raise ValueError('Ambiguous Matrix-Game-2 weights/linears payload')
    payload = checkpoint[payload_key]
    source_format = canonical_format(payload.get('format'))
    if source_format == LINEARS_FORMAT:
        raise ValueError('Checkpoint is already converted')
    if activation_bits == 6 and source_format is not None:
        raise ValueError('W4A6 conversion requires plain GPTQ or TurboBoA linears')
    report = checkpoint.get('report', {})
    metadata = {}
    if source_format == SVDQUANT_FORMAT:
        kind, entries = 'svdquant', payload['layers']
        metadata['preserved'] = payload.get('preserved', [])
    elif source_format == DVDQUANT_FORMAT:
        kind, entries = 'dvdquant', payload['layers']
        metadata['config'] = payload['config']
    elif source_format is None:
        kind, entries = 'linear', payload
        if checkpoint.get('activation_granularity', 'token') != 'token':
            raise ValueError('Plain integer linears require token-wise activation quantization')
    else:
        raise ValueError(f'Unsupported source linears format: {source_format}')
    converted, original_bytes, packed_bytes = {}, 0, 0
    for index, (name, entry) in enumerate(entries.items()):
        if kind == 'svdquant':
            state = entry['state']
            weight, group = state['weight'], entry['group_size']
            if entry['activation_bits'] != 8:
                raise ValueError(f'{name}: expected A8')
            aux = {key: value for key, value in state.items() if key != 'weight'}
        elif kind == 'dvdquant':
            weight, group, aux = entry['weight'], None, {'bias': entry.get('bias')}
        else:
            weight, group, aux = entry, None, {}
            if isinstance(weight, dict):
                group = weight.get('group_size')
            elif report.get('weight_granularity') == 'per_group':
                group = report.get('weight_group_size')
                if not group:
                    raise ValueError('Missing original weight_group_size')
        try:
            native = recover_weight(weight, bits, group, device=device, chunk_rows=chunk_rows)
        except ValueError as error:
            raise ValueError(f'{name}: {error}') from error
        if kind != 'dvdquant' and native['group_size'] != native['shape'][1] and (native['group_size'] < 32 or native['group_size'] % 32):
            raise ValueError(f'{name}: native grouped weights require a multiple-of-32 group size')
        converted[name] = dict(kind=kind, weight=native, **aux)
        n, k = native['shape']
        original_bytes += n * k * 2
        packed_bytes += storage_bytes(native)
        if progress:
            progress(index + 1, len(entries), name)
    if not converted:
        raise ValueError('No quantized linears found')
    result = dict(checkpoint)
    if 'format' in result:
        result['format'] = model_format
    result[payload_key] = dict(format=LINEARS_FORMAT, source_format=source_format,
                             layers=converted, **metadata)
    result['weight_storage'] = dict(format=LINEARS_FORMAT, native_integer_compute=True,
        runtime='integer-int8-mma' if kind != 'dvdquant' else 'integer-products-channel-scaled-reduction',
        original_weight_bytes=original_bytes, packed_weight_bytes=packed_bytes,
        num_linears=len(converted), reconstruction='exact-source-dtype-except-signed-zero',
        rounding_note='Integer GEMM is not bitwise equivalent to fake-quantized floating GEMM')
    return result
