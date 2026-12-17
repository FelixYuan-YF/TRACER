"""Activation precision must survive installation, packed GEMM and fusion."""

import pytest
import torch
from torch import nn

from quant.activation import install_activation_quantization
from quant.fake_quant import fake_quantize_activation
from quant.humming_linear import HummingLinear
from quant.integer_linear import IntegerLinear, install_integer_linears
from quant.integer_weights import LINEARS_FORMAT, convert_checkpoint, recover_weight


def weight(width=64, bits=4):
    grid = (torch.arange(64 * width).reshape(64, width) % (1 << bits)) - (1 << (bits - 1))
    return recover_weight((grid / 32).bfloat16(), bits)


@pytest.mark.parametrize('activation_bits,limit', [(6, 31), (8, 127)])
@pytest.mark.parametrize('dtype', [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize('gelu', [False, True])
def test_humming_portable_token_quantization(monkeypatch, activation_bits, limit, dtype, gelu):
    layer = HummingLinear(weight(), activation_bits=activation_bits)
    monkeypatch.setattr(layer, '_prepare', lambda x: None)
    x = torch.zeros((3, 64), dtype=dtype)
    x[1] = torch.linspace(-limit, limit, 64)
    x[2, :6] = torch.tensor([-limit, limit, -1.5, -0.5, 0.5, 1.5])
    codes, scale = layer.quantize(x, gelu=gelu)
    assert codes.dtype == torch.int8 and int(codes.abs().max()) == limit
    assert torch.isfinite(scale).all() and (scale > 0).all()
    ref = torch.nn.functional.gelu(x, approximate='tanh') if gelu else x
    assert torch.equal((codes * scale).to(dtype), fake_quantize_activation(ref, activation_bits, 'token'))


def test_mixed_precision_projections_do_not_share_activation_codes(monkeypatch):
    layers = [HummingLinear(weight(), activation_bits=bits) for bits in (6, 8)]
    for layer in layers:
        monkeypatch.setattr(layer, '_prepare', lambda x: None)
        monkeypatch.setattr(layer, 'forward_quantized', lambda x, codes, scales: codes)
    a6, a8 = layers[0].forward_shared(torch.ones(1, 64), layers)
    assert (a6 == 31).all() and (a8 == 127).all()


def test_integer_install_checks_all_wrappers_before_replacement():
    model = nn.Module()
    model.blocks = nn.ModuleList([nn.Linear(64, 64, dtype=torch.bfloat16) for _ in range(2)])
    install_activation_quantization(model, 6)
    entries = {f'blocks.{i}': dict(kind='linear', weight=weight()) for i in range(2)}
    payload = dict(format=LINEARS_FORMAT, layers=entries)
    model.blocks[1].bits = 8
    with pytest.raises(ValueError, match='token-wise A6'):
        install_integer_linears(model, payload, activation_bits=6)
    assert not any(isinstance(layer, IntegerLinear) for layer in model.modules())
    model.blocks[1].bits = 6
    assert install_integer_linears(model, payload) == 2
    assert all(layer.activation_bits == 6 for layer in model.blocks)


def test_reject_unavailable_integer_combinations():
    with pytest.raises(ValueError, match='W4A6'):
        convert_checkpoint(dict(weight_bits=3, activation_bits=6, linears={}))
    with pytest.raises(ValueError, match='W4A6'):
        IntegerLinear(weight(bits=3), activation_bits=6)
    with pytest.raises(ValueError, match='token-wise'):
        convert_checkpoint(dict(weight_bits=4, activation_bits=6, activation_granularity='tensor', linears={}))


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA and build tools required')
@torch.no_grad()
def test_cuda_w4a6_packed_gemm_and_fused_input():
    if torch.cuda.get_device_capability()[0] < 8:
        pytest.skip('Integer inference requires SM80 or newer')
    from quant.kernels.nunchaku_cuda import extension
    from quant.kernels.integer_linear import quantize_activation
    from quant.packed_weights import unpack_codes

    k = 1536
    w = weight(k)
    x = torch.linspace(-31, 31, k, device='cuda').repeat(3, 1)
    x[0].zero_()
    x[1].mul_(0.125)
    q, scale = quantize_activation(x, activation_bits=6)
    assert q.abs().max() == 31
    assert torch.equal(q * scale, fake_quantize_activation(x, 6, 'token'))
    ext = extension()
    codes, scales, adapter_input = ext.humming_input_adapter(x, 6)
    assert torch.equal(codes, q) and torch.equal(scales, scale)
    assert torch.equal(adapter_input, x.bfloat16())
    assert ext.humming_input(x, False)[0].abs().max() == 127
    packed, packed_scales = ext.quantize(x, k, True, 64, 6)
    assert torch.equal(packed_scales, scale)
    for fn in (ext.quantize_cached, ext.quantize_unfused):
        other, other_scales = fn(x, k, True, 64, 6)
        assert torch.equal(other, packed) and torch.equal(other_scales, scale)
    codes, scales = ext.humming_input(x.bfloat16(), True, 6)
    gelu = nn.functional.gelu(x.bfloat16(), approximate='tanh')
    assert torch.equal((codes * scales).bfloat16(), fake_quantize_activation(gelu, 6, 'token'))

    # All products and sums fit exactly in FP32 for this integer fixture.
    grid = unpack_codes(w['qweight'], 4, k).float() - w['zeros']
    expected = ((q.float().cpu() @ grid.T) * scale.cpu() * w['scales'].T).bfloat16()
    for backend in ('triton', 'nunchaku-cuda'):
        layer = IntegerLinear(w, device='cuda', activation_bits=6, backend=backend)
        assert torch.equal(layer(x).cpu(), expected)
