"""CPU checks of the deployed TRACER correction and checkpoint boundaries."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from quant.tracer import (
    TracerLinear,
    install_tracer_layers,
    load_tracer_state,
)
from quant.fake_quant import fake_quantize_activation
from quant.activation import ActivationQuantLinear
from quant.tracer_checkpoint import (
    TRACER_CHECKPOINT_FORMAT,
    validate_tracer_args,
    validate_tracer_checkpoint,
    validate_source_bits,
)


def correction_layer(rank=2, alpha=6.0):
    linear = nn.Linear(4, 3, bias=True)
    with torch.no_grad():
        linear.weight.copy_(torch.arange(12).reshape(3, 4) / 10)
        linear.bias.copy_(torch.tensor([0.2, -0.7, 1.1]))
    layer = TracerLinear(ActivationQuantLinear(linear, bits=3), rank, alpha)
    state = {
        "A": (torch.arange(rank * 4).reshape(rank, 4) + 1).float() / 7,
        "B": (torch.arange(3 * rank).reshape(3, rank) - 2).float() / 5,
    }
    load_tracer_state({"attn.k": layer}, {"attn.k": state})
    return layer, state


def test_additive_forward_uses_pre_quantizer_inputs_and_preserves_base(monkeypatch):
    monkeypatch.setenv("TRACER_FUSE_CORRECTION", "0")
    layer, state = correction_layer()
    value = torch.tensor([[0.19, -0.37, 0.64, 1.0], [-0.82, 0.13, 1.0, 0.27]])
    original = value.clone()
    base_before = {key: tensor.clone() for key, tensor in layer.base.state_dict().items()}
    quantized = fake_quantize_activation(value, 3, "token")
    full_correction = (6.0 / 2) * (state["B"] @ state["A"])
    expected_base = quantized @ layer.base.linear.weight.T + layer.base.linear.bias
    expected = expected_base + value @ full_correction.T
    with torch.no_grad():
        actual = layer(value)
    torch.testing.assert_close(actual, expected)
    # This fixture distinguishes the required input from quantized branch input.
    assert not torch.allclose(actual, expected_base + quantized @ full_correction.T)
    torch.testing.assert_close(value, original, rtol=0, atol=0)
    for key, tensor in layer.base.state_dict().items():
        torch.testing.assert_close(tensor, base_before[key], rtol=0, atol=0)


@pytest.mark.parametrize("rank", [2, 8, 32])
def test_checkpoint_rank_and_scale_work_with_static_factors_across_calls(rank):
    layer, state = correction_layer(rank=rank, alpha=12.0)
    factors_before = (layer.A.detach().clone(), layer.B.detach().clone())
    factor_objects = (id(layer.A), id(layer.B))
    for shape in ((2, 4), (2, 3, 4), (1, 1, 4)):
        value = torch.linspace(-1, 1, torch.tensor(shape).prod().item()).reshape(shape)
        expected = layer.base(value) + value @ ((12.0 / rank) * state["B"] @ state["A"]).T
        with torch.no_grad():
            # Dense and factored matmuls associate float32 sums differently.
            torch.testing.assert_close(layer(value), expected, rtol=1e-5, atol=1e-5)
        assert (id(layer.A), id(layer.B)) == factor_objects
        torch.testing.assert_close(layer.A, factors_before[0], rtol=0, atol=0)
        torch.testing.assert_close(layer.B, factors_before[1], rtol=0, atol=0)


def test_disabled_correction_and_zero_initialization_equal_base():
    base = ActivationQuantLinear(nn.Linear(4, 3), bits=8)
    layer = TracerLinear(base, rank=8, alpha=32)
    value = torch.tensor([[0.19, -0.37, 0.64, 1.0]])
    torch.testing.assert_close(layer(value), base(value), rtol=0, atol=0)
    with torch.no_grad():
        layer.A.fill_(1)
        layer.B.fill_(1)
    layer.enabled = False
    torch.testing.assert_close(layer(value), base(value), rtol=0, atol=0)


def test_install_and_load_target_only_selected_kv_projections():
    class TinyAttention(nn.Module):
        def __init__(self):
            super().__init__()
            self.attn = nn.ModuleDict({
                name: ActivationQuantLinear(nn.Linear(4, 3), bits=8)
                for name in ("q", "k", "v", "o")
            })

    model = TinyAttention()
    original = {name: module for name, module in model.attn.items()}
    adapters = install_tracer_layers(model, target_patterns=("attn.k", "attn.v"), rank=2, alpha=6)
    assert set(adapters) == {"attn.k", "attn.v"}
    assert model.attn.q is original["q"] and model.attn.o is original["o"]
    assert model.attn.k.base is original["k"] and model.attn.v.base is original["v"]
    _, state = correction_layer()
    load_tracer_state(adapters, {name: state for name in adapters})
    with torch.no_grad():
        state["A"].zero_()
    assert torch.count_nonzero(model.attn.k.A) > 0
    assert model.attn.k.A.data_ptr() != model.attn.v.A.data_ptr()
    before = model.attn.k.A.detach().clone()
    with pytest.raises(KeyError, match="module mismatch"):
        load_tracer_state(adapters, {"wrong.attn.k": state})
    torch.testing.assert_close(model.attn.k.A, before, rtol=0, atol=0)


@pytest.mark.parametrize("bad_factor", ["A", "B"])
def test_loader_rejects_broadcastable_rank_mismatch_before_mutating_any_layer(bad_factor):
    first, _ = correction_layer()
    second, valid_state = correction_layer()
    adapters = {"attn.k": first, "attn.v": second}
    before = {name: (layer.A.detach().clone(), layer.B.detach().clone()) for name, layer in adapters.items()}
    replacement = {key: torch.ones_like(value) for key, value in valid_state.items()}
    invalid = {key: value.clone() for key, value in replacement.items()}
    invalid[bad_factor] = invalid[bad_factor][:1] if bad_factor == "A" else invalid[bad_factor][:, :1]
    with pytest.raises(ValueError, match="shape mismatch.*attn.v"):
        load_tracer_state(adapters, {"attn.k": replacement, "attn.v": invalid})
    for name, layer in adapters.items():
        torch.testing.assert_close(layer.A, before[name][0], rtol=0, atol=0)
        torch.testing.assert_close(layer.B, before[name][1], rtol=0, atol=0)


@pytest.mark.parametrize("invalid_value", [float("nan"), float("inf"), -float("inf")])
def test_loader_rejects_nonfinite_factors_before_writing_valid_factor(invalid_value):
    layer, state = correction_layer()
    before = layer.A.detach().clone()
    state["A"].fill_(3)
    state["B"][0, 0] = invalid_value
    with pytest.raises(ValueError, match="non-finite"):
        load_tracer_state({"attn.k": layer}, {"attn.k": state})
    torch.testing.assert_close(layer.A, before, rtol=0, atol=0)


def test_loader_rejects_dtype_conversion_overflow():
    layer, state = correction_layer()
    before = layer.A.detach().clone()
    state["A"] = torch.full(state["A"].shape, 1e100, dtype=torch.float64)
    with pytest.raises(ValueError, match="non-finite"):
        load_tracer_state({"attn.k": layer}, {"attn.k": state})
    torch.testing.assert_close(layer.A, before, rtol=0, atol=0)


@pytest.mark.parametrize("invalid_state,exception", [
    ({"A": torch.zeros(2, 4)}, KeyError),
    ({"A": torch.zeros(2, 4), "B": torch.zeros(3, 2), "extra": 1}, KeyError),
    ({"A": [[0] * 4] * 2, "B": torch.zeros(3, 2)}, TypeError),
    ({"A": torch.zeros(2, 4, dtype=torch.int64), "B": torch.zeros(3, 2)}, TypeError),
    (None, TypeError),
])
def test_loader_requires_named_floating_factors(invalid_state, exception):
    layer, _ = correction_layer()
    with pytest.raises(exception):
        load_tracer_state({"attn.k": layer}, {"attn.k": invalid_state})


def test_loader_diagnostics_distinguish_missing_and_unexpected_modules():
    layer, state = correction_layer()
    with pytest.raises(KeyError) as error:
        load_tracer_state({"expected.k": layer}, {"unexpected.k": state})
    assert "missing=['expected.k']" in str(error.value)
    assert "extra=['unexpected.k']" in str(error.value)


@pytest.mark.parametrize("state", [None, []])
def test_loader_requires_module_state_mapping(state):
    layer, _ = correction_layer()
    with pytest.raises(TypeError, match="state must be a mapping"):
        load_tracer_state({"attn.k": layer}, state)


def test_inference_validation_needs_no_calibration_or_holdout_settings():
    validate_tracer_args(SimpleNamespace(command="infer_tracer"))
    for command in ("calibrate_tracer", "calibrate", "infer", "bf16"):
        with pytest.raises(ValueError, match="inference release"):
            validate_tracer_args(SimpleNamespace(command=command))


def checkpoint_pair(family="hyworld"):
    source = {"weight_bits": 3, "activation_bits": 8, "activation_granularity": "token"}
    payload = {**source, "format": TRACER_CHECKPOINT_FORMAT, "model_family": family, "components": []}
    return payload, source


@pytest.mark.parametrize("family", ["hyworld", "lingbot", "matrixgame2"])
def test_canonical_checkpoint_format_and_model_family_contract(family):
    payload, source = checkpoint_pair(family)
    assert TRACER_CHECKPOINT_FORMAT == "tracer-correction-v1"
    assert validate_tracer_checkpoint(payload, source, family=family, required=True)
    with pytest.raises(ValueError, match="model_family"):
        validate_tracer_checkpoint(payload, source, family="different-model", required=True)


@pytest.mark.parametrize("components", [None, {}, [{"kind": "output"}]])
def test_checkpoint_rejects_output_corrections_and_missing_component_contract(components):
    payload, source = checkpoint_pair()
    if components is None:
        payload.pop("components")
    else:
        payload["components"] = components
    with pytest.raises(ValueError, match="components"):
        validate_tracer_checkpoint(payload, source, family="hyworld", required=True)


@pytest.mark.parametrize("key,value", [
    ("weight_bits", 4), ("activation_bits", 6), ("activation_granularity", "tensor"),
])
def test_checkpoint_rejects_incompatible_base_quantization(key, value):
    payload, source = checkpoint_pair()
    payload[key] = value
    with pytest.raises(ValueError, match=key):
        validate_tracer_checkpoint(payload, source, family="hyworld", required=True)


def test_checkpoint_preserves_legacy_token_default_and_requires_correct_format():
    payload, source = checkpoint_pair()
    payload.pop("activation_granularity")
    source.pop("activation_granularity")
    assert validate_tracer_checkpoint(payload, source, family="hyworld", required=True)
    payload["format"] = "unrelated-correction-format"
    assert validate_tracer_checkpoint(payload, source, family="hyworld") is False
    with pytest.raises(ValueError, match="compatible correction"):
        validate_tracer_checkpoint(payload, source, family="hyworld", required=True)


@pytest.mark.parametrize("weight_bits,activation_bits", [(3, 8), (4, 8), (4, 6)])
def test_requested_bits_must_match_source(weight_bits, activation_bits):
    source = {"weight_bits": weight_bits, "activation_bits": activation_bits}
    args = SimpleNamespace(weight_bit=weight_bits, act_bit=activation_bits)
    validate_source_bits(source, args)
    with pytest.raises(ValueError, match="weight_bits"):
        validate_source_bits(source, SimpleNamespace(weight_bit=2, act_bit=activation_bits))
    with pytest.raises(ValueError, match="activation_bits"):
        validate_source_bits(source, SimpleNamespace(weight_bit=weight_bits, act_bit=4))


def test_adapter_requires_activation_quantized_base():
    with pytest.raises(ValueError, match="activation-quantized"):
        validate_source_bits(
            {"weight_bits": 4, "activation_bits": 16},
            SimpleNamespace(weight_bit=4, act_bit=16),
        )
