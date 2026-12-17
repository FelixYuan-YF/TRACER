"""Old tensor checkpoints load through the public TRACER naming contract."""

from types import SimpleNamespace

import pytest
import torch

from quant.checkpoint_compat import (
    canonical_format,
    LEGACY_FACTORS_KEY,
)
from quant.tracer_checkpoint import (
    TRACER_CHECKPOINT_FORMAT,
    TRACER_FACTORS_FORMAT,
    get_tracer_factors,
    validate_source_bits,
    validate_tracer_args,
    validate_tracer_checkpoint,
)


LEGACY_CHECKPOINT_FORMAT = "x-test-cachepercept-kv-only-v1"
LEGACY_FACTORS_FORMAT = "x-test-exact-future-attention-kv-adapter-v1"


def checkpoint(outer=TRACER_CHECKPOINT_FORMAT, inner=TRACER_FACTORS_FORMAT, key="tracer", rank=8):
    source = dict(weight_bits=4, activation_bits=8, activation_granularity="token")
    factors = dict(
        format=inner, targets=["blocks.0.attn.k"], rank=rank, alpha=32,
        state={"blocks.0.attn.k": {"A": torch.arange(rank * 4).reshape(rank, 4).float(),
                                  "B": torch.ones(3, rank)}},
    )
    return dict(source, format=outer, model_family="hyworld", components=[], **{key: factors}), source


@pytest.mark.parametrize("outer", [TRACER_CHECKPOINT_FORMAT, LEGACY_CHECKPOINT_FORMAT])
@pytest.mark.parametrize("inner", [TRACER_FACTORS_FORMAT, LEGACY_FACTORS_FORMAT])
@pytest.mark.parametrize("key", ["tracer", LEGACY_FACTORS_KEY])
def test_supported_metadata_layouts_preserve_factor_tensors(outer, inner, key):
    payload, source = checkpoint(outer, inner, key)
    original = payload[key]
    assert validate_tracer_checkpoint(payload, source, family="hyworld", required=True)
    resolved = get_tracer_factors(payload)
    assert resolved["format"] == TRACER_FACTORS_FORMAT
    assert resolved["rank"] == 8 and resolved["alpha"] == 32
    assert resolved["targets"] == original["targets"]
    assert resolved["state"] is original["state"]
    assert resolved["state"]["blocks.0.attn.k"]["A"] is original["state"]["blocks.0.attn.k"]["A"]
    assert payload["format"] == outer and payload[key]["format"] == inner
    assert ("tracer" in payload) == (key == "tracer")
    assert (LEGACY_FACTORS_KEY in payload) == (key == LEGACY_FACTORS_KEY)


def test_legacy_tensor_artifact_loads_with_weights_only_and_is_not_rewritten(tmp_path):
    payload, source = checkpoint(LEGACY_CHECKPOINT_FORMAT, LEGACY_FACTORS_FORMAT, LEGACY_FACTORS_KEY)
    path = tmp_path / "tracer.pt"
    torch.save(payload, path)
    original_bytes = path.read_bytes()
    loaded = torch.load(path, map_location="cpu", weights_only=True)
    assert validate_tracer_checkpoint(loaded, source, family="hyworld", required=True)
    factors = get_tracer_factors(loaded)
    for key in ("A", "B"):
        torch.testing.assert_close(factors["state"]["blocks.0.attn.k"][key],
                                   payload[LEGACY_FACTORS_KEY]["state"]["blocks.0.attn.k"][key],
                                   rtol=0, atol=0)
    assert path.read_bytes() == original_bytes


@pytest.mark.parametrize("same_section", [True, False])
def test_dual_factor_sections_are_rejected_even_when_values_match(same_section):
    payload, _ = checkpoint()
    payload[LEGACY_FACTORS_KEY] = payload["tracer"] if same_section else {"format": LEGACY_FACTORS_FORMAT}
    with pytest.raises(ValueError, match="conflicting"):
        get_tracer_factors(payload)


@pytest.mark.parametrize("key", ["tracer", LEGACY_FACTORS_KEY])
@pytest.mark.parametrize("identifier", [None, "unknown-format", [], {}])
def test_unknown_or_malformed_inner_format_is_rejected(key, identifier):
    payload, _ = checkpoint(key=key)
    payload[key]["format"] = identifier
    with pytest.raises(ValueError, match="factors format"):
        get_tracer_factors(payload)


def test_missing_factor_section_and_wrong_types_are_rejected():
    with pytest.raises(ValueError, match="no correction factors"):
        get_tracer_factors({})
    with pytest.raises(TypeError, match="factors must be a mapping"):
        get_tracer_factors({"tracer": None})
    with pytest.raises(TypeError, match="checkpoint must be a mapping"):
        get_tracer_factors([])


@pytest.mark.parametrize("outer", [TRACER_CHECKPOINT_FORMAT, LEGACY_CHECKPOINT_FORMAT])
def test_outer_validation_keeps_model_quantization_and_component_guards(outer):
    payload, source = checkpoint(outer=outer)
    with pytest.raises(ValueError, match="model_family"):
        validate_tracer_checkpoint(payload, source, family="lingbot", required=True)
    for key, incompatible in (("weight_bits", 3), ("activation_bits", 6),
                              ("activation_granularity", "tensor")):
        with pytest.raises(ValueError, match=key):
            validate_tracer_checkpoint(dict(payload, **{key: incompatible}), source, family="hyworld", required=True)
    for components in (None, {}, [{"kind": "output"}]):
        with pytest.raises(ValueError, match="components"):
            validate_tracer_checkpoint(dict(payload, components=components), source, family="hyworld", required=True)


@pytest.mark.parametrize("identifier", [None, "unknown-format", [], {}])
def test_unknown_outer_format_does_not_gain_compatibility(identifier):
    payload, source = checkpoint()
    payload["format"] = identifier
    assert validate_tracer_checkpoint(payload, source, family="hyworld") is False
    with pytest.raises(ValueError, match="compatible correction checkpoint"):
        validate_tracer_checkpoint(payload, source, family="hyworld", required=True)


def test_inference_has_no_calibration_requirement_or_fixed_rank_policy():
    validate_tracer_args(SimpleNamespace(command="infer_tracer"))
    with pytest.raises(ValueError, match="--tracer-only requires infer_tracer"):
        validate_tracer_args(SimpleNamespace(command="calibrate"))
    for rank in (2, 8, 16, 32):
        payload, source = checkpoint(rank=rank)
        validate_source_bits(source, SimpleNamespace(weight_bit=4, act_bit=8))
        assert validate_tracer_checkpoint(payload, source, family="hyworld", required=True)
        assert get_tracer_factors(payload)["rank"] == rank


@pytest.mark.parametrize("tag", [
    "x-test-integer-grid-v2", "x-test-unknown-v1", "x-test-integer-grid-v1-extra",
    "integer-grid-v1", "tracer-wrong-integer-grid-v1", "x--integer-grid-v1",
])
def test_unknown_schema_or_version_is_never_remapped(tag):
    assert canonical_format(tag) == tag


@pytest.mark.parametrize("family,key", [
    ("hyworld", "linears"), ("lingbot", "linears"), ("matrixgame2", "weights"),
])
def test_conversion_writes_public_format_names_and_preserves_source(family, key):
    from quant.integer_weights import convert_checkpoint, restore_weight
    from quant.packed_weights import pack_weight, storage_metadata, unpack_weight

    weight = torch.arange(16, dtype=torch.float16).reshape(2, 8)
    packed = pack_weight(weight, 4)
    assert packed["format"] == "tracer-packed-codebook-v1"
    packed["format"] = "x-test-packed-codebook-v1"
    assert torch.equal(unpack_weight(packed), weight)
    assert storage_metadata({"k": packed})["encoding"] == "tracer-packed-codebook-v1"

    source = dict(format=f"x-test-{family}-quantized-linears-v1", weight_bits=4,
                  activation_bits=8, **{key: {"k": packed}})
    converted = convert_checkpoint(source)
    assert converted["format"] == f"tracer-{family}-quantized-linears-v1"
    assert converted["weight_storage"]["format"] == "tracer-integer-linears-v1"
    assert converted[key]["format"] == "tracer-integer-linears-v1"
    grid = converted[key]["layers"]["k"]["weight"]
    assert grid["format"] == "tracer-integer-grid-v1"
    assert torch.equal(restore_weight(dict(grid, format="x-test-integer-grid-v1")), weight)
    assert source["format"] == f"x-test-{family}-quantized-linears-v1"
    assert packed["format"] == "x-test-packed-codebook-v1"
