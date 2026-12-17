"""Inference checks for TRACER corrections and their base quantized checkpoint."""

from collections.abc import Mapping

from quant.checkpoint_compat import (
    canonical_format,
    TRACER_CHECKPOINT_FORMAT,
    TRACER_FACTORS_FORMAT,
    get_tracer_factors,
)


def validate_tracer_args(args):
    """Accept only correction inference; calibration options are not needed."""
    if args.command != "infer_tracer":
        raise ValueError("--tracer-only requires infer_tracer in this inference release")


def validate_source_bits(checkpoint, args):
    for key, requested in (("weight_bits", args.weight_bit), ("activation_bits", args.act_bit)):
        if checkpoint.get(key) != requested:
            raise ValueError(f"Requested {key}={requested} differs from source checkpoint {checkpoint.get(key)}")
    if args.act_bit >= 16:
        raise ValueError("TRACER requires an activation-quantized source (A<16)")


def validate_tracer_checkpoint(payload, source, *, family, required=False):
    """Validate both supported formats without changing recorded provenance."""
    if not isinstance(payload, Mapping):
        raise TypeError("TRACER checkpoint must be a mapping")
    identifier = canonical_format(payload.get("format"))
    is_tracer = isinstance(identifier, str) and identifier == TRACER_CHECKPOINT_FORMAT
    if required and not is_tracer:
        raise ValueError("TRACER inference requires a compatible correction checkpoint")
    if not is_tracer:
        return False
    if payload.get("model_family") != family:
        raise ValueError("TRACER checkpoint model_family differs from the requested model")
    if payload.get("components") != []:
        raise ValueError("TRACER requires an empty components list (K/V correction only)")
    for key in ("weight_bits", "activation_bits", "activation_granularity"):
        default = "token" if key == "activation_granularity" else None
        if payload.get(key, default) != source.get(key, default):
            raise ValueError(f"TRACER correction and quant checkpoint {key} differ")
    return True
