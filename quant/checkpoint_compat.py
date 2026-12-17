"""Checkpoint format names shared by the TRACER readers and exporters."""
from collections.abc import Mapping
import re


TRACER_CHECKPOINT_FORMAT = "tracer-correction-v1"
TRACER_FACTORS_FORMAT = "tracer-factors-v1"
PACKED_CODEBOOK_FORMAT = "tracer-packed-codebook-v1"
INTEGER_GRID_FORMAT = "tracer-integer-grid-v1"
INTEGER_LINEARS_FORMAT = "tracer-integer-linears-v1"
MATRIXGAME2_FORMAT = "tracer-matrixgame2-quantized-linears-v1"
HYWORLD_FORMAT = "tracer-hyworld-quantized-linears-v1"
LINGBOT_FORMAT = "tracer-lingbot-quantized-linears-v1"
SVDQUANT_FORMAT = "tracer-svdquant-linears-v1"
DVDQUANT_FORMAT = "tracer-dvdquant-v1"

LEGACY_FACTORS_KEY = "exact_cache_adapter"
_V1_SCHEMAS = {
    tag.removeprefix("tracer-"): tag for tag in (
        PACKED_CODEBOOK_FORMAT, INTEGER_GRID_FORMAT, INTEGER_LINEARS_FORMAT,
        MATRIXGAME2_FORMAT, HYWORLD_FORMAT, LINGBOT_FORMAT, SVDQUANT_FORMAT,
        DVDQUANT_FORMAT,
    )
}
_V1_SCHEMAS.update({
    "cachepercept-kv-only-v1": TRACER_CHECKPOINT_FORMAT,
    "exact-future-attention-kv-adapter-v1": TRACER_FACTORS_FORMAT,
})


def canonical_format(identifier):
    """Resolve versioned schemas without changing the source checkpoint.

    Earlier v1 exporters use a two-part namespace before the schema name.
    Match only complete, known schemas and leave unknown identifiers intact.
    """
    if not isinstance(identifier, str) or identifier.startswith("tracer-"):
        return identifier
    match = re.fullmatch(r"[a-z]-[a-z]+-(.+-v1)", identifier)
    return _V1_SCHEMAS.get(match[1], identifier) if match else identifier


def get_tracer_factors(payload):
    """Return canonical factor metadata while retaining the original tensors.

    Both new and existing checkpoint layouts are accepted. Two factor sections
    are ambiguous even if they appear equivalent, so neither silently wins.
    """
    if not isinstance(payload, Mapping):
        raise TypeError("TRACER checkpoint must be a mapping")
    keys = [key for key in ("tracer", LEGACY_FACTORS_KEY) if key in payload]
    if len(keys) > 1:
        raise ValueError("TRACER checkpoint contains conflicting correction factor sections")
    if not keys:
        raise ValueError("TRACER checkpoint has no correction factors")
    factors = payload[keys[0]]
    if not isinstance(factors, Mapping):
        raise TypeError("TRACER correction factors must be a mapping")
    identifier = canonical_format(factors.get("format"))
    if not isinstance(identifier, str) or identifier != TRACER_FACTORS_FORMAT:
        raise ValueError("Unsupported TRACER factors format")
    return dict(factors, format=TRACER_FACTORS_FORMAT)
