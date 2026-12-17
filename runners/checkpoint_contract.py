"""Validate requested inference settings against existing checkpoint metadata."""
import argparse
from functools import partial
import hashlib
from pathlib import Path
import warnings


def add_legacy_quant_options(parser, *, family):
    """Accept options from older launchers without adding defaults to inference reports."""
    add = partial(parser.add_argument, help=argparse.SUPPRESS, default=argparse.SUPPRESS)
    add('--weight-granularity', choices=('per_channel', 'per_group'))
    add('--weight-scheme', choices=('symmetric', 'asymmetric'))
    add('--row-dx-mode', choices=('legacy', 'fixed'))
    add('--stats-device', choices=('cuda', 'cpu'))
    add('--gptq-trajectory', choices=('propagated',))
    for flag in ('--weight-group-size', '--n-quant-rows', '--max-tokens-per-call',
                 '--grid-steps', '--grid-search-batch-size', '--refine-iterations',
                 '--weight-row-chunk-size'):
        add(flag, type=int)
    for flag in ('--damping', '--grid-min', '--residual-alpha'):
        add(flag, type=float)
    for flag in ('--layer-sequential', '--disable-dx', '--disable-adaptive-qparams', '--gptq-act-order'):
        add(flag, action='store_true')
    if family == 'hyworld':
        add('--group-size', type=int)
        add('--value-max-tokens-per-call', type=int)
        add('--weight-quantization', choices=('channel_sym', 'channel_asym', 'group_sym', 'group_asym'))
    elif family == 'lingbot':
        add('--gptq-block-size', type=int)
        add('--max-calls-per-sample', type=int)
    else:
        raise ValueError(f'Unsupported quantization options for {family}')


def _method_name(value):
    if not isinstance(value, str):
        return None
    value = value.strip().lower()
    # Legacy reports use e.g. gptq-hyworld-standard or naive-rtn-lingbot;
    # the top-level field written by the runners is the bare method name.
    for method in ('gptq', 'turboboa', 'boa', 'naive'):
        if value == method or value.startswith(method + '-'):
            return method
    return None


def validate_inference_checkpoint(checkpoint, args):
    """Check plain and adapted inference, including legacy A16 metadata."""
    for key, requested in (('weight_bits', args.weight_bit), ('activation_bits', args.act_bit)):
        actual = checkpoint.get(key)
        if key == 'activation_bits' and key in checkpoint and actual is None:
            actual = 16  # Original runners serialize unquantized activations as None.
        if actual != requested:
            raise ValueError(f'Requested {key}={requested} differs from source checkpoint {actual}')
    if args.act_bit < 16:
        actual = checkpoint.get('activation_granularity', 'token')
        if actual != args.activation_granularity:
            raise ValueError('Requested activation granularity differs from source checkpoint')
    report = checkpoint.get('report')
    recorded = checkpoint.get('method')
    if recorded is None and isinstance(report, dict):
        recorded = report.get('method')
    if recorded is None:
        warnings.warn('Legacy quant checkpoint has no method metadata; requested method cannot be verified.',
                      RuntimeWarning, stacklevel=2)
    elif _method_name(recorded) != args.method.lower():
        raise ValueError(f'Quant checkpoint method {recorded!r} does not match requested {args.method!r}')


def validate_tracer_source(payload, source, *, source_path, method):
    """Verify recorded adapter identity when present, without requiring new fields.

    HY-World and LingBot may store the pre-conversion digest in the calibration
    report. Older adapters sometimes record only a path that may have changed.
    """
    recorded_method = payload.get('method')
    if recorded_method is not None and _method_name(recorded_method) != method.lower():
        raise ValueError('TRACER adapter method differs from requested quant checkpoint method')
    expected = payload.get('source_quant_sha256')
    if expected is None and isinstance(payload.get('report'), dict):
        expected = payload['report'].get('base_checkpoint_sha256')
    if expected is None:
        warnings.warn('Legacy TRACER adapter has no source_quant_sha256; its base checkpoint identity '
                      'cannot be verified from the recorded source path.', RuntimeWarning, stacklevel=2)
        return
    if not isinstance(expected, str) or len(expected) != 64 or any(c not in '0123456789abcdefABCDEF' for c in expected):
        raise ValueError('Invalid TRACER adapter source_quant_sha256')
    conversion = source.get('integer_conversion')
    if conversion is not None:
        actual = conversion.get('source_sha256')
        if not actual:
            warnings.warn('Integer checkpoint lacks its original source_sha256; adapter base identity '
                          'cannot be verified.', RuntimeWarning, stacklevel=2)
            return
    else:
        digest = hashlib.sha256()
        with Path(source_path).expanduser().open('rb') as handle:
            for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b''):
                digest.update(chunk)
        actual = digest.hexdigest()
    if actual.lower() != expected.lower():
        raise ValueError('TRACER adapter source_quant_sha256 differs from quant checkpoint identity')
