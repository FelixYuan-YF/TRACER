"""Matrix-Game 2 inference for BF16, GPTQ and TurboBoA with optional TRACER."""
from __future__ import annotations
import argparse
from dataclasses import asdict
import hashlib
import json
import logging
import os
from pathlib import Path
import torch
from runners.matrixgame2_runtime import DEFAULT_CHECKPOINT, backend_revision, build_pipeline, frame_plan, load_samples, run_pipeline
from quant.tracer import install_tracer_layers, load_tracer_state
from quant.activation import ActivationQuantLinear, load_quantized_linears, named_block_linears
from quant.tracer_checkpoint import validate_tracer_checkpoint, validate_source_bits, get_tracer_factors
from quant.matrixgame_activation import install_matrix_activations
from quant.checkpoint_compat import MATRIXGAME2_FORMAT as BASE_FORMAT, canonical_format

LOG = logging.getLogger(__name__)

def visual_kv_names(model):
    """Exclude keyboard/mouse action modules even if they expose a K/V pair."""
    return tuple((name for (name, module) in model.named_modules() if len(name.split('.')) == 4 and name.split('.')[0] == 'blocks' and name.split('.')[1].isdigit() and (name.split('.')[2] == 'self_attn') and (name.split('.')[3] in ('k', 'v')) and isinstance(module, (torch.nn.Linear, ActivationQuantLinear))))

def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).expanduser().open('rb') as handle:
        for chunk in iter(lambda : handle.read(4 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()

def atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
    temporary.replace(path)

def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['bf16', 'infer', 'infer_tracer'])
    parser.add_argument('--method', choices=('naive', 'boa', 'gptq', 'turboboa'), default='gptq')
    parser.add_argument('--checkpoint-dir', default=DEFAULT_CHECKPOINT)
    parser.add_argument('--checkpoint-path')
    parser.add_argument('--base-checkpoint-alias', help='Original base directory recorded before relocating the same model; adapter source SHA remains mandatory')
    parser.add_argument('--manifest')
    parser.add_argument('--image-path')
    parser.add_argument('--action-path')
    parser.add_argument('--actions', default='w,a,s,d')
    parser.add_argument('--prompt', default='')
    parser.add_argument('--limit', type=int)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--quant-checkpoint')
    parser.add_argument('--quant-backend', choices=['reference', 'integer', 'nunchaku-cuda', 'humming-cuda'], default='reference')
    parser.add_argument('--tracer-checkpoint')
    parser.add_argument('--fps', type=int, default=16)
    parser.add_argument('--duration', type=float, default=10)
    parser.add_argument('--output-frames', type=int, default=0)
    parser.add_argument('--sample-shift', type=float, default=5)
    parser.add_argument('--compile-vae', action='store_true')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--sample-shard-index', type=int, default=0)
    parser.add_argument('--sample-shard-count', type=int, default=1)
    parser.add_argument('--weight-bit', type=int, default=4)
    parser.add_argument('--act-bit', type=int, default=8)
    parser.add_argument('--activation-granularity', choices=('token', 'tensor'), default='token')
    from runners.matrixgame2_runtime import add_cache_args, add_bf16_args, add_checkpoint_plan_args
    add_cache_args(parser)
    add_bf16_args(parser)
    add_checkpoint_plan_args(parser)
    args = parser.parse_args(argv)
    args.plan = frame_plan(args.fps, args.duration, args.output_frames)
    return args

def validate_args(args):
    if getattr(args, 'quant_backend', 'reference') != 'reference' and args.act_bit == 6:
        raise ValueError('Matrix-Game 2 integer inference requires W3A8 or W4A8')
    if getattr(args, 'quant_backend', 'reference') != 'reference' and args.command not in ('infer', 'infer_tracer'):
        raise ValueError('Integer backends are inference-only')
    if int(os.environ.get('WORLD_SIZE', '1')) != 1:
        raise ValueError('Use independent one-GPU workers, not torchrun')
    if not 0 <= args.sample_shard_index < args.sample_shard_count:
        raise ValueError('Invalid sample shard')
    if args.command != 'bf16' and (not args.quant_checkpoint):
        raise ValueError('--quant-checkpoint is required')
    if args.command == 'infer_tracer' and (not args.tracer_checkpoint):
        raise ValueError('--tracer-checkpoint is required')
    if not 2 <= args.weight_bit <= 16 or not 2 <= args.act_bit <= 16:
        raise ValueError('Bits must be in [2,16]')
    if args.seed < 0:
        raise ValueError('Seed must be nonnegative')

def load_base(model, args, *, preserve_fp_kv=False):
    path = Path(args.quant_checkpoint).expanduser().resolve()
    payload = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
    if not isinstance(payload, dict) or canonical_format(payload.get('format')) != BASE_FORMAT:
        raise ValueError('Not a Matrix-Game-2 quant checkpoint; Matrix-Game-3 is incompatible')
    validate_source_bits(payload, args)
    if payload.get('method') != args.method:
        raise ValueError('Quant checkpoint method does not match --method')
    if payload.get('activation_granularity') != args.activation_granularity:
        raise ValueError('Quant checkpoint activation granularity does not match')
    if payload.get('cache_mode') != 'full' or payload.get('sample_shift') != args.sample_shift:
        raise ValueError('Quant checkpoint is not calibrated for this full-KV/sample-shift configuration')
    recorded_base = Path(payload.get('base_checkpoint_dir', args.checkpoint_dir)).expanduser().resolve()
    accepted_bases = {Path(args.checkpoint_dir).expanduser().resolve()}
    if getattr(args, 'base_checkpoint_alias', None):
        accepted_bases.add(Path(args.base_checkpoint_alias).expanduser().resolve())
    if recorded_base not in accepted_bases:
        raise ValueError('Quant checkpoint uses a different Matrix-Game-2 base checkpoint directory; for relocated assets, explicitly pass --base-checkpoint-alias with the original directory')
    if payload.get('checkpoint_path') or args.checkpoint_path:
        if not payload.get('checkpoint_path') or not args.checkpoint_path or Path(payload['checkpoint_path']).expanduser().resolve() != Path(args.checkpoint_path).expanduser().resolve():
            raise ValueError('Quant checkpoint uses a different official distilled-model weight file')
    source_revision = payload.get('report', {}).get('backend_revision')
    if source_revision is not None and source_revision != backend_revision():
        raise ValueError('Quant checkpoint backend revision differs from pinned Matrix-Game-2 source')
    report = payload.get('report', {})
    if report.get('plan') is not None:
        from runners.matrixgame2_runtime import validate_checkpoint_plan
        validate_checkpoint_plan(report['plan'], args)
    if report.get('backend_revision') is not None and report['backend_revision'] != backend_revision():
        raise ValueError('Matrix-Game-2 backend revision does not match calibration')
    integer = getattr(args, 'quant_backend', 'reference') != 'reference'
    if integer:
        from quant.integer_linear import validate_plain_checkpoint
        validate_plain_checkpoint(dict(payload, linears=payload['weights']))
    names = payload['weights']['layers'] if integer else payload['weights']
    if set(names) != set(named_block_linears(model)):
        raise ValueError('Quant checkpoint does not exactly cover Matrix-Game-2 block linears')
    fp_kv = {}
    if preserve_fp_kv:
        fp_kv = {name: model.get_submodule(name).weight.detach().cpu().clone() for name in visual_kv_names(model)}
    if integer and preserve_fp_kv:
        raise ValueError('Preserving full-precision K/V projections requires the reference backend')
    if not integer:
        load_quantized_linears(model, payload['weights'])
    install_matrix_activations(model, payload['activation_bits'], payload['activation_granularity'])
    if not integer:
        del payload['weights']
    LOG.info('Loaded Matrix-Game-2 %s W%dA%d quant base: %s', args.method, args.weight_bit, args.act_bit, path)
    return (payload, fp_kv)

def tracer_identity(args, source_sha256):
    return dict(backend_revision=backend_revision(), source_quant_sha256=source_sha256, cache_mode='full', frame_plan=args.plan, sample_shift=args.sample_shift, seed_policy='base-plus-global-prompt-index', target_scope='visual-self-attention-kv', method=args.method)

def load_tracer(model, args, source):
    payload = torch.load(Path(args.tracer_checkpoint).expanduser(), map_location='cpu', weights_only=True)
    validate_tracer_checkpoint(payload, source, family='matrixgame2', required=True)
    conversion = source.get('integer_conversion', {})
    source_digest = conversion.get('source_sha256') if getattr(args, 'quant_backend', 'reference') != 'reference' else file_sha256(args.quant_checkpoint)
    if not source_digest:
        raise ValueError('Converted adapter inference requires original checkpoint provenance')
    expected = tracer_identity(args, source_digest)
    for (key, value) in expected.items():
        if key == 'frame_plan':
            from runners.matrixgame2_runtime import validate_checkpoint_plan
            validate_checkpoint_plan(payload.get(key), args)
            continue
        if payload.get(key) != value:
            raise ValueError(f'Matrix-Game-2 TRACER {key} differs from requested runtime/base')
    factors = get_tracer_factors(payload)
    targets = visual_kv_names(model)
    if tuple(factors.get('targets', ())) != targets:
        raise ValueError('Adapter must target Matrix-Game-2 visual self-attention K/V only')
    adapters = install_tracer_layers(model, target_patterns=targets, rank=int(factors['rank']), alpha=float(factors['alpha']))
    load_tracer_state(adapters, factors['state'])
    LOG.info('Loaded %d Matrix-Game-2 TRACER layers: %s', len(adapters), args.tracer_checkpoint)

@torch.no_grad()
def main(argv=None):
    args = parse_args(argv)
    validate_args(args)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    samples = load_samples(args)
    output = Path(args.output_dir).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    args.output_dir = str(output)
    indexed = [(i, sample) for (i, sample) in enumerate(samples) if i % args.sample_shard_count == args.sample_shard_index]
    manifest_name = 'generation_manifest.json' if args.sample_shard_count == 1 else f'.generation_manifest_shard_{args.sample_shard_index:04d}.json'
    if not indexed:
        atomic_json(output / manifest_name, [])
        return
    runtime = build_pipeline(args)
    if args.command != 'bf16':
        (source, _) = load_base(runtime.model, args)
        if args.command == 'infer_tracer':
            load_tracer(runtime.model, args, source)
        if args.quant_backend != 'reference':
            from quant.integer_linear import install_integer_linears
            install_integer_linears(runtime.model, source.pop('weights'), activation_bits=source['activation_bits'],
                                    backend='triton' if args.quant_backend == 'integer' else args.quant_backend)
    run_name = 'run.json' if args.sample_shard_count == 1 else f'.run_shard_{args.sample_shard_index:04d}.json'
    atomic_json(output / run_name, dict(vars(args), backend_revision=backend_revision()))
    rows = []
    for (index, sample) in indexed:
        path = run_pipeline(runtime, sample, args, prompt_index=index)
        rows.append(dict(file=path.name, prompt_index=index, sample_index=0, seed=args.seed + index, **asdict(sample), **args.plan))
    atomic_json(output / manifest_name, rows)
if __name__ == '__main__':
    main()
