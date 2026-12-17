"""HY-World inference for BF16, GPTQ and TurboBoA with optional TRACER."""
from __future__ import annotations
import argparse
from runners.backends import BUNDLED_MODEL_ROOT, activate_model_backend
import hashlib
import json
import logging
import os
import re
import types
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
import torch
from data_utils.hyworld_i2v_data import hyworld_pose_string_to_json, load_i2v_manifest, metadata_pose
from data_utils.hyworld_poses import load_pose_schedule
from quant.activation import install_activation_quantization, load_quantized_linears, save_json
from quant.checkpoint_compat import HYWORLD_FORMAT, canonical_format
from quant.tracer import install_tracer_layers, load_tracer_state
from quant.tracer_checkpoint import validate_tracer_args, validate_tracer_checkpoint, validate_source_bits, get_tracer_factors
from runners.common_io import destroy_process_group, load_prompts
from runners.checkpoint_contract import add_legacy_quant_options, validate_inference_checkpoint, validate_tracer_source
from quant.distributed_runtime import rank as distributed_rank
DEFAULT_PROMPT = 'A paved pathway leads towards a stone arch bridge spanning a calm body of water. Lush green trees and foliage line the path and the far bank.'
logger = logging.getLogger(__name__)

@dataclass(frozen=True)
class HYWorldRunSample:
    sample_id: str
    prompt: str
    image_path: str | None
    metadata: dict[str, Any] = field(default_factory=dict)

def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tracer-only', action='store_true', help='Load fitted TRACER K/V corrections only')
    parser.add_argument('command', choices=['bf16', 'infer', 'infer_tracer'])
    parser.add_argument('--method', choices=('naive', 'gptq', 'boa', 'turboboa'), default='gptq')
    parser.add_argument('--quant-videogen-root', default=str(BUNDLED_MODEL_ROOT), help='Model source directory (defaults to bundled backends)')
    parser.add_argument('--bf16-implementation', choices=['official', 'bundled'], default='official')
    from runners.official_hyworld import DEFAULT_ROOT
    parser.add_argument('--official-root', default=DEFAULT_ROOT)
    parser.add_argument('--official-load-device', choices=['cpu', 'cuda'], default='cpu', help='Official BF16 checkpoint staging; inference remains on CUDA. Official BF16 requires memory/temporal/pred sizes 16/12/4.')
    from runners.hyworld_offload import add_text_encoder_offload_option
    add_text_encoder_offload_option(parser)
    from quant.hyworld_attention import add_option as add_attention_option
    add_attention_option(parser)
    from runners.benchmark_resolution import add_option as add_resolution_option
    add_resolution_option(parser)
    from runners.hyworld_history import add_option as add_history_option
    add_history_option(parser)
    parser.add_argument('--model-id', required=True)
    parser.add_argument('--ar-model-path', required=True)
    parser.add_argument('--checkpoint-path', required=True)
    parser.add_argument('--quant-checkpoint')
    parser.add_argument('--quant-backend', choices=('reference', 'integer', 'nunchaku-cuda', 'humming-cuda'), default='reference', help='Integer inference requires converted W3A8, W4A8 or W4A6 weights')
    parser.add_argument('--tracer-checkpoint')
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--task-type', choices=('i2v', 't2v'), default='i2v')
    parser.add_argument('--image-path')
    parser.add_argument('--i2v-manifest', help='JSONL/JSON/CSV rows with sample_id, prompt, and per-sample image_path')
    parser.add_argument('--prompt', default=DEFAULT_PROMPT)
    parser.add_argument('--prompts-file')
    parser.add_argument('--limit', type=int, default=1)
    parser.add_argument('--sample-shard-index', type=int, default=0)
    parser.add_argument('--sample-shard-count', type=int, default=1)
    parser.add_argument('--num-chunks', type=int, default=14)
    parser.add_argument('--pose', default='w-8,s-8,a-8,d-8,up-8,down-8,left-8')
    parser.add_argument('--poses-file', help='Optional pose_id<TAB>pose schedule aligned line-by-line with prompts')
    parser.add_argument('--height', type=int, default=704)
    parser.add_argument('--width', type=int, default=1280)
    parser.add_argument('--memory-frames', type=int, default=56)
    parser.add_argument('--temporal-context-size', type=int, default=52)
    parser.add_argument('--pred-latent-size', type=int, default=4)
    parser.add_argument('--seed', type=int, default=0, help='Base noise seed; each sample uses seed + global prompt index')
    parser.add_argument('--weight-bit', type=int, default=4)
    parser.add_argument('--act-bit', type=int, default=16)
    parser.add_argument('--activation-granularity', choices=('token', 'tensor'), default='token')
    add_legacy_quant_options(parser, family='hyworld')
    return parser.parse_args()

def resolved(root: Path, value: str | None):
    if value is None:
        return None
    path = Path(value).expanduser()
    candidate = path if path.is_absolute() or path.exists() else root / path
    return str(candidate.resolve())

def resolved_model_id(root: Path, value: str):
    path = Path(value).expanduser()
    candidate = path if path.is_absolute() or path.exists() else root / path
    return str(candidate.resolve()) if candidate.exists() else value

def pose_string_to_json_compatible(pose, original_converter):
    """Load pose JSON before WAN passes the value to its action parser."""
    if isinstance(pose, dict):
        return pose
    if isinstance(pose, os.PathLike):
        pose = os.fspath(pose)
    if isinstance(pose, str) and pose.lower().endswith('.json'):
        pose_path = Path(pose).expanduser().resolve()
        if not pose_path.is_file():
            raise FileNotFoundError(f'Camera pose JSON does not exist: {pose_path}')
        with pose_path.open('r', encoding='utf-8') as handle:
            pose_json = json.load(handle)
        if not isinstance(pose_json, dict) or not pose_json:
            raise ValueError(f'Camera pose JSON must contain a non-empty object: {pose_path}')
        return pose_json
    return original_converter(pose)

def install_hyworld_pose_json_compatibility():
    """Allow JSON pose files and action strings in the same inference run."""
    from hyvideo import generate as hyvideo_generate
    current_converter = hyvideo_generate.pose_string_to_json
    if getattr(current_converter, '_tracer_json_compatible', False):
        return

    def compatible_converter(pose):
        return pose_string_to_json_compatible(pose, current_converter)
    compatible_converter._tracer_json_compatible = True
    hyvideo_generate.pose_string_to_json = compatible_converter

def build_runner(args):
    from runners.benchmark_resolution import resolution, install_hyworld
    resolution(args, 'hyworld')
    command = getattr(args, 'command', 'bf16')
    if command == 'bf16' and getattr(args, 'bf16_implementation', 'bundled') == 'official':
        from runners.official_hyworld import build_runner as official_build
        return official_build(args)
    root = Path(args.quant_videogen_root).expanduser().resolve()
    activate_model_backend(root, 'HY-WorldPlay')
    from wan import generate as hy_generate
    hy_generate.apply_fake_ptq_from_args = lambda model, _args: {'implementation': 'disabled-for-tracer-inference'}
    runner = hy_generate.WanRunner(model_id=resolved_model_id(root, args.model_id), ckpt_path=resolved(root, args.checkpoint_path), ar_model_path=resolved(root, args.ar_model_path), offload_text_encoder=getattr(args, 'offload_text_encoder', True), wa_quant_args=types.SimpleNamespace())
    if getattr(args, 'offload_text_encoder', True):
        from runners.hyworld_offload import install_text_encoder_offload
        install_text_encoder_offload(runner.pipe, runner.device)
    if command in {'infer', 'infer_tracer'} and getattr(args, 'quant_backend', 'reference') != 'reference':
        from quant.hyworld_attention import configure
        backend = getattr(args, 'hyworld_attention_backend', 'sageattn')
        count = configure(runner.pipe.transformer, backend)
        logger.info('HYWorld self-attention: %s on %d blocks', backend, count)
    install_hyworld(runner.pipe, args)
    from runners.hyworld_history import install as install_history
    install_history(runner, args)
    install_hyworld_pose_json_compatibility()
    from runners.vae_runtime import configure_hyworld_vae
    configure_hyworld_vae(runner, args)
    return (runner, hy_generate, root)

def predict_args(args, prompt, image_path, pose=None, *, prompt_index):
    """Use the index in the full prompt list, before any rank/shard split."""
    from wan.inference.helper import CHUNK_SIZE
    generated_latents = args.num_chunks * int(CHUNK_SIZE)
    return {'prompt': prompt, 'negative_prompt': '', 'num_frames': (generated_latents - 1) * 4 + 1, 'num_inference_steps': 4, 'height': args.height, 'width': args.width, 'image_path': image_path, 'use_memory': True, 'context_window_length': args.memory_frames, 'memory_frames': args.memory_frames, 'temporal_context_size': args.temporal_context_size, 'pred_latent_size': args.pred_latent_size, 'offload_text_encoder': getattr(args, 'offload_text_encoder', True), 'quant_config': None, 'seed': args.seed + prompt_index, 'pose': args.pose if pose is None else pose, 'num_chunk': args.num_chunks}

def pose_for_sample(args, sample: HYWorldRunSample, scheduled_pose=None):
    """Resolve pose precedence: aligned file, manifest metadata, CLI default."""
    if scheduled_pose is not None:
        (pose_id, pose_value) = (scheduled_pose.pose_id, scheduled_pose.value)
    else:
        from wan.inference.helper import CHUNK_SIZE
        embedded = metadata_pose(sample.metadata, args.num_chunks * int(CHUNK_SIZE))
        if embedded is not None:
            (pose_id, pose_value) = embedded
        else:
            (pose_id, pose_value) = ('fixed', args.pose)
    if '+' not in pose_value or pose_value.endswith('.json'):
        return (pose_id, pose_value)
    output_value = getattr(args, 'output_dir', None)
    if output_value:
        cache_root = Path(output_value).expanduser().resolve()
    else:
        cache_root = Path(args.output).expanduser().resolve().parent
    pose_dir = cache_root / 'wbench_pose_cache'
    pose_dir.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(pose_value.encode('utf-8')).hexdigest()[:16]
    pose_path = pose_dir / f'{safe_output_id(pose_id)}-{digest}.json'
    if not pose_path.is_file():
        temporary = pose_path.with_suffix(f'.json.{os.getpid()}.tmp')
        temporary.write_text(json.dumps(hyworld_pose_string_to_json(pose_value)) + '\n', encoding='utf-8')
        os.replace(temporary, pose_path)
    return (pose_id, str(pose_path))

def safe_output_id(value: str) -> str:
    return re.sub('[^A-Za-z0-9._-]+', '-', value).strip('-._') or 'pose'

def write_json_atomic(path: Path, payload) -> None:
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    os.replace(temporary, path)

def image_path_for(args, root):
    if args.task_type == 't2v':
        if args.image_path:
            raise ValueError('--image-path must be omitted for t2v')
        return None
    if not args.image_path:
        raise ValueError('--image-path is required for i2v')
    return resolved(root, args.image_path)

def load_run_samples(args, root: Path) -> list[HYWorldRunSample]:
    if args.i2v_manifest:
        if args.task_type != 'i2v':
            raise ValueError('--i2v-manifest requires --task-type i2v')
        if args.image_path:
            raise ValueError('--image-path and --i2v-manifest are mutually exclusive')
        if args.prompts_file:
            raise ValueError('--prompts-file and --i2v-manifest are mutually exclusive')
        return [HYWorldRunSample(sample_id=sample.sample_id, prompt=sample.prompt, image_path=sample.image_path, metadata=sample.metadata) for sample in load_i2v_manifest(args.i2v_manifest, args.limit)]
    prompts = load_prompts(args.prompt, args.prompts_file, args.limit)
    image_path = image_path_for(args, root)
    return [HYWorldRunSample(sample_id=f'prompt-{index:04d}', prompt=prompt, image_path=image_path) for (index, prompt) in enumerate(prompts)]

def load_hy_quant_checkpoint(path: str) -> tuple[Path, dict[str, Any]]:
    checkpoint_path = Path(path).expanduser().resolve()
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    if canonical_format(checkpoint.get('format')) != HYWORLD_FORMAT:
        raise ValueError('Unsupported HY quantized checkpoint format')
    return (checkpoint_path, checkpoint)

def main():
    args = parse_args()
    if args.quant_backend in ('integer', 'nunchaku-cuda', 'humming-cuda') and args.command not in {'infer', 'infer_tracer'}:
        raise ValueError('Integer backend is inference-only')
    if args.command == 'infer_tracer' and not args.tracer_only:
        raise ValueError('TRACER inference requires --tracer-only')
    if args.tracer_only:
        validate_tracer_args(args)
    logging.basicConfig(format='%(asctime)s - %(levelname)s - %(name)s - %(message)s', level=logging.INFO)
    if args.sample_shard_count <= 0 or not 0 <= args.sample_shard_index < args.sample_shard_count:
        raise ValueError('sample shard index/count are invalid')
    from runners.hyworld_history import validate_args as validate_history_args
    validate_history_args(args)
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    root = Path(args.quant_videogen_root).expanduser().resolve()
    samples = load_run_samples(args, root)
    pose_schedule = load_pose_schedule(args.poses_file, len(samples)) if args.poses_file else None
    indexed_samples = [(index, sample) for (index, sample) in enumerate(samples) if index % args.sample_shard_count == args.sample_shard_index]
    if not indexed_samples:
        save_json([], output_dir / f'.generation_manifest_shard_{args.sample_shard_index:04d}.json')
        logger.info('Sample shard %d/%d is empty', args.sample_shard_index, args.sample_shard_count)
        return
    (runner, hy_generate, _root) = build_runner(args)
    rank = distributed_rank()
    tracer_metadata = None
    try:
        if args.command in {'infer', 'infer_tracer'}:
            if not args.quant_checkpoint:
                raise ValueError(f'--quant-checkpoint is required for {args.command}')
            logger.info('Inference setup: command=%s, quant_checkpoint=%s', args.command, args.quant_checkpoint)
            (_quant_path, checkpoint) = load_hy_quant_checkpoint(args.quant_checkpoint)
            validate_inference_checkpoint(checkpoint, args)
            if args.quant_backend == 'reference':
                load_quantized_linears(runner.pipe.transformer, checkpoint['linears'])
            else:
                from quant.integer_linear import validate_plain_checkpoint
                validate_plain_checkpoint(checkpoint)
            install_activation_quantization(runner.pipe.transformer, checkpoint.get('activation_bits'), checkpoint.get('activation_granularity', 'token'))
            if args.command == 'infer_tracer':
                if not args.tracer_checkpoint:
                    raise ValueError('--tracer-checkpoint is required for TRACER inference')
                tracer_path = Path(args.tracer_checkpoint).expanduser().resolve()
                tracer_checkpoint = torch.load(tracer_path, map_location='cpu', weights_only=True)
                validate_tracer_checkpoint(tracer_checkpoint, checkpoint, family='hyworld', required=True)
                validate_source_bits(checkpoint, args)
                validate_tracer_source(tracer_checkpoint, checkpoint, source_path=_quant_path, method=args.method)
                logger.info('[TRACER] Loading only K/V projections; output correction and phase hooks disabled')
                if tracer_checkpoint.get('activation_bits') != checkpoint.get('activation_bits'):
                    raise ValueError('TRACER and quant checkpoint activation bits differ')
                factors = get_tracer_factors(tracer_checkpoint)
                tracer_layers = install_tracer_layers(runner.pipe.transformer, target_patterns=factors['targets'], rank=int(factors['rank']), alpha=float(factors['alpha']))
                load_tracer_state(tracer_layers, factors['state'])
                components = tracer_checkpoint.get('components', [])
                tracer_metadata = {'checkpoint': str(tracer_path), 'mode': 'tracer-only', 'components': len(components), 'tracer_layers': len(tracer_layers)}
                logger.info('Loaded TRACER correction: %s (%d correction layers)', tracer_path, len(tracer_layers))
                del tracer_checkpoint
            if args.quant_backend in ('integer', 'nunchaku-cuda', 'humming-cuda'):
                from quant.integer_linear import install_integer_linears
                install_integer_linears(runner.pipe.transformer, checkpoint['linears'], activation_bits=checkpoint['activation_bits'],
                                        backend='triton' if args.quant_backend == 'integer' else args.quant_backend)
            del checkpoint
        generation_manifest = []
        manifest_path = output_dir / 'generation_manifest.json' if args.sample_shard_count == 1 else output_dir / f'.generation_manifest_shard_{args.sample_shard_index:04d}.json'
        for (index, sample) in indexed_samples:
            logger.info('Generation %d/%d: sample_id=%s, command=%s', index + 1, len(samples), sample.sample_id, args.command)
            selected_pose = pose_schedule[index] if pose_schedule else None
            (pose_id, pose_value) = pose_for_sample(args, sample, selected_pose)
            current_predict_args = predict_args(args, sample.prompt, sample.image_path, pose_value, prompt_index=index)
            result = runner.predict(current_predict_args)
            official_source = getattr(runner, '_tracer_official_source', None)
            if official_source:
                from runners.official_hyworld import provenance
                if provenance(official_source['root']) != official_source:
                    raise RuntimeError('Official HY-WorldPlay source changed during inference')
                if rank == 0:
                    write_json_atomic(output_dir / 'official-source.json', official_source)
                    write_json_atomic(output_dir / 'official-compatibility.json', runner._tracer_official_compatibility)
            if rank == 0:
                filename = f'pose-{safe_output_id(pose_id)}_prompt-{index:04d}.mp4'
                hy_generate.export_to_video(result['video'][0], str(output_dir / filename), fps=16)
                generation_manifest.append({'prompt_index': index, 'sample_id': sample.sample_id, 'prompt': sample.prompt, 'image_path': sample.image_path, 'sample_metadata': sample.metadata, 'pose_id': pose_id, 'pose': pose_value, 'seed': args.seed + index, 'tracer': tracer_metadata, 'quant_backend': args.quant_backend, 'official_compatibility': getattr(runner, '_tracer_official_compatibility', None), 'file': filename})
                write_json_atomic(manifest_path, generation_manifest)
    finally:
        destroy_process_group()
if __name__ == '__main__':
    main()
