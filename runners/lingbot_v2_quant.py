"""LingBot-v2 inference for BF16, GPTQ and TurboBoA with optional TRACER."""
from __future__ import annotations
import argparse
from runners.backends import BUNDLED_MODEL_ROOT, activate_model_backend
import contextlib
import copy
import gc
import importlib
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
import torch
import torch.distributed as dist
from PIL import Image
from data_utils.hyworld_i2v_data import load_i2v_manifest
from runners.lingbot_v2_checkpoint import add_lingbot_checkpoint_args, configure_lingbot_checkpoint, small_checkpoint_loader, lingbot_identity, validate_lingbot_identity
from runners.checkpoint_contract import add_legacy_quant_options, validate_inference_checkpoint, validate_tracer_source
from data_utils.lingbot_v2_i2v_data import materialize_wbench_action_path
from quant.activation import install_activation_quantization, load_quantized_linears, save_json
from quant.tracer import install_tracer_layers, load_tracer_state
from quant.tracer_checkpoint import validate_tracer_args, validate_tracer_checkpoint, validate_source_bits, get_tracer_factors
from quant.distributed_runtime import initialize_from_torchrun, local_rank, process_group_timeout_seconds, world_size
logger = logging.getLogger(__name__)

@contextlib.contextmanager
def independent_replica_generation():
    """Suppress implicit upstream barriers during generation.

    Upstream calls a barrier after every sample whenever a process group exists.
    Suppress it here so uneven sample shards do not introduce unmatched collectives.
    """
    if world_size() <= 1 or not dist.is_initialized():
        yield
        return
    original_barrier = dist.barrier
    dist.barrier = lambda *args, **kwargs: None
    try:
        yield
    finally:
        dist.barrier = original_barrier

@dataclass(frozen=True)
class Sample:
    sample_id: str
    prompt: str
    image_path: str
    action_path: str

def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tracer-only', action='store_true', help='Load fitted TRACER K/V corrections only')
    add_lingbot_checkpoint_args(parser)
    parser.add_argument('command', choices=['bf16', 'infer', 'infer_tracer'])
    parser.add_argument('--model-variant', choices=('lingbot_v2',), required=True)
    parser.add_argument('--method', choices=('naive', 'gptq', 'boa', 'turboboa'), default='gptq')
    parser.add_argument('--quant-videogen-root', default=str(BUNDLED_MODEL_ROOT), help='Model source directory (defaults to bundled backends)')
    parser.add_argument('--checkpoint-dir', required=True)
    parser.set_defaults(fast_checkpoint_dir=None)
    parser.add_argument('--quant-checkpoint')
    parser.add_argument('--quant-backend', choices=('reference', 'integer', 'nunchaku-cuda', 'humming-cuda'), default='reference', help='Integer inference requires converted W3A8, W4A8 or W4A6 (1.3B only) weights')
    parser.add_argument('--tracer-checkpoint')
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--save-file')
    parser.add_argument('--example-dir', required=True)
    parser.add_argument('--image-path')
    parser.add_argument('--action-path')
    parser.add_argument('--prompt')
    parser.add_argument('--prompts-file')
    parser.add_argument('--manifest', help='Ordered I2V JSONL/JSON/CSV rows. Rows may provide action_path or WBench pose_actions/pose metadata.')
    parser.add_argument('--action-cache-dir')
    parser.add_argument('--intrinsics-path')
    parser.add_argument('--wbench-reference-latents', type=int, default=56)
    parser.add_argument('--wbench-camera-frame-num', type=int, help='Interpolate the full camera trajectory at this length, then take frame-num frames')
    parser.add_argument('--limit', type=int, default=1)
    parser.add_argument('--sample-shard-index', type=int, default=0)
    parser.add_argument('--sample-shard-count', type=int, default=1)
    parser.add_argument('--size', default='480*832')
    parser.add_argument('--exact-size', action='store_true', help='Resize the input image so the generated HxW exactly matches --size.')
    parser.add_argument('--frame-num', type=int, default=49)
    parser.add_argument('--chunk-size', type=int, default=4)
    parser.add_argument('--seed', type=int, default=42, help='Base noise seed; each sample uses seed + global prompt index')
    parser.add_argument('--sample-shift', type=float)
    parser.add_argument('--local-attn-size', type=int, default=-1)
    parser.add_argument('--sink-size', type=int, default=0)
    from quant.kv_cache_options import add_kv_options
    add_kv_options(parser)
    parser.add_argument('--max-attention-size', type=int)
    parser.add_argument('--require-full-kv', action='store_true', help='Reject sliding/truncated/chunked KV settings.')
    parser.add_argument('--infer-mode', choices=('causal_fast', 'causal_pretrain'), default='causal_fast')
    parser.add_argument('--t5-cpu', action='store_true')
    parser.add_argument('--weight-bit', type=int, default=4)
    parser.add_argument('--act-bit', type=int, default=8)
    parser.add_argument('--activation-granularity', choices=('token', 'tensor'), default='token')
    add_legacy_quant_options(parser, family='lingbot')
    return parser.parse_args()

def _resolved(base: Path, value: str) -> str:
    path = Path(value).expanduser()
    return str((path if path.is_absolute() else base / path).resolve())

def load_samples(args) -> list[Sample]:
    example = Path(args.example_dir).expanduser().resolve()
    default_image = _resolved(example, args.image_path or 'image.jpg')
    default_action = _resolved(example, args.action_path or '.')
    if args.manifest:
        manifest = Path(args.manifest).expanduser().resolve()
        rows = load_i2v_manifest(manifest, args.limit)
        cache_root = Path(args.action_cache_dir or Path(args.output_dir).expanduser().resolve() / 'wbench_action_cache')
        intrinsics_path = Path(args.intrinsics_path or example / 'intrinsics.npy').expanduser().resolve()
        samples = []
        for (index, row) in enumerate(rows):
            action_value = row.metadata.get('action_path')
            if action_value:
                action_path = _resolved(manifest.parent, str(action_value))
            elif 'pose_actions' in row.metadata or 'pose' in row.metadata:
                action_path = str(materialize_wbench_action_path(sample_id=row.sample_id, metadata=row.metadata, frame_num=args.frame_num, cache_root=cache_root, intrinsics_path=intrinsics_path, reference_latents=args.wbench_reference_latents, camera_frame_num=getattr(args, 'wbench_camera_frame_num', None)))
            else:
                action_path = default_action
            samples.append(Sample(sample_id=row.sample_id or f'sample-{index:04d}', prompt=row.prompt, image_path=row.image_path, action_path=action_path))
        return samples
    if args.prompts_file:
        with Path(args.prompts_file).expanduser().open('r', encoding='utf-8') as handle:
            prompts = [line.strip() for line in handle if line.strip()]
    elif args.prompt:
        prompts = [args.prompt]
    else:
        prompts = [(example / 'prompt.txt').read_text(encoding='utf-8').strip()]
    return [Sample(f'prompt-{index:04d}', prompt, default_image, default_action) for (index, prompt) in enumerate(prompts[:args.limit])]

def import_qvg(args):
    if args.model_variant != 'lingbot_v2':
        raise ValueError('Only LingBot-v2 is supported')
    activate_model_backend(args.quant_videogen_root, 'LingBot-v2')
    wan = importlib.import_module('wan')
    configs = importlib.import_module('wan.configs')
    utils = importlib.import_module('wan.utils.utils')
    return (wan, configs, utils)

def build_pipeline(args):
    if not torch.cuda.is_available():
        raise RuntimeError('LingBot inference requires CUDA')
    (wan, configs, utils) = import_qvg(args)
    cfg = copy.deepcopy(configs.WAN_CONFIGS['i2v-A14B'])
    small_layout = configure_lingbot_checkpoint(args, cfg)
    checkpoint_dir = Path(args.checkpoint_dir).expanduser().resolve()
    if not checkpoint_dir.is_dir():
        raise FileNotFoundError(f'LingBot shared checkpoint does not exist: {checkpoint_dir}')
    from quant.kv_cache_options import make_kv_config
    (use_chunked_kv, quant_config) = make_kv_config(args)
    common = dict(config=cfg, checkpoint_dir=str(checkpoint_dir), device_id=local_rank(), rank=0, t5_fsdp=False, dit_fsdp=False, use_sp=False, t5_cpu=args.t5_cpu, convert_model_dtype=False, local_attn_size=args.local_attn_size, sink_size=args.sink_size, use_chunked_kv=use_chunked_kv, quant_config=quant_config, defer_dit_to_gpu=getattr(args, 'quant_backend', 'reference') in ('integer', 'nunchaku-cuda', 'humming-cuda') and getattr(args, 'lingbot_model_size', '14b') == '14b', ptq_config='bf16', ptq_scope='all', ptq_activation_granularity=args.activation_granularity)
    with small_checkpoint_loader(wan, small_layout):
        pipeline = wan.WanI2VCausal(infer_mode=args.infer_mode, **common)
    if args.size not in configs.MAX_AREA_CONFIGS:
        raise ValueError(f'Unsupported LingBot size {args.size}')
    if args.require_full_kv:
        if pipeline.local_attn_size != -1:
            raise ValueError('Full KV requires --local-attn-size=-1')
        if pipeline.use_chunked_kv:
            raise ValueError('Full raw KV requires QVG chunked KV to be disabled')
        if args.max_attention_size is not None:
            raise ValueError('Full KV requires --max-attention-size to be unset')
    return (pipeline, cfg, configs.MAX_AREA_CONFIGS[args.size], utils)

def exact_size_max_area(size: str, configured_max_area: int) -> tuple[int, int, int]:
    """Return H/W and a numerically safe area for QVG's exact-grid sizing."""
    try:
        (target_h, target_w) = (int(value) for value in size.split('*', 1))
    except (AttributeError, TypeError, ValueError) as error:
        raise ValueError('--size must use H*W format, for example 480*832') from error
    if target_h <= 0 or target_w <= 0:
        raise ValueError('--size dimensions must be positive')
    exact_area = target_h * target_w
    if int(configured_max_area) != exact_area:
        raise ValueError(f'Configured max area {configured_max_area} does not match --size {target_h}*{target_w} ({exact_area})')
    return (target_h, target_w, exact_area + 1)

def run_pipeline(pipeline, sample: Sample, args, max_area, *, prompt_index):
    """Use deterministic per-prompt noise across inference variants."""
    image = Image.open(sample.image_path).convert('RGB')
    if args.exact_size:
        (target_h, target_w, max_area) = exact_size_max_area(args.size, max_area)
        if image.size != (target_w, target_h):
            image = image.resize((target_w, target_h), Image.Resampling.LANCZOS)
    shift = args.sample_shift
    if shift is None:
        shift = float(getattr(pipeline.config, 'sample_shift', 5.0))
    try:
        with independent_replica_generation():
            video = pipeline.generate(sample.prompt, image, action_path=sample.action_path, chunk_size=args.chunk_size, max_area=max_area, frame_num=args.frame_num, shift=shift, seed=args.seed + prompt_index, offload_model=False, max_attention_size=args.max_attention_size)
    finally:
        for cache_name in ('self_kv_cache', 'self_kv_cache_cond', 'self_kv_cache_uncond'):
            if hasattr(pipeline, cache_name):
                setattr(pipeline, cache_name, [])
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    if args.exact_size:
        (actual_h, actual_w) = (int(value) for value in video.shape[-2:])
        if (actual_h, actual_w) != (target_h, target_w):
            raise RuntimeError(f'LingBot output resolution differs from requested exact size: {actual_h}x{actual_w} != {target_h}x{target_w}')
    return video

def save_video(video, path: Path, fps: int, utils):
    import av

    path.parent.mkdir(parents=True, exist_ok=True)
    # Some upstream writers log encoder errors and return normally.
    # Validate a fresh file before replacing any previous output.
    with TemporaryDirectory(dir=path.parent) as staging:
        candidate = Path(staging) / path.name
        utils.save_video(tensor=video[None], save_file=str(candidate), fps=fps,
                         nrow=1, normalize=True, value_range=(-1, 1))
        if not candidate.is_file() or not candidate.stat().st_size:
            raise RuntimeError(f'LingBot encoder produced no video for {path}')
        expected, height, width = video.shape[1:]
        count = 0
        try:
            with av.open(str(candidate)) as container:
                if not container.streams.video:
                    raise RuntimeError(f'No video stream in LingBot output for {path}')
                for frame in container.decode(video=0):
                    if (frame.height, frame.width) != (height, width):
                        raise RuntimeError(f'Unexpected encoded resolution for {path}: '
                                           f'{frame.width}x{frame.height}, expected {width}x{height}')
                    count += 1
        except av.error.FFmpegError as error:
            raise RuntimeError(f'Cannot decode LingBot video for {path}: {error}') from error
        if not count or count != expected:
            raise RuntimeError(f'Encoded {count} frames for {path}, expected {expected}')
        candidate.replace(path)

def _safe_stem(value: str) -> str:
    value = re.sub('[^A-Za-z0-9._-]+', '-', value).strip('-._')
    return value or 'sample'

def main():
    args = parse_args()
    if args.quant_backend != 'reference' and args.act_bit == 6 and args.lingbot_model_size != '1.3b':
        raise ValueError('LingBot W4A6 checkpoints are available for 1.3B only')
    from quant.kv_cache_options import validate_kv_options
    validate_kv_options(args)
    if args.quant_backend in ('integer', 'nunchaku-cuda', 'humming-cuda') and args.command not in {'infer', 'infer_tracer'}:
        raise ValueError('Integer backend is inference-only')
    if args.command == 'infer_tracer' and not args.tracer_only:
        raise ValueError('TRACER inference requires --tracer-only')
    if args.tracer_only:
        validate_tracer_args(args)
    initialize_from_torchrun()
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(name)s - %(message)s')
    if world_size() > 1:
        logger.info('LingBot distributed inference: %d ranks; NCCL timeout=%ds', world_size(), process_group_timeout_seconds())
    if args.limit <= 0:
        raise ValueError('--limit must be positive')
    if args.wbench_reference_latents <= 0:
        raise ValueError('--wbench-reference-latents must be positive')
    if args.sample_shard_count <= 0:
        raise ValueError('--sample-shard-count must be positive')
    if not 0 <= args.sample_shard_index < args.sample_shard_count:
        raise ValueError('--sample-shard-index must be in [0, sample-shard-count)')
    samples = load_samples(args)
    if not samples:
        raise RuntimeError('No LingBot samples were selected')
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    indexed_samples = [(index, sample) for (index, sample) in enumerate(samples) if index % args.sample_shard_count == args.sample_shard_index]
    if not indexed_samples:
        save_json([], output_dir / f'.generation_manifest_shard_{args.sample_shard_index:04d}.json')
        logger.info('Sample shard %d/%d is empty; skipping model load', args.sample_shard_index, args.sample_shard_count)
        return
    (pipeline, cfg, max_area, utils) = build_pipeline(args)
    tracer_metadata = None
    if args.command in {'infer', 'infer_tracer'}:
        if not args.quant_checkpoint:
            raise ValueError('--quant-checkpoint is required for infer')
        checkpoint = torch.load(Path(args.quant_checkpoint).expanduser().resolve(), map_location='cpu', weights_only=True)
        validate_inference_checkpoint(checkpoint, args)
        validate_lingbot_identity(checkpoint, args)
        if checkpoint.get('model_variant') != args.model_variant:
            raise ValueError('Quant checkpoint model_variant does not match the requested pipeline')
        if args.quant_backend == 'reference':
            load_quantized_linears(pipeline.model, checkpoint['linears'])
        else:
            from quant.integer_linear import validate_plain_checkpoint
            validate_plain_checkpoint(checkpoint)
        install_activation_quantization(pipeline.model, checkpoint.get('activation_bits'), checkpoint.get('activation_granularity', 'token'))
        if args.command == 'infer_tracer':
            if args.infer_mode != 'causal_fast':
                raise ValueError('LingBot TRACER supports causal_fast inference only')
            if not args.tracer_checkpoint:
                raise ValueError('--tracer-checkpoint is required for TRACER inference')
            tracer_path = Path(args.tracer_checkpoint).expanduser().resolve()
            tracer_checkpoint = torch.load(tracer_path, map_location='cpu', weights_only=True)
            validate_tracer_checkpoint(tracer_checkpoint, checkpoint, family='lingbot', required=True)
            validate_source_bits(checkpoint, args)
            validate_tracer_source(tracer_checkpoint, checkpoint, source_path=args.quant_checkpoint, method=args.method)
            logger.info('[TRACER] Loading K/V corrections')
            validate_lingbot_identity(tracer_checkpoint, args)
            if tracer_checkpoint.get('model_variant') != args.model_variant:
                raise ValueError('TRACER model_variant does not match requested model')
            if tracer_checkpoint.get('activation_bits') != checkpoint.get('activation_bits'):
                raise ValueError('LingBot TRACER and quant checkpoint activation bits differ')
            factors = get_tracer_factors(tracer_checkpoint)
            tracer_layers = install_tracer_layers(pipeline.model, target_patterns=factors['targets'], rank=int(factors['rank']), alpha=float(factors['alpha']))
            load_tracer_state(tracer_layers, factors['state'])
            setattr(pipeline.model, '_temporal_chunk_size', args.chunk_size)
            tracer_metadata = {'checkpoint': str(tracer_path), 'components': len(tracer_checkpoint.get('components', [])), 'tracer_layers': len(tracer_layers), 'mode': 'tracer-only', 'calibration_num_chunks': tracer_checkpoint.get('report', {}).get('num_chunks')}
            logger.info('Loaded LingBot TRACER correction: %s (%d correction layers)', tracer_path, tracer_metadata['tracer_layers'])
        if args.quant_backend in ('integer', 'nunchaku-cuda', 'humming-cuda'):
            from quant.integer_linear import install_integer_linears
            install_integer_linears(pipeline.model, checkpoint['linears'], activation_bits=checkpoint['activation_bits'],
                                    backend='triton' if args.quant_backend == 'integer' else args.quant_backend)
            pipeline.model.to(pipeline.device)
    if args.save_file and len(samples) != 1:
        raise ValueError('--save-file can only be used when --limit selects one sample')
    manifest = []
    used_stems = set()
    for (index, sample) in indexed_samples:
        logger.info('Generating LingBot sample %d/%d', index + 1, len(samples))
        video = run_pipeline(pipeline, sample, args, max_area, prompt_index=index)
        if args.save_file:
            save_path = Path(args.save_file).expanduser().resolve()
        elif len(samples) == 1:
            save_path = output_dir / 'video.mp4'
        else:
            stem = _safe_stem(sample.sample_id)
            if args.sample_shard_count > 1:
                stem = f'{stem}-{index:04d}'
            elif stem in used_stems:
                stem = f'{stem}-{index:04d}'
            used_stems.add(stem)
            save_path = output_dir / f'{stem}.mp4'
        save_video(video, save_path, int(cfg.sample_fps), utils)
        try:
            manifest_file = str(save_path.relative_to(output_dir))
        except ValueError:
            manifest_file = str(save_path)
        manifest.append({'sample_id': sample.sample_id, 'prompt_index': index, 'source_manifest_index': index if args.manifest else None, 'prompt': sample.prompt, 'image_path': sample.image_path, 'action_path': sample.action_path, 'frame_num': args.frame_num, 'chunk_size': args.chunk_size, 'size': args.size, 'exact_size': args.exact_size, 'kv_cache_mode': args.kv_cache if args.kv_cache != 'off' else 'full_raw_bf16' if args.local_attn_size == -1 and args.max_attention_size is None else 'bounded', 'seed': args.seed + index, 'tracer': tracer_metadata, 'file': manifest_file})
        print(f'LingBot video: {save_path}')
    manifest_path = output_dir / 'generation_manifest.json' if args.sample_shard_count == 1 else output_dir / f'.generation_manifest_shard_{args.sample_shard_index:04d}.json'
    save_json(manifest, manifest_path)
    run_path = output_dir / 'run.json' if args.sample_shard_count == 1 else output_dir / f'.run_shard_{args.sample_shard_index:04d}.json'
    save_json({'command': args.command, 'model_variant': args.model_variant, **lingbot_identity(args), 'base_checkpoint_dir': str(Path(args.checkpoint_dir).expanduser().resolve()), 'fast_checkpoint_dir': None if not args.fast_checkpoint_dir else str(Path(args.fast_checkpoint_dir).expanduser().resolve()), 'quant_checkpoint': args.quant_checkpoint, 'quant_backend': args.quant_backend, 'tracer_checkpoint': args.tracer_checkpoint, 'size': args.size, 'exact_size': args.exact_size, 'kv_cache_mode': args.kv_cache if args.kv_cache != 'off' else 'full_raw_bf16' if args.local_attn_size == -1 and args.max_attention_size is None else 'bounded', 'num_samples': len(manifest), 'sample_shard_index': args.sample_shard_index, 'sample_shard_count': args.sample_shard_count, 'source_manifest': str(Path(args.manifest).expanduser().resolve()) if args.manifest else None}, run_path)
if __name__ == '__main__':
    main()
