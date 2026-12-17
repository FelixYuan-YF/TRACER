"""Offline official Matrix-Game-2 universal runtime; full KV for a bounded video."""
from __future__ import annotations
from quant.runtime_env import get_env
import importlib
import importlib.machinery
import json
import logging
import math
import os
from pathlib import Path
import random
import sys
import types
import numpy as np
from PIL import Image, ImageOps
import torch
from data_utils.hyworld_i2v_data import load_i2v_manifest
from runners.matrixgame_actions import navigation_controls, normalize_navigation
from runners.matrixgame_common import MatrixSample, resolve
from runners.backends import BUNDLED_MODEL_ROOT
DEFAULT_CHECKPOINT = str(Path(__file__).resolve().parents[1] / 'pretrained_models/Skywork/Matrix-Game-2.0')
BUNDLED_BACKEND_ROOT = BUNDLED_MODEL_ROOT / 'matrix_game2'
CACHE_ATTRIBUTES = ('kv_cache1', 'kv_cache_mouse', 'kv_cache_keyboard', 'crossattn_cache')

def frame_plan(fps=16, duration=10.0, output_frames=0):
    """Nearest complete chunk sequence, not a frame budget followed by cropping.

    N chunks contain 3*N latent frames and decode to 12*N-3 RGB frames.
    Ties choose the shorter sequence. Duration is a target, not a hard cap.
    """
    if fps <= 0 or not math.isfinite(duration) or (not 0 < duration <= 10) or (output_frames < 0):
        raise ValueError('FPS must be positive; target duration must be in (0,10]; output-frames >= 0')

    def nearest_chunks(target_frames):
        ideal = (target_frames + 3) / 12
        candidates = {max(1, math.floor(ideal)), max(1, math.ceil(ideal))}
        return min(candidates, key=lambda n: (abs(12 * n - 3 - target_frames), n))
    if output_frames:
        if output_frames < 9 or (output_frames + 3) % 12:
            raise ValueError('No video truncation: output-frames must equal 12*N-3 for whole chunks (e.g. 153 or 165), or 0 for automatic selection')
        chunks = (output_frames + 3) // 12
        if chunks > nearest_chunks(fps * 10):
            raise ValueError('Explicit frame count exceeds the nearest whole-chunk 10s configuration')
    else:
        chunks = nearest_chunks(fps * duration)
    (frames, latent) = (12 * chunks - 3, 3 * chunks)
    return dict(fps=fps, num_frames=frames, duration_seconds=frames / fps, requested_duration_seconds=duration, frame_policy='nearest-complete-chunks-v1', latent_frames=latent, num_chunks=chunks, native_frames=frames, cache_mode='full', cache_latent_frames=latent)

def add_checkpoint_plan_args(parser):
    parser.add_argument('--allow-shorter-inference', action='store_true', help='Explicitly reuse calibrated weights/adapters for fewer complete chunks at the same FPS; inference only')

def validate_checkpoint_plan(recorded, args):
    """Keep calibration strict; permit an explicitly requested shorter rollout.

    This transfers the same weights, not a quality guarantee for the new duration.
    Source identity and all non-duration checkpoint checks remain with the caller.
    """
    if recorded == args.plan:
        return
    message = 'Matrix-Game-2 frame plan does not match calibration'
    if not getattr(args, 'allow_shorter_inference', False) or args.command not in ('infer', 'infer_tracer'):
        raise ValueError(message)
    try:
        for plan in (recorded, args.plan):
            if plan != frame_plan(plan['fps'], plan['requested_duration_seconds'], plan['num_frames']):
                raise ValueError(message)
        if recorded['fps'] != args.plan['fps'] or args.plan['num_chunks'] >= recorded['num_chunks']:
            raise ValueError(message)
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(message + ': only a canonical, shorter plan at the same FPS is allowed') from error
    logging.info('Explicit shorter inference: calibration %d frames -> inference %d frames; weights unchanged', recorded['num_frames'], args.plan['num_frames'])

def load_samples(args):
    if args.manifest:
        manifest = Path(args.manifest).expanduser().resolve()
        rows = load_i2v_manifest(manifest)
        samples = []
        for row in rows:
            action = row.metadata.get('action_path') or args.action_path
            actions = None if action else row.metadata.get('pose_actions')
            if not action and actions is None:
                raise ValueError(f'{row.sample_id}: provide pose_actions or an explicit keyboard/mouse NPZ')
            samples.append(MatrixSample(row.sample_id, row.prompt, row.image_path, resolve(manifest.parent, action) if action else None, normalize_navigation(actions) if actions is not None else None, float(row.metadata.get('matrix_mouse_magnitude', 0.1))))
    else:
        if not args.image_path:
            raise ValueError('Provide --manifest or --image-path')
        samples = [MatrixSample('input-0000', args.prompt or '', str(Path(args.image_path).expanduser().resolve()), str(Path(args.action_path).expanduser().resolve()) if args.action_path else None, None if args.action_path else normalize_navigation(args.actions.split(',')))]
    if args.limit is not None:
        if not 0 < args.limit <= len(samples):
            raise ValueError(f'--limit must be in [1,{len(samples)}]; samples are never repeated')
        samples = samples[:args.limit]
    if not samples:
        raise ValueError('Empty Matrix-Game-2 manifest')
    for sample in samples:
        if not Path(sample.image_path).is_file():
            raise FileNotFoundError(sample.image_path)
        controls(sample, args.plan)
    return samples

def controls(sample, plan):
    (visible, native) = (plan['num_frames'], plan['native_frames'])
    if visible != native:
        raise ValueError('Matrix-Game-2 requires whole chunks without output cropping')
    if sample.action_path:
        with np.load(sample.action_path, allow_pickle=False) as trace:
            (keyboard, mouse) = (trace['keyboard'], trace['mouse'])
        if keyboard.ndim != 2 or keyboard.shape[1] not in (4, 6):
            raise ValueError('Keyboard NPZ must have 4 WASD channels (or legacy 6 with zero unused channels)')
        if keyboard.shape[1] == 6 and np.any(keyboard[:, 4:] != 0):
            raise ValueError('Matrix-Game-2 universal has no fifth/sixth keyboard control')
        keyboard = keyboard[:, :4]
        if mouse.ndim != 2 or mouse.shape[1] != 2:
            raise ValueError('Mouse NPZ must have 2 channels: pitch,yaw')
        if min(len(keyboard), len(mouse)) < visible:
            raise ValueError(f'Action trace needs at least {visible} frames')
    else:
        (keyboard, mouse) = navigation_controls(sample.navigation_actions, native, sample.mouse_magnitude)
        keyboard = keyboard[:, :4]
    if not all((np.isfinite(x).all() for x in (keyboard, mouse))):
        raise ValueError('Nonfinite controls')
    return tuple((x[:native].astype(np.float32) for x in (keyboard, mouse)))

def backend_revision():
    return json.loads((BUNDLED_BACKEND_ROOT / 'UPSTREAM.json').read_text())['revision']

def import_backend():
    root = BUNDLED_BACKEND_ROOT
    if not (root / 'pipeline/causal_inference.py').is_file():
        raise FileNotFoundError(f'Bundled Matrix-Game-2 source missing at {root}; restore the complete TRACER checkout')
    for namespace in ('wan', 'pipeline', 'utils', 'demo_utils'):
        for key in list(sys.modules):
            if key == namespace or key.startswith(namespace + '.'):
                del sys.modules[key]
        directory = root / namespace
        if not (directory / '__init__.py').exists():
            package = types.ModuleType(namespace)
            package.__path__ = [str(directory)]
            package.__package__ = namespace
            package.__spec__ = importlib.machinery.ModuleSpec(namespace, loader=None, is_package=True)
            package.__spec__.submodule_search_locations = package.__path__
            sys.modules[namespace] = package
    sys.path.insert(0, str(root))
    return types.SimpleNamespace(root=root, pipeline=importlib.import_module('pipeline.causal_inference'), wrapper=importlib.import_module('utils.wan_wrapper'), vae=importlib.import_module('wan.vae.wanx_vae'), decoder=importlib.import_module('demo_utils.vae_block3'))

def add_bf16_args(parser):
    parser.add_argument('--bf16-implementation', choices=['official', 'bundled'], default='official', help='Official calls upstream model initialization including VAE compilation')

def add_cache_args(parser):
    parser.add_argument('--local-attn-size', type=int, default=-1, help='Visual and action cache capacity in latent frames; -1 retains full history')
    parser.add_argument('--sink-size', type=int, default=0, help='Visual sink frames; official action attention uses recent-only history')

def configure_cache(pipeline, latent_frames, window=-1, sink=0):
    if window == -1:
        if sink:
            raise ValueError('Full history does not need a sink')
        configure_full_kv(pipeline, latent_frames)
        return
    if window < 3 or sink < 0 or window - sink < 3:
        raise ValueError('Window must fit the visual sink and the full three-frame current chunk')
    configure_full_kv(pipeline, window)
    for block in pipeline.generator.model.blocks:
        block.self_attn.sink_size = sink

def configure_full_kv(pipeline, latent_frames):
    """Finite run-wide capacity + run-wide attention span, NOT upstream's -1 fallback."""
    if latent_frames <= 0:
        raise ValueError('Full KV capacity must be positive')
    model = pipeline.generator.model
    pipeline.local_attn_size = model.local_attn_size = latent_frames
    for block in model.blocks:
        block.local_attn_size = latent_frames
        block.self_attn.local_attn_size = latent_frames
        block.self_attn.max_attention_size = latent_frames * pipeline.frame_seq_length
        block.self_attn.sink_size = 0
        if getattr(block, 'action_model', None) is not None:
            block.action_model.local_attn_size = latent_frames
    for name in ('block_mask', 'block_mask_mouse', 'block_mask_keyboard'):
        setattr(model, name, None)

def release_caches(pipeline):
    for key in CACHE_ATTRIBUTES:
        setattr(pipeline, key, None)

def assert_full_kv(pipeline, latent_frames):
    """Detect a hidden upstream sliding-window fallback after a complete rollout."""
    for key in ('kv_cache1', 'kv_cache_mouse', 'kv_cache_keyboard'):
        caches = getattr(pipeline, key)
        if not caches:
            raise RuntimeError(f'{key}: native runtime did not allocate a cache')
        for (index, cache) in enumerate(caches):
            end = int(cache['global_end_index'])
            local = int(cache['local_end_index'])
            active = key == 'kv_cache1' or getattr(pipeline.generator.model.blocks[index], 'action_model', None) is not None
            if active and (end != local or end != latent_frames * (pipeline.frame_seq_length if key == 'kv_cache1' else 1)):
                raise RuntimeError(f'{key}: history eviction or incomplete cache detected (end={end!r}, local={local!r})')

def checkpoint_paths(args):
    root = Path(args.checkpoint_dir).expanduser().resolve()
    weights = Path(args.checkpoint_path).expanduser().resolve() if args.checkpoint_path else root / 'base_distilled_model/base_distill.safetensors'
    for path in (weights, root / 'Wan2.1_VAE.pth', root / 'models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth', root / 'xlm-roberta-large'):
        if not path.exists():
            raise FileNotFoundError(f'Matrix-Game-2 requires this offline asset: {path}')
    return (root, weights)

def configure_vae_decoder_layout(runtime, args):
    compiled = bool(getattr(args, 'compile_vae', False) or getattr(runtime, 'official_source', {}).get('vae_compile', False))
    inference = args.command in ('bf16', 'infer', 'infer_tracer')
    enabled = inference and compiled and (get_env('TRACER_MATRIX_VAE_CHANNELS_LAST', '1') != '0')
    decoder = runtime.pipeline.vae_decoder
    layers = [m for m in decoder.modules() if isinstance(m, (torch.nn.Conv3d, torch.nn.ConvTranspose3d))]
    if enabled:
        torch.nn.utils.convert_conv3d_weight_memory_format(decoder, torch.channels_last_3d)
    runtime.pipeline._tracer_vae_layout = dict(enabled=enabled, compiled=compiled, decoder_only=True, conv3d_layers=len(layers), channels_last_3d_layers=sum((m.weight.is_contiguous(memory_format=torch.channels_last_3d) for m in layers)))
    logging.info('Matrix VAE decoder layout: %s', runtime.pipeline._tracer_vae_layout)
    from runners.vae_runtime import configure_matrix_vae
    configure_matrix_vae(runtime, args, compiled=compiled)
    return runtime

def build_pipeline(args):
    if not torch.cuda.is_available():
        raise RuntimeError('Matrix-Game-2 generation requires CUDA')
    (root, weights) = checkpoint_paths(args)
    backend = import_backend()
    logging.info('Using bundled Matrix-Game-2 source: %s (upstream %s)', backend.root, backend_revision())
    from omegaconf import OmegaConf
    from safetensors.torch import load_file
    config = OmegaConf.load(backend.root / 'configs/inference_yaml/inference_universal.yaml')
    config.model_kwargs.model_config = str(backend.root / 'configs/distilled_model/universal')
    config.model_kwargs.timestep_shift = args.sample_shift
    config.context_noise = 0
    config.num_frame_per_block = 3
    if args.command == 'bf16' and getattr(args, 'bf16_implementation', 'official') == 'official':
        from runners.official_matrixgame2 import build
        runtime = build(args, backend, config, root, weights)
        configure_cache(runtime.pipeline, args.plan['latent_frames'], getattr(args, 'local_attn_size', -1), getattr(args, 'sink_size', 0))
        return configure_vae_decoder_layout(runtime, args)
    generator = backend.wrapper.WanDiffusionWrapper(**config.model_kwargs, is_causal=True)
    generator.load_state_dict(load_file(str(weights)), strict=True)
    decoder = backend.decoder.VAEDecoderWrapper()
    state = torch.load(root / 'Wan2.1_VAE.pth', map_location='cpu', weights_only=True)
    decoder.load_state_dict({k: v for (k, v) in state.items() if 'decoder.' in k or 'conv2' in k}, strict=True)
    del state
    pipeline = backend.pipeline.CausalInferencePipeline(config, generator=generator, vae_decoder=decoder)
    pipeline.to(device='cuda', dtype=torch.bfloat16).eval().requires_grad_(False)
    pipeline.vae_decoder.to(dtype=torch.float16)
    if args.compile_vae:
        pipeline.vae_decoder.compile(mode='max-autotune-no-cudagraphs')
    vae = backend.vae.get_wanx_vae_wrapper(str(root), torch.float16).to('cuda', torch.bfloat16)
    (window, sink) = (getattr(args, 'local_attn_size', -1), getattr(args, 'sink_size', 0))
    if window != -1 and args.command not in ('bf16', 'infer', 'infer_tracer'):
        raise ValueError('Existing calibration/replay requires full KV; bounded windows are inference-only')
    configure_cache(pipeline, args.plan['latent_frames'], window, sink)
    logging.info('Matrix-Game-2: %s; BF16 base; KV window=%d sink=%d; %d chunks; output=%d frames / %d FPS', weights, window, sink, args.plan['num_chunks'], args.plan['num_frames'], args.fps)
    logging.info('Target %.4fs -> %.4fs, whole chunks, no frame truncation', args.duration, args.plan['duration_seconds'])
    logging.info('Image + WASD/mouse conditioning; prompt text is metadata, not a model input')
    runtime = types.SimpleNamespace(model=generator.model, pipeline=pipeline, vae=vae, backend=backend)
    return configure_vae_decoder_layout(runtime, args)

class DiscardDecoder(torch.nn.Module):

    def forward(self, latents, *cache):
        return (torch.empty(1, 0, 3, 1, 1), cache)

class CPUDecoder(torch.nn.Module):

    def __init__(self, decoder):
        super().__init__()
        self.decoder = decoder

    def forward(self, *args):
        (video, cache) = self.decoder(*args)
        return (video.cpu(), cache)

def cache_runtime_enabled(args):
    command = getattr(args, 'command', None)
    return command == 'bf16' or (command in ('infer', 'infer_tracer') and getattr(args, 'quant_backend', 'reference') != 'reference')

@torch.no_grad()
def run_pipeline(runtime, sample, args, *, prompt_index, decode=True, return_tensor=False):
    seed = args.seed + prompt_index
    random.seed(seed)
    np.random.seed(seed % 2 ** 32)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    (pipeline, plan) = (runtime.pipeline, args.plan)
    device = next(runtime.model.parameters()).device
    dtype = next(runtime.model.parameters()).dtype
    (keyboard, mouse) = controls(sample, plan)
    with Image.open(sample.image_path) as image:
        image = ImageOps.fit(image.convert('RGB'), (640, 352), method=Image.Resampling.BILINEAR)
        array = np.array(image, dtype=np.float32) / 127.5 - 1
    image = torch.from_numpy(array).permute(2, 0, 1)[None, :, None].to(device=device, dtype=dtype)
    pixels = torch.zeros(1, 3, plan['native_frames'], 352, 640, device=device, dtype=dtype)
    pixels[:, :, :1] = image
    img_cond = runtime.vae.encode(pixels, device=device, tiled=True, tile_size=[44, 80], tile_stride=[23, 38]).to(device=device, dtype=dtype)
    del pixels
    mask = torch.ones_like(img_cond[:, :4])
    mask[:, :, 1:] = 0
    condition = dict(cond_concat=torch.cat([mask, img_cond], dim=1), visual_context=runtime.vae.clip.encode_video(image).to(device=device, dtype=dtype), keyboard_cond=torch.from_numpy(keyboard)[None].to(device=device, dtype=dtype), mouse_cond=torch.from_numpy(mouse)[None].to(device=device, dtype=dtype))
    noise = torch.randn(1, 16, plan['latent_frames'], 44, 80, device=device, dtype=dtype)
    decoder = pipeline.vae_decoder
    pipeline.vae_decoder = decoder if decode else DiscardDecoder()
    release_caches(pipeline)
    try:
        logging.info('Matrix-Game-2 rollout: sample=%s seed=%d decode=%s generated_latent_frames=%d', sample.sample_id, seed, decode, plan['latent_frames'])
        from quant.matrixgame2_runtime import optimize_cache_runtime
        optimized = cache_runtime_enabled(args)
        with optimize_cache_runtime(pipeline, num_chunks=plan['num_chunks'], active=optimized):
            result = pipeline.inference(noise=noise, conditional_dict=condition, return_latents=False, mode='universal', profile=False)
        if getattr(args, 'local_attn_size', -1) == -1:
            assert_full_kv(pipeline, plan['latent_frames'])
    finally:
        pipeline.vae_decoder = decoder
        release_caches(pipeline)
    if not decode:
        return None
    video = torch.cat(result, dim=1)[0]
    if video.shape[0] != plan['num_frames']:
        raise RuntimeError(f"Official decoder returned {video.shape[0]} frames, expected exactly {plan['num_frames']}; refusing to crop or pad")
    if return_tensor:
        return video.permute(1, 0, 2, 3)
    return save_video(video, args, prompt_index)

def save_video(video, args, prompt_index):
    if not torch.isfinite(video).all():
        raise RuntimeError('Matrix-Game-2 produced non-finite decoded frames')
    video = video.permute(0, 2, 3, 1).float().add(1).mul(127.5).clamp(0, 255).byte().cpu().numpy()
    from diffusers.utils import export_to_video
    path = Path(args.output_dir) / f'prompt-{prompt_index:05d}.mp4'
    export_to_video([Image.fromarray(frame) for frame in video], str(path), fps=args.fps)
    return path
