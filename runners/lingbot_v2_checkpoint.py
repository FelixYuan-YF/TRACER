"""Offline loader for the root-sharded LingBot-v2 1.3B release.

Official snapshot: 7e36a5f919f86cb4255cc9bfc30adb44963fbde1 (2026-09-07).
It has no config.json, T5 or VAE. Shapes come from safetensors headers, not
the misleading shared i2v-A14B preset. Head count is not encoded in weights:
12 is the Wan 1.3B convention, exposed as --lingbot-num-heads for verification.
The existing 14B loading path is intentionally unchanged.
"""
from __future__ import annotations
from contextlib import contextmanager
import importlib
import json
import logging
import math
from pathlib import Path
import struct
LOG = logging.getLogger(__name__)

def add_lingbot_checkpoint_args(parser):
    parser.add_argument('--lingbot-model-size', choices=('14b', '1.3b'), default='14b')
    parser.add_argument('--shared-checkpoint-dir', help='Existing LingBot-v2 14B assets: T5, tokenizer and Wan2.1 VAE; no 14B DiT is loaded')
    parser.add_argument('--lingbot-num-heads', type=int, help='1.3B only: attention heads (default 12; not stored in the published shards)')

def lingbot_identity(args):
    size = getattr(args, 'lingbot_model_size', '14b')
    identity = {'lingbot_model_size': size}
    if size == '1.3b':
        heads = getattr(args, 'lingbot_num_heads', None)
        identity['lingbot_num_heads'] = 12 if heads is None else heads
    return identity

def validate_lingbot_identity(payload, args):
    for (key, value) in lingbot_identity(args).items():
        actual = payload.get(key, '14b' if key == 'lingbot_model_size' else None)
        if actual != value:
            raise ValueError(f'LingBot artifact {key} mismatch: {actual!r} != {value!r}; use a checkpoint from the same model')

def read_shard_layout(root):
    """Read only small headers; never load weights or contact the network."""
    root = Path(root).expanduser().resolve()
    index_path = next((root / name for name in ('model.safetensors.index.json', 'diffusion_pytorch_model.safetensors.index.json') if (root / name).is_file()), root / 'model.safetensors.index.json')
    with index_path.open(encoding='utf-8') as handle:
        weight_map = json.load(handle)['weight_map']
    shapes = {}
    shards = []
    for name in sorted(set(weight_map.values())):
        path = (root / name).resolve()
        if not path.is_relative_to(root):
            raise ValueError(f'Shard escapes checkpoint directory: {name}')
        with path.open('rb') as handle:
            raw = handle.read(8)
            if len(raw) != 8:
                raise ValueError(f'Truncated safetensors header: {path}')
            length = struct.unpack('<Q', raw)[0]
            if length > 16 * 1024 * 1024:
                raise ValueError(f'Invalid safetensors header size: {path}')
            header = json.loads(handle.read(length))
        for (key, value) in header.items():
            if key == '__metadata__':
                continue
            if key in shapes or weight_map.get(key) != name:
                raise ValueError(f'Shard index/key mismatch: {key}')
            shapes[key] = tuple(value['shape'])
        shards.append(path)
    if set(shapes) != set(weight_map):
        raise ValueError('Shard index contains missing tensors')
    return (shards, shapes)

def infer_small_config(shapes, num_heads=12):
    patch = shapes['patch_embedding.weight']
    (dim, in_dim) = patch[:2]
    patch_size = tuple(patch[2:])
    layers = {int(key.split('.')[1]) for key in shapes if key.startswith('blocks.')}
    if not layers or layers != set(range(max(layers) + 1)):
        raise ValueError('Non-contiguous LingBot transformer blocks')
    if (dim, len(layers), in_dim, patch_size) != (1536, 30, 36, (1, 2, 2)):
        raise ValueError(f'Not the supported LingBot-v2 1.3B I2V architecture: dim={dim}, blocks={len(layers)}, input={in_dim}, patch={patch_size}')
    if num_heads <= 0 or dim % num_heads or dim // num_heads % 2:
        raise ValueError(f'Invalid attention heads {num_heads} for hidden dimension {dim}')
    out_dim = shapes['head.head.weight'][0] // math.prod(patch_size)
    config = dict(model_type='i2v', patch_size=patch_size, text_len=512, in_dim=in_dim, dim=dim, ffn_dim=shapes['blocks.0.ffn.0.weight'][0], freq_dim=shapes['time_embedding.0.weight'][1], text_dim=shapes['text_embedding.0.weight'][1], out_dim=out_dim, num_heads=num_heads, num_layers=len(layers), qk_norm=True, cross_attn_norm=True, eps=1e-06)
    if (config['out_dim'], config['text_dim'], config['ffn_dim']) != (16, 4096, 8960):
        raise ValueError(f'Unexpected 1.3B latent/text/FFN dimensions: {config}')
    return config

def configure_lingbot_checkpoint(args, cfg):
    size = getattr(args, 'lingbot_model_size', '14b')
    if size == '14b':
        if getattr(args, 'infer_mode', 'causal_fast') != 'causal_fast':
            return None
        if getattr(args, 'lingbot_num_heads', None) is not None:
            raise ValueError('--lingbot-num-heads is only supported for 1.3B')
        dit = Path(args.checkpoint_dir).expanduser().resolve() / cfg.fast_checkpoint
        if (dit / 'config.json').is_file() or not dit.is_dir():
            return None
        (shards, shapes) = read_shard_layout(dit)
        patch = shapes['patch_embedding.weight']
        layers = {int(k.split('.')[1]) for k in shapes if k.startswith('blocks.')}
        if (patch[0], len(layers), tuple(patch[2:])) != (5120, 40, (1, 2, 2)) or layers != set(range(40)):
            raise ValueError('Unexpected LingBot 14B shard architecture')
        model_config = dict(model_type='i2v', patch_size=tuple(patch[2:]), text_len=512, in_dim=patch[1], dim=patch[0], ffn_dim=shapes['blocks.0.ffn.0.weight'][0], freq_dim=shapes['time_embedding.0.weight'][1], text_dim=shapes['text_embedding.0.weight'][1], out_dim=shapes['head.head.weight'][0] // math.prod(patch[2:]), num_heads=40, num_layers=40, qk_norm=True, cross_attn_norm=True, eps=1e-06)
        for (key, value) in model_config.items():
            setattr(cfg, key, value)
        args.lingbot_model_config = model_config
        return (shards, shapes, model_config)
    if args.model_variant != 'lingbot_v2' or args.infer_mode != 'causal_fast':
        raise ValueError('1.3B supports MODEL_VARIANT=lingbot_v2 and INFER_MODE=causal_fast only')
    if not getattr(args, 'shared_checkpoint_dir', None):
        raise ValueError('1.3B has no T5/VAE: specify --shared-checkpoint-dir pointing to existing LingBot-v2 14B assets')
    (shards, shapes) = read_shard_layout(args.checkpoint_dir)
    model_config = infer_small_config(shapes, lingbot_identity(args)['lingbot_num_heads'])
    shared = Path(args.shared_checkpoint_dir).expanduser().resolve()
    for key in ('t5_checkpoint', 't5_tokenizer', 'vae_checkpoint'):
        path = shared / getattr(cfg, key)
        if not path.exists():
            raise FileNotFoundError(f'Missing shared {key}: {path}')
        setattr(cfg, key, str(path))
        LOG.info('LingBot 1.3B reused %s: %s', key, path)
    for (key, value) in model_config.items():
        setattr(cfg, key, value)
    cfg.sample_shift = 5.0
    LOG.warning('LingBot 1.3B: heads=%d (not encoded in shards; default follows Wan 1.3B), dim=%d, blocks=%d; verify BF16 before comparing quantization', model_config['num_heads'], model_config['dim'], model_config['num_layers'])
    args.lingbot_model_config = model_config
    return (shards, shapes, model_config)

def load_small_model(model_cls, layout, *, dtype, local_attn_size, sink_size):
    """Materialize one shard at a time; no full FP32 model or random CPU init."""
    import torch
    from accelerate import init_empty_weights
    from safetensors.torch import load_file
    (shards, shapes, config) = layout
    with init_empty_weights(include_buffers=False):
        model = model_cls(**config, local_attn_size=local_attn_size, sink_size=sink_size)
    expected = {key: tuple(value.shape) for (key, value) in model.state_dict().items()}
    if expected != shapes:
        missing = sorted(set(expected) - set(shapes))[:8]
        extra = sorted(set(shapes) - set(expected))[:8]
        wrong = [key for key in expected.keys() & shapes.keys() if expected[key] != shapes[key]][:8]
        raise ValueError(f'LingBot state dict differs from WanModelFast: missing={missing}, extra={extra}, wrong_shapes={wrong}')
    for (index, shard) in enumerate(shards):
        LOG.info('Loading LingBot shard %d/%d: %s -> %s', index + 1, len(shards), shard.name, dtype)
        state = load_file(str(shard), device='cpu')
        state = {key: value.to(dtype=dtype) if value.is_floating_point() else value for (key, value) in state.items()}
        model.load_state_dict(state, strict=False, assign=True)
        del state
    if any((value.is_meta for value in model.parameters())):
        raise RuntimeError('LingBot model still contains unmaterialized parameters')
    if getattr(model, 'freqs', torch.empty(0)).is_meta:
        raise RuntimeError('LingBot RoPE was unexpectedly created on meta')
    return model.eval().requires_grad_(False)

@contextmanager
def small_checkpoint_loader(wan, layout):
    """Temporary constructor hook for validated root-sharded checkpoints."""
    if layout is None:
        yield
        return
    module = importlib.import_module(wan.WanI2VCausal.__module__)
    original = module.WanModelFast

    class LocalShardLoader:

        @classmethod
        def from_pretrained(cls, checkpoint_dir, **kwargs):
            return load_small_model(original, layout, dtype=kwargs['torch_dtype'], local_attn_size=kwargs['local_attn_size'], sink_size=kwargs['sink_size'])
    module.WanModelFast = LocalShardLoader
    try:
        yield
    finally:
        module.WanModelFast = original
