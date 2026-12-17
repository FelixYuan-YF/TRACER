"""Official HY-WorldPlay inference with reported loading and execution adapters."""
from quant.runtime_env import get_env
from contextlib import contextmanager
import hashlib
import importlib
import os
from types import MethodType
from pathlib import Path
import subprocess
import sys
DEFAULT_ROOT = 'upstream/HY-WorldPlay-official'
URL = 'https://github.com/Tencent-Hunyuan/HY-WorldPlay'

@contextmanager
def fsdp_import_compatibility():
    """Expose PyTorch 2.5's real policy class while importing upstream type hints."""
    import torch.distributed.fsdp as fsdp
    added = not hasattr(fsdp, 'MixedPrecisionPolicy')
    if added:
        from torch.distributed._composable.fsdp import MixedPrecisionPolicy
        fsdp.MixedPrecisionPolicy = MixedPrecisionPolicy
    try:
        yield ('composable_fsdp_alias' if added else 'native_public_api')
    finally:
        if added:
            del fsdp.MixedPrecisionPolicy

class _CheckpointTorch:
    """Delegate everything except the single upstream checkpoint load to torch."""

    def __init__(self, torch_module, checkpoint):
        self._torch = torch_module
        self._checkpoint = Path(checkpoint).resolve()
        self.loads = 0

    def __getattr__(self, name):
        return getattr(self._torch, name)

    def load(self, path, *args, **kwargs):
        if isinstance(path, (str, Path)) and Path(path).resolve() == self._checkpoint:
            if args:
                args = ('cpu', *args[1:])
                kwargs.pop('map_location', None)
            else:
                kwargs['map_location'] = 'cpu'
            kwargs['mmap'] = True
            self.loads += 1
        return self._torch.load(path, *args, **kwargs)

@contextmanager
def checkpoint_loading(generate, checkpoint, device):
    """Scope the CPU staging override to wan.generate during initialization only."""
    original = generate.torch
    proxy = _CheckpointTorch(original, checkpoint) if device == 'cpu' else None
    if proxy is not None:
        generate.torch = proxy
    try:
        yield proxy
    finally:
        generate.torch = original

def provenance(root):
    root = Path(root).expanduser().resolve()

    def git(*args):
        return subprocess.check_output(['git', '-C', str(root), *args], text=True).strip()
    if Path(git('rev-parse', '--show-toplevel')).resolve() != root or git('remote', 'get-url', 'origin').removesuffix('.git') != URL:
        raise ValueError('Expected a separate official HY-WorldPlay checkout')
    if git('status', '--porcelain', '--untracked-files=all', '--', 'wan', 'hyvideo'):
        raise ValueError('Official HY-WorldPlay source is modified')
    if not (root / 'wan/generate.py').is_file():
        raise FileNotFoundError(root / 'wan/generate.py')
    h = hashlib.sha256()
    for folder in ('wan', 'hyvideo'):
        for path in sorted((root / folder).rglob('*.py')):
            h.update(str(path.relative_to(root)).encode())
            h.update(path.read_bytes())
    return dict(kind='official', url=URL, root=str(root), git_commit=git('rev-parse', 'HEAD'), source_sha256=h.hexdigest(), modified=False)

def build_runner(args):
    from runners.hyworld_history import validate_args, install as install_history
    validate_args(args, official=True)
    from runners.benchmark_resolution import resolution, install_hyworld
    resolution(args, 'hyworld')
    root = Path(args.official_root).expanduser().resolve()
    identity = provenance(root)
    if any((n == 'wan' or n.startswith('wan.') for n in sys.modules)):
        raise RuntimeError('Official HY-WorldPlay requires a fresh process')
    sys.path[:0] = [str(root), str(root / 'wan')]
    with fsdp_import_compatibility() as fsdp_mode:
        generate = importlib.import_module('wan.generate')
    checkpoint = str(Path(args.checkpoint_path).expanduser().resolve())
    load_device = args.official_load_device
    with checkpoint_loading(generate, checkpoint, load_device) as staged:
        runner = generate.WanRunner(model_id=str(Path(args.model_id).expanduser().resolve()), ckpt_path=checkpoint, ar_model_path=str(Path(args.ar_model_path).expanduser().resolve()))
    if staged is not None and staged.loads != 1:
        raise RuntimeError('Official checkpoint CPU staging was not used exactly once')
    offload = getattr(args, 'offload_text_encoder', True)
    if offload:
        from runners.hyworld_offload import install_text_encoder_offload
        install_text_encoder_offload(runner.pipe, runner.device)
    geometry = install_hyworld(runner.pipe, args, official=True)
    history = install_history(runner, args, official=True)
    eager_blocks = get_env('TRACER_HYWORLD_EAGER_BLOCKS', '1') != '0'
    changed_blocks = []
    if eager_blocks:
        for (index, block) in enumerate(runner.pipe.transformer.blocks):
            original = getattr(type(block).forward, '_torchdynamo_orig_callable', None)
            if original is not None:
                block.forward = MethodType(original, block)
                changed_blocks.append(index)
    runner._tracer_official_source = identity
    runner._tracer_official_compatibility = dict(fsdp_policy_import=fsdp_mode, checkpoint_load_device=load_device, checkpoint_mmap=load_device == 'cpu', inference_implementation='upstream_with_geometry_and_history_adapters' if geometry and history else 'upstream_with_history_adapter' if history else 'upstream_with_spatial_geometry_adapter' if geometry else 'unmodified_upstream', resolution_adapter=geometry, history_adapter=history, memory_frames=args.memory_frames, temporal_context_size=args.temporal_context_size, pred_latent_size=args.pred_latent_size, text_encoder_offload=offload, text_encoder_execution='cuda', text_encoder_idle_device='cpu' if offload else 'cuda', placement_wrapper='encode_prompt CPU/GPU transfers only' if offload else None)
    runner._tracer_official_compatibility['block_execution'] = dict(eager_requested=eager_blocks, original_forward_blocks=changed_blocks, upstream_source_modified=False)
    if changed_blocks:
        runner._tracer_official_compatibility['inference_implementation'] += '_with_eager_blocks'
    from runners.vae_runtime import configure_hyworld_vae
    vae_settings = configure_hyworld_vae(runner, args)
    runner._tracer_official_compatibility['vae_runtime'] = vae_settings
    if vae_settings['enabled']:
        runner._tracer_official_compatibility['inference_implementation'] += '_with_vae_runtime'
    return (runner, generate, root)
