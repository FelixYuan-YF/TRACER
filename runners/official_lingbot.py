"""Load BF16 LingBot models from a verified upstream checkout."""
from __future__ import annotations
import copy
import hashlib
import importlib
from pathlib import Path
import subprocess
import sys
OFFICIAL_URL = 'https://github.com/Robbyant/lingbot-world-v2'
DEFAULT_ROOT = 'upstream/lingbot-world-v2-official'

def provenance(root):
    root = Path(root).expanduser().resolve()

    def git(*args):
        return subprocess.check_output(['git', '-C', str(root), *args], text=True).strip()
    if Path(git('rev-parse', '--show-toplevel')).resolve() != root:
        raise ValueError('Official source must be a separate upstream checkout')
    remote = git('remote', 'get-url', 'origin').removesuffix('.git').rstrip('/')
    if remote.lower() != OFFICIAL_URL.lower():
        raise ValueError(f'Expected official LingBot origin, got {remote}')
    if git('status', '--porcelain', '--untracked-files=all', '--', 'wan'):
        raise ValueError('Official wan source is modified; refusing to label it official')
    paths = sorted((root / 'wan').rglob('*.py'))
    if not paths or not (root / 'wan/image2video.py').is_file():
        raise FileNotFoundError('Official checkout must include the wan source directory')
    digest = hashlib.sha256()
    for path in paths:
        digest.update(str(path.relative_to(root)).encode())
        digest.update(path.read_bytes())
    return dict(kind='official', url=OFFICIAL_URL, root=str(root), git_commit=git('rev-parse', 'HEAD'), git_tree=git('rev-parse', 'HEAD:wan'), source_sha256=digest.hexdigest(), modified=False)

def build_pipeline(args, root):
    identity = provenance(root)
    root = Path(identity['root'])
    if any((name == 'wan' or name.startswith('wan.') for name in sys.modules)):
        raise RuntimeError('Official BF16 requires a fresh process before importing wan')
    sys.path.insert(0, str(root))
    wan = importlib.import_module('wan')
    configs = importlib.import_module('wan.configs')
    utils = importlib.import_module('wan.utils.utils')
    task = 'i2v-1.3B' if getattr(args, 'lingbot_model_size', '1.3b') == '1.3b' else 'i2v-A14B'
    cfg = copy.deepcopy(configs.WAN_CONFIGS[task])
    pipeline = wan.WanI2VCausal(config=cfg, checkpoint_dir=args.checkpoint_dir, assets_dir=args.shared_checkpoint_dir, device_id=0, rank=0, t5_fsdp=False, dit_fsdp=False, use_sp=False, t5_cpu=args.t5_cpu, convert_model_dtype=False, local_attn_size=args.local_attn_size, sink_size=args.sink_size, infer_mode=args.infer_mode)
    for (name, module) in list(sys.modules.items()):
        if name == 'wan' or name.startswith('wan.'):
            path = getattr(module, '__file__', None)
            if path and (not Path(path).resolve().is_relative_to(root)):
                raise RuntimeError(f'Nonofficial module imported: {name}: {path}')
    if provenance(root) != identity:
        raise RuntimeError('Official source changed while loading')
    return (pipeline, cfg, configs.MAX_AREA_CONFIGS[args.size], utils)
