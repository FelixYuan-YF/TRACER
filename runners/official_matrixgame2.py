"""Call the pinned Matrix-Game model initializer for the BF16 baseline."""
import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import torch

def provenance(root):
    root = Path(root)
    source = json.loads((root / 'UPSTREAM.json').read_text())
    digest = hashlib.sha256()
    for entry in source['files']:
        data = (root / entry['path']).read_bytes()
        if hashlib.sha256(data).hexdigest() != entry['sha256']:
            raise ValueError('Official Matrix source modified: ' + entry['path'])
        digest.update(entry['path'].encode())
        digest.update(data)
    return dict(kind='official-model-initializer', repository=source['repository'], revision=source['revision'], source_sha256=digest.hexdigest(), vae_compile=True)

def build(args, backend, config, asset_root, weights):
    identity = provenance(backend.root)
    spec = importlib.util.spec_from_file_location('_tracer_official_matrixgame2_entry', backend.root / 'inference.py')
    entry = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(entry)
    owner = entry.InteractiveGameInference.__new__(entry.InteractiveGameInference)
    owner.args = SimpleNamespace(pretrained_model_path=str(asset_root), checkpoint_path=str(weights))
    owner.device = torch.device('cuda')
    owner.weight_dtype = torch.bfloat16
    owner.config = config
    owner._init_models()
    if provenance(backend.root) != identity:
        raise RuntimeError('Official Matrix source changed during model loading')
    return SimpleNamespace(model=owner.pipeline.generator.model, pipeline=owner.pipeline, vae=owner.vae, backend=backend, official_source=identity)
