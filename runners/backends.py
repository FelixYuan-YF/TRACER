"""Locations and import isolation for the bundled model backends."""
from pathlib import Path
import sys
BUNDLED_MODEL_ROOT = Path(__file__).resolve().parents[1] / 'third_party/model_backends'

def activate_model_backend(root, model):
    root = Path(root).expanduser().resolve()
    experiment = root / 'experiments' / model
    if not (experiment / 'wan/__init__.py').is_file():
        raise FileNotFoundError(f'Model backend missing: {experiment}')
    prefixes = ('wan', 'hyvideo', 'models', 'distributed', 'inference', 'logging_utils', 'quant_videogen')
    for (name, module) in list(sys.modules.items()):
        if any((name == p or name.startswith(p + '.') for p in prefixes)):
            file = getattr(module, '__file__', None)
            expected = root / 'quant_videogen' if name.split('.')[0] == 'quant_videogen' else experiment
            if file and (not Path(file).resolve().is_relative_to(expected)):
                del sys.modules[name]
    paths = [root, experiment]
    if model == 'HY-WorldPlay':
        paths.append(experiment / 'wan')
    for path in paths:
        if str(path) in sys.path:
            sys.path.remove(str(path))
        sys.path.insert(0, str(path))
    return experiment
