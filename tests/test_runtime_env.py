"""Runtime settings for the TRACER inference backends."""
import json
import os

import pytest

from quant.causal_runtime import enabled, optimization_settings
from quant.runtime_env import get_env


@pytest.fixture(autouse=True)
def clean_runtime_environment(monkeypatch):
    for name in list(os.environ):
        if name.startswith('TRACER_'):
            monkeypatch.delenv(name)


@pytest.mark.parametrize('name', [
    'TRACER_HOST_KV_INDICES', 'TRACER_SKIP_UNUSED_KV_REFRESH',
    'TRACER_FUSE_CORRECTION', 'TRACER_NCCL_TIMEOUT_SECONDS', 'TRACER_HUMMING_ROOT',
])
def test_environment_defaults_and_explicit_values(monkeypatch, name):
    assert get_env(name, 'default') == 'default'
    for value in ('1', '0', ''):
        monkeypatch.setenv(name, value)
        assert get_env(name, 'default') == value


@pytest.mark.parametrize('name', [
    'TRACER_HOST_KV_INDICES', 'TRACER_SKIP_UNUSED_KV_REFRESH', 'TRACER_FUSE_CORRECTION',
])
def test_optimization_switch_matches_report(monkeypatch, name):
    assert enabled(name)
    monkeypatch.setenv(name, '0')
    assert not enabled(name)
    assert optimization_settings()[name] is False
    monkeypatch.setenv(name, '1')
    assert enabled(name)
    assert optimization_settings()[name] is True


def test_reports_use_public_names():
    assert optimization_settings() == {
        'TRACER_HOST_KV_INDICES': True,
        'TRACER_SKIP_UNUSED_KV_REFRESH': True,
        'TRACER_FUSE_CORRECTION': True,
    }


def test_standard_environment_names_are_unchanged(monkeypatch):
    monkeypatch.setenv('CUDA_HOME', '/cuda')
    assert get_env('CUDA_HOME') == '/cuda'
    monkeypatch.delenv('CUDA_HOME')
    assert get_env('CUDA_HOME', '/fallback') == '/fallback'


def test_nccl_timeout_default_and_override(monkeypatch):
    from quant.distributed_runtime import process_group_timeout_seconds
    assert process_group_timeout_seconds() == 21600
    monkeypatch.setenv('TRACER_NCCL_TIMEOUT_SECONDS', '60')
    assert process_group_timeout_seconds() == 60
    monkeypatch.setenv('TRACER_NCCL_TIMEOUT_SECONDS', '0')
    with pytest.raises(ValueError, match='TRACER_NCCL_TIMEOUT_SECONDS must be positive'):
        process_group_timeout_seconds()


def test_cuda_extension_uses_public_paths_and_name(tmp_path, monkeypatch):
    import torch
    from torch.utils import cpp_extension
    from quant.kernels import nunchaku_cuda
    monkeypatch.setenv('TRACER_CUDA_HOME', '/public/cuda')
    monkeypatch.setenv('TRACER_CUDA_BUILD_DIR', str(tmp_path / 'build'))
    monkeypatch.setenv('TRACER_CUDA_VERBOSE', '0')
    monkeypatch.setenv('MAX_JOBS', '2')
    monkeypatch.setenv('TORCH_CUDA_ARCH_LIST', '8.9')
    monkeypatch.setattr(cpp_extension, 'CUDA_HOME', None)
    monkeypatch.setattr(torch.cuda, 'get_device_capability', lambda: (8, 9))
    monkeypatch.setattr(cpp_extension, 'load', lambda **kwargs: kwargs)
    nunchaku_cuda.extension.cache_clear()
    try:
        build = nunchaku_cuda.extension()
        assert cpp_extension.CUDA_HOME == '/public/cuda'
        assert build['name'] == 'tracer_nunchaku_cuda'
        assert build['build_directory'] == str(tmp_path / 'build')
        assert build['verbose'] is False
    finally:
        nunchaku_cuda.extension.cache_clear()


def test_humming_setup_writes_public_manifest(tmp_path, monkeypatch):
    from tools import setup_humming
    source = tmp_path / 'source'
    launcher = source / 'humming/csrc/launcher'
    launcher.mkdir(parents=True)
    (source / 'LICENSE').write_text('Fixture license\n')
    (source / 'humming/dtypes.py').write_text('    float8e8m0: torch.float8_e8m0fnu,\n')
    (launcher / 'utils.h').write_text('    case 20080800: return ScalarType::Float8_e8m0fnu;\n')
    (launcher / 'tma.h').write_text('    case ScalarType::Float8_e8m0fnu: return CU_TENSOR_MAP_DATA_TYPE_UINT8;\n')
    monkeypatch.setattr(setup_humming.subprocess, 'check_output',
                        lambda args, **kw: setup_humming.PIN if args[-1] == 'HEAD' else '')
    monkeypatch.setattr(setup_humming.subprocess, 'run', lambda *a, **kw: None)
    target = tmp_path / 'runtime'
    setup_humming.install(source, target)
    manifest = json.loads((target / 'tracer-install.json').read_text())
    assert manifest['commit'] == setup_humming.PIN
    assert list(target.glob('*-install.json')) == [target / 'tracer-install.json']
    assert (target / 'LICENSE').read_text() == 'Fixture license\n'
