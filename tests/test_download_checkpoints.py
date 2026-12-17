"""Download selection and failure handling without networking or model weights."""
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / 'download_checkpoints.sh'
FAMILIES = ('HYWorld', 'MatrixGame2', 'LingBotV2_1_3B', 'LingBotV2_14B')
A6_FAMILIES = ('HYWorld', 'LingBotV2_1_3B')


@pytest.fixture
def download_env(tmp_path):
    binary_dir = tmp_path / 'bin'
    binary_dir.mkdir()
    log = tmp_path / 'hf_calls.jsonl'
    hf = binary_dir / 'hf'
    hf.write_text(f'#!{sys.executable}\n' + '''import json, os, sys
from pathlib import Path
log = Path(os.environ['MOCK_HF_LOG'])
with log.open('a') as handle:
    handle.write(json.dumps(sys.argv[1:]) + '\\n')
if len(log.read_text().splitlines()) == int(os.environ.get('MOCK_HF_FAIL_AT', '0')):
    sys.exit(23)
''')
    hf.chmod(0o755)
    env = dict(os.environ, PATH=str(binary_dir), MOCK_HF_LOG=str(log))
    env.pop('HF_RELEASE_REPO', None)
    return env, log


def invoke(*args, env):
    return subprocess.run(['/bin/bash', str(SCRIPT), *map(str, args)],
                          env=env, capture_output=True, text=True, check=False)


def calls(log):
    return [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []


def prepared(rows):
    return [row for row in rows if row[1] == 'publisher/tracer-release']


@pytest.mark.parametrize('family, bits, act', [
    *((family, bits, 8) for family in FAMILIES for bits in (3, 4)),
    *((family, 4, 6) for family in A6_FAMILIES),
])
@pytest.mark.parametrize('method, label', [('gptq', 'GPTQ'), ('turboboa', 'TurboBoA')])
@pytest.mark.parametrize('variant', ('bf16', 'quant', 'tracer', 'all'))
def test_download_selection(family, method, label, variant, bits, act, tmp_path, download_env):
    env, log = download_env
    destination = tmp_path / 'weights with spaces'
    run = invoke('--data-root', destination, '--model', family, '--variant', variant,
                 '--method', method, '--weight-bits', bits, '--activation-bits', act,
                 '--repo', 'publisher/tracer-release', env=env)
    assert run.returncode == 0, run.stderr
    rows = calls(log)
    assert rows and all(row[0] == 'download' for row in rows)
    expected_upstream = {
        'HYWorld': {'Wan-AI/Wan2.2-TI2V-5B-Diffusers', 'tencent/HY-WorldPlay'},
        'MatrixGame2': {'Skywork/Matrix-Game-2.0'},
        'LingBotV2_1_3B': {'robbyant/lingbot-world-v2-1.3b-causal-fast',
                         'robbyant/lingbot-world-v2-14b-causal-fast'},
        'LingBotV2_14B': {'robbyant/lingbot-world-v2-14b-causal-fast'},
    }
    assert {row[1] for row in rows if row not in prepared(rows)} == expected_upstream[family]
    for row in rows:
        assert row[row.index('--local-dir') + 1].startswith(str(destination))
    selected = [row[2] for row in prepared(rows)]
    assert all(row[row.index('--local-dir') + 1] == str(destination) for row in prepared(rows))
    directory = f'{family}/W{bits}A{act}_{label}'
    expected = [] if variant == 'bf16' else [f'{directory}/quant_model.pt']
    if variant in ('tracer', 'all'):
        expected.append(f'{directory}/tracer.pt')
    assert selected == expected
    if family == 'LingBotV2_1_3B':
        shared = [row for row in rows if row[1] == 'robbyant/lingbot-world-v2-14b-causal-fast']
        assert len(shared) == 2
        assert 'models_t5_umt5-xxl-enc-bf16.pth' in shared[0]
        assert 'Wan2.1_VAE.pth' in shared[0]
        assert 'google/umt5-xxl/*' in shared[1]


@pytest.mark.parametrize('method, label', [('gptq', 'GPTQ'), ('turboboa', 'TurboBoA')])
@pytest.mark.parametrize('bits', [3, 4])
def test_all_models_deduplicate_shared_assets_and_pin_only_release(method, label, bits, tmp_path, download_env):
    env, log = download_env
    env['HF_RELEASE_REPO'] = 'publisher/tracer-release'
    run = invoke('--data-root', tmp_path / 'weights', '--method', method,
                 '--weight-bits', bits, '--revision', 'release-v1', env=env)
    assert run.returncode == 0, run.stderr
    rows = calls(log)
    assert len(prepared(rows)) == 8
    assert {row[2] for row in prepared(rows)} == {
        path for family in FAMILIES for path in (
            f'{family}/W{bits}A8_{label}/quant_model.pt',
            f'{family}/W{bits}A8_{label}/tracer.pt',
        )
    }
    shared = [row for row in rows if row[1] == 'robbyant/lingbot-world-v2-14b-causal-fast']
    assert len(shared) == 1 and '--include' not in shared[0]
    for row in rows:
        if row in prepared(rows):
            assert row[row.index('--revision') + 1] == 'release-v1'
        else:
            assert '--revision' not in row


@pytest.mark.parametrize('method, label', [('gptq', 'GPTQ'), ('turboboa', 'TurboBoA')])
def test_w4a6_all_models_include_shared_assets_only_for_14b(method, label, tmp_path, download_env):
    env, log = download_env
    run = invoke('--data-root', tmp_path, '--model', 'all', '--activation-bits', 6,
                 '--method', method, '--repo', 'publisher/tracer-release', env=env)
    assert run.returncode == 0, run.stderr
    rows = calls(log)
    assert [row[2] for row in prepared(rows)] == [
        path for family in A6_FAMILIES for path in (
            f'{family}/W4A6_{label}/quant_model.pt',
            f'{family}/W4A6_{label}/tracer.pt',
        )
    ]
    assert not any(row[1] == 'Skywork/Matrix-Game-2.0' for row in rows)
    shared = [row for row in rows if row[1] == 'robbyant/lingbot-world-v2-14b-causal-fast']
    assert len(shared) == 2
    assert shared[0][2:4] == ['models_t5_umt5-xxl-enc-bf16.pth', 'Wan2.1_VAE.pth']
    assert shared[1][2:4] == ['--include', 'google/umt5-xxl/*']


def test_bf16_only_ignores_quantization_selection(tmp_path, download_env):
    env, log = download_env
    run = invoke('--data-root', tmp_path, '--variant', 'bf16', '--activation-bits', 6,
                 '--weight-bits', 3, '--model', 'MatrixGame2', env=env)
    assert run.returncode == 0, run.stderr
    assert [row[1] for row in calls(log)] == ['Skywork/Matrix-Game-2.0']


def test_default_checkpoint_repo(tmp_path, download_env):
    env, log = download_env
    run = invoke('--data-root', tmp_path, '--model', 'HYWorld', '--variant', 'tracer', env=env)
    assert run.returncode == 0, run.stderr
    assert [row[1:3] for row in calls(log)[-2:]] == [
        ['FelixYuan-YF/TRACER', 'HYWorld/W4A8_GPTQ/quant_model.pt'],
        ['FelixYuan-YF/TRACER', 'HYWorld/W4A8_GPTQ/tracer.pt'],
    ]


def test_explicit_repo_overrides_environment(tmp_path, download_env):
    env, log = download_env
    env['HF_RELEASE_REPO'] = 'other/weights'
    run = invoke('--data-root', tmp_path / 'weights', '--model', 'MatrixGame2',
                 '--repo', 'publisher/tracer-release', env=env)
    assert run.returncode == 0, run.stderr
    assert len(prepared(calls(log))) == 2


def test_bf16_needs_no_release_repo_and_accepts_checkout_destination(download_env):
    env, log = download_env
    # The fake hf only logs; no model assets or directories are created.
    run = invoke('--data-root', ROOT, '--model', 'MatrixGame2', '--variant', 'bf16', env=env)
    assert run.returncode == 0, run.stderr
    assert calls(log) == [['download', 'Skywork/Matrix-Game-2.0', '--local-dir',
                           str(ROOT / 'pretrained_models/Skywork/Matrix-Game-2.0')]]


def test_help_needs_no_paths_repo_or_executables(tmp_path, download_env):
    env, log = download_env
    env['PATH'] = str(tmp_path / 'no-executables')
    run = invoke('--help', env=env)
    assert run.returncode == 0, run.stderr
    assert '--data-root DIR' in run.stdout and '--dry-run' in run.stdout
    assert '--activation-bits' in run.stdout and 'W4A6' in run.stdout
    assert not log.exists()


@pytest.mark.parametrize('method', ['gptq', 'turboboa'])
@pytest.mark.parametrize('bits', [3, 4])
def test_dry_run_without_hf_or_directory_writes(method, bits, tmp_path, download_env):
    env, log = download_env
    env['PATH'] = str(tmp_path / 'no-executables')
    destination = tmp_path / 'new directory' / 'weights'
    run = invoke('--data-root', destination,
                 '--method', method, '--weight-bits', bits, '--dry-run', env=env)
    assert run.returncode == 0, run.stderr
    plans = [shlex.split(line.removeprefix('[dry-run] ')) for line in run.stdout.splitlines()]
    assert len(plans) == 14 and all(row[:2] == ['hf', 'download'] for row in plans)
    assert sum(row[2] == 'FelixYuan-YF/TRACER' for row in plans) == 8
    assert not destination.parent.exists()
    assert not log.exists()


def test_legacy_gptq_variant_keeps_default_paths(tmp_path, download_env):
    env, log = download_env
    run = invoke('--data-root', tmp_path / 'weights', '--model', 'HYWorld',
                 '--variant', 'gptq', '--repo', 'publisher/tracer-release', env=env)
    assert run.returncode == 0, run.stderr
    assert [row[2] for row in prepared(calls(log))] == [
        'HYWorld/W4A8_GPTQ/quant_model.pt'
    ]


def test_turboboa_destination_is_not_shell_evaluated(tmp_path, download_env):
    env, log = download_env
    destination = tmp_path / 'weights;$(touch INJECTED)`touch OTHER`'
    run = invoke('--data-root', destination, '--model', 'MatrixGame2',
                 '--method', 'turboboa', '--variant', 'tracer',
                 '--repo', 'publisher/tracer-release', env=env)
    assert run.returncode == 0, run.stderr
    assert all(row[row.index('--local-dir') + 1] == str(destination)
               for row in prepared(calls(log)))
    assert not destination.exists()


@pytest.mark.parametrize('extra, message', [
    (['--model', 'invalid'], 'Unsupported model'),
    (['--method', 'invalid'], 'Unsupported method'),
    (['--method'], '--method requires a value'),
    (['--method', 'turboboa', '--variant', 'gptq'], '--variant gptq requires --method gptq'),
    (['--weight-bits'], '--weight-bits requires a value'),
    (['--weight-bits', '--dry-run'], '--weight-bits requires a value'),
    (['--weight-bits', '2'], 'Unsupported weight bits'),
    (['--weight-bits', '8'], 'Unsupported weight bits'),
    (['--weight-bits', '3.0'], 'Unsupported weight bits'),
    (['--weight-bits', '03'], 'Unsupported weight bits'),
    (['--activation-bits'], '--activation-bits requires a value'),
    (['--activation-bits', '7'], 'Unsupported activation bits'),
    (['--activation-bits', '06'], 'Unsupported activation bits'),
    (['--activation-bits', '6', '--weight-bits', '3'], 'W3A6'),
    (['--activation-bits', '6', '--model', 'MatrixGame2'], 'W4A6'),
    (['--activation-bits', '6', '--model', 'LingBotV2_14B'], 'W4A6'),
    (['--variant', 'invalid'], 'Unsupported variant'),
    (['--model'], '--model requires a value'),
    (['--repo', ''], '--repo requires a value'),
    (['--repo', '--dry-run'], '--repo requires a value'),
    (['--repo', 'not-a-repository'], 'OWNER/REPOSITORY'),
    (['--repo', 'YOUR_ORG/YOUR_RELEASE_REPO'], 'Replace YOUR_ORG'),
    (['--variant', 'bf16', '--revision', 'v1'], 'cannot be used with --variant bf16'),
    (['--unknown'], 'Unknown argument'),
])
def test_bad_parameters_fail_before_download(extra, message, tmp_path, download_env):
    env, log = download_env
    destination = tmp_path / 'weights'
    run = invoke('--data-root', destination, *extra, env=env)
    assert run.returncode == 2
    assert message in run.stderr
    assert not log.exists() and not destination.exists()


def test_data_root_is_required(download_env):
    env, log = download_env
    run = invoke('--variant', 'bf16', env=env)
    assert run.returncode == 2 and '--data-root is required' in run.stderr
    assert not log.exists()


def test_missing_hf_fails_without_writes(tmp_path, download_env):
    env, log = download_env
    env['PATH'] = str(tmp_path / 'no-executables')
    destination = tmp_path / 'weights'
    run = invoke('--data-root', destination, '--variant', 'bf16', env=env)
    assert run.returncode == 2 and 'hf is not installed' in run.stderr
    assert not log.exists() and not destination.exists()


@pytest.mark.parametrize('method', ['gptq', 'turboboa'])
def test_hf_failure_stops_remaining_downloads(method, tmp_path, download_env):
    env, log = download_env
    env['MOCK_HF_FAIL_AT'] = '2'
    run = invoke('--data-root', tmp_path / 'weights', '--repo', 'publisher/tracer-release',
                 '--method', method, env=env)
    assert run.returncode == 23
    assert 'remaining downloads were not started' in run.stderr
    assert len(calls(log)) == 2
