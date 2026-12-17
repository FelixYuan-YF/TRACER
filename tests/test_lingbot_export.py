"""Verify the encoded artifact before publishing a LingBot result."""
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch

from runners import lingbot_v2_quant as runner
from tools import benchmark_end_to_end as bench


@pytest.fixture
def writer():
    source = runner.BUNDLED_MODEL_ROOT / 'experiments/LingBot-v2/wan/utils/utils.py'
    spec = spec_from_file_location('lingbot_video_utils', source)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_bundled_encoder_error_propagates(writer, tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        raise OSError('encoder unavailable')

    monkeypatch.setattr(writer.imageio, 'get_writer', fail)
    with pytest.raises(OSError, match='encoder unavailable'):
        runner.save_video(torch.zeros(3, 2, 16, 16), tmp_path / 'video.mp4', 16, writer)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize('payload', [None, b'', b'broken mp4'])
def test_invalid_export_preserves_previous_file(tmp_path, payload):
    target = tmp_path / 'video.mp4'
    target.write_bytes(b'previous output')

    def write(save_file, **kwargs):
        if payload is not None:
            Path(save_file).write_bytes(payload)

    with pytest.raises(RuntimeError, match='LingBot'):
        runner.save_video(torch.zeros(3, 2, 16, 16), target, 16, SimpleNamespace(save_video=write))
    assert target.read_bytes() == b'previous output'
    assert list(tmp_path.iterdir()) == [target]


def test_complete_video_required(writer, tmp_path):
    video = torch.zeros(3, 3, 16, 32)
    path = tmp_path / 'video.mp4'
    runner.save_video(video, path, 16, writer)
    encoded = path.read_bytes()
    assert encoded

    def replay(save_file, **kwargs):
        Path(save_file).write_bytes(encoded)

    for shape, message in [((3, 4, 16, 32), '3 frames'), ((3, 3, 32, 16), 'resolution')]:
        with pytest.raises(RuntimeError, match=message):
            runner.save_video(torch.zeros(shape), path, 16, SimpleNamespace(save_video=replay))
        assert path.read_bytes() == encoded


def test_silent_export_failure_marks_benchmark_failed(tmp_path, monkeypatch):
    args = bench.parser().parse_args(['--worker', 'GPTQ-W4', '--output', str(tmp_path)])
    props = SimpleNamespace(name='test', total_memory=1, major=8, minor=9)
    monkeypatch.setattr(torch.cuda, 'get_device_properties', lambda device: props)
    monkeypatch.setattr(torch, 'set_num_threads', lambda threads: None)
    monkeypatch.setattr(sys, 'argv', [])
    monkeypatch.setattr(runner, 'build_pipeline', None)

    def export():
        silent_writer = SimpleNamespace(save_video=lambda **kwargs: None)
        runner.save_video(torch.zeros(3, 2, 16, 16), tmp_path / 'video.mp4', 16, silent_writer)

    monkeypatch.setattr(runner, 'main', export)
    with pytest.raises(RuntimeError, match='produced no video'):
        bench.worker(args)
    report = json.loads((tmp_path / args.worker / 'metrics.json').read_text())
    assert report['status'] == 'failed'
    assert 'produced no video' in report['error']
