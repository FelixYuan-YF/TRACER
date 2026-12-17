"""Benchmark reports keep their Git fields even outside a checkout."""
import subprocess

import pytest

from tools.benchmark_end_to_end import git_metadata


UNKNOWN = dict(git_commit=None, git_dirty=None)


def test_archive_does_not_probe_parent_repository(tmp_path, monkeypatch):
    (tmp_path / '.git').mkdir()
    archive = tmp_path / 'TRACER-main'
    archive.mkdir()
    monkeypatch.setattr(subprocess, 'check_output', lambda *a, **kw: pytest.fail('Unexpected Git lookup'))
    assert git_metadata(archive) == UNKNOWN


@pytest.mark.parametrize('missing_git', [True, False])
def test_missing_git_or_invalid_checkout_is_quiet(tmp_path, monkeypatch, capfd, missing_git):
    (tmp_path / '.git').mkdir()
    if missing_git:
        monkeypatch.setenv('PATH', '')
    assert git_metadata(tmp_path) == UNKNOWN
    assert capfd.readouterr().err == ''


@pytest.mark.parametrize('status,dirty', [(b'', False), (b' M benchmark.py\n', True)])
def test_checkout_reports_commit_and_status(tmp_path, monkeypatch, status, dirty):
    (tmp_path / '.git').write_text('gitdir: ../repo/.git/worktrees/tracer\n')

    def git(command, *, cwd, stderr):
        assert cwd == tmp_path
        assert stderr == subprocess.DEVNULL
        if command[-2:] == ['rev-parse', 'HEAD']:
            return b'a' * 40 + b'\n'
        assert command[-2:] == ['status', '--porcelain']
        return status

    monkeypatch.setattr(subprocess, 'check_output', git)
    assert git_metadata(tmp_path) == dict(git_commit='a' * 40, git_dirty=dirty)
