"""bench/harness_ab.py must refuse to share or corrupt an out dir and must enforce --timeout.

No test here calls a model: the guards fire before the dataset is loaded, and the
timeout test drives a fake ``ryu-cli`` on PATH.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

BENCH = Path(__file__).resolve().parent.parent / "bench"
sys.path.insert(0, str(BENCH))

import harness_ab  # noqa: E402
import swebench_run  # noqa: E402


def _run_ab(out: Path, run_id: str = "r") -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(BENCH / "harness_ab.py"), "--arm", "max", "--out", str(out), "--run-id", run_id],
        capture_output=True,
        text=True,
        timeout=60,
    )


def test_second_process_on_same_out_dir_is_refused(tmp_path):
    outdir = tmp_path / "r"
    outdir.mkdir()
    runs = outdir / "runs.jsonl"
    runs.write_text('{"arm": "max", "rep": 0}\n')
    before = runs.read_bytes()
    fd = harness_ab.lock_outdir(outdir)
    try:
        proc = _run_ab(tmp_path)
    finally:
        os.close(fd)
    assert proc.returncode != 0
    assert f"pid {os.getpid()}" in proc.stderr
    assert runs.read_bytes() == before


def test_lock_is_released_when_holder_closes(tmp_path):
    fd = harness_ab.lock_outdir(tmp_path)
    with pytest.raises(harness_ab.OutDirBusy):
        harness_ab.lock_outdir(tmp_path)
    os.close(fd)
    os.close(harness_ab.lock_outdir(tmp_path))


def test_corrupt_runs_jsonl_is_refused(tmp_path):
    outdir = tmp_path / "r"
    outdir.mkdir()
    runs = outdir / "runs.jsonl"
    runs.write_text('{"arm": "max"}\n{"arm": "min", "rep": {"arm": "max"}\n{"arm": "max"}\n{"arm": "mi')
    before = runs.read_bytes()
    proc = _run_ab(tmp_path)
    assert proc.returncode != 0
    assert "lines [2, 4]" in proc.stderr
    assert runs.read_bytes() == before


def test_existing_predictions_are_not_overwritten(tmp_path):
    outdir = tmp_path / "r"
    outdir.mkdir()
    (outdir / "predictions.max.jsonl").write_text("{}")
    proc = _run_ab(tmp_path)
    assert proc.returncode != 0 and "new --run-id" in proc.stderr


def test_append_record_writes_whole_lines(tmp_path):
    path = tmp_path / "runs.jsonl"
    path.write_text('{"a": 1}\n')
    fd = os.open(path, os.O_WRONLY | os.O_APPEND)
    harness_ab.append_record(fd, {"b": 2})
    os.close(fd)
    assert path.read_text() == '{"a": 1}\n{"b": 2}\n'
    assert harness_ab.bad_jsonl_lines(path) == []


def test_slow_instance_is_cut_at_timeout(tmp_path, monkeypatch):
    """A grandchild holding the pipes must not stretch the budget (400s ran 1253s)."""
    bindir = tmp_path / "bin"
    bindir.mkdir()
    fake = bindir / "ryu-cli"
    fake.write_text("#!/bin/sh\nsleep 60 &\nsleep 60\n")
    fake.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bindir}{os.pathsep}{os.environ['PATH']}")
    work = tmp_path / "work"
    work.mkdir()

    def slow_setup(inst, root, cache):
        time.sleep(1)
        return work

    monkeypatch.setattr(swebench_run, "prepare_repo", slow_setup)
    inst = {"instance_id": "x__y-1", "repo": "x/y", "problem_statement": "p"}
    t0 = time.time()
    res, _ = swebench_run.run_instance(inst, tmp_path, tmp_path, 3, [])
    elapsed = time.time() - t0
    assert res.timed_out and res.stop_reason == "wall_timeout"
    assert elapsed < 8, elapsed
