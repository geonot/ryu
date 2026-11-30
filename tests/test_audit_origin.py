"""Audit ``origin`` must say whether a pytest test is running, not whether pytest was imported.

Task 57: the eval guard run by finish/task_complete imports pytest into the live
process (evalcli.py:46). From the first ``finish`` at 22:09:56 every live call in
session 20261130T215520Z was tagged ``test``, including the 71 task_complete
calls for task 56, which made them look guard-driven when they were not.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from ryu_ai.evalcli import run_evals
from ryu_ai.tools import ToolExecutor

REPO = Path(__file__).resolve().parent.parent


def test_origin_is_live_when_pytest_is_imported_but_no_test_runs(monkeypatch):
    assert "pytest" in sys.modules
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    assert ToolExecutor._audit_origin() == "live"


def test_origin_is_test_inside_a_test():
    assert ToolExecutor._audit_origin() == "test"


def _task_complete_count(log: Path) -> int:
    if not log.exists():
        return 0
    n = 0
    for line in log.read_text(errors="replace").splitlines():
        try:
            n += json.loads(line).get("tool") == "task_complete"
        except ValueError:
            continue
    return n


@pytest.mark.skipif(not (REPO / "tests" / "eval").is_dir(), reason="needs the repo checkout")
def test_eval_guard_does_not_touch_the_live_repo():
    """The guard task_complete runs must not append to this repo's audit log or bump VERSION."""
    log = REPO / ".ryu" / "audit.log"
    version = (REPO / "VERSION").read_text()
    before = _task_complete_count(log)
    rc, out = run_evals()
    assert rc == 0, out[-2000:]
    assert _task_complete_count(log) == before
    assert (REPO / "VERSION").read_text() == version
