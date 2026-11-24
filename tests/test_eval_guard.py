"""The self-modification gate must fail CLOSED.

Every caller of ``_run_eval_guard`` is gated on the agent working inside the
ryu repo itself, where ``tests/eval`` is guaranteed to be present. So a
"skipped" result there means the guard could not run — not that it was not
applicable — and returning "" (pass) made the gate a silent no-op exactly when
it was load-bearing: missing pytest, or an import the self-edit just broke.
"""

from __future__ import annotations

import pytest

from ryu_ai import evalcli
from ryu_ai.tools import ToolExecutor


def test_pass_through_when_suite_runs(monkeypatch):
    monkeypatch.setattr(evalcli, "run_evals", lambda *a, **k: (0, "7 passed"))
    monkeypatch.delenv("RYU_ALLOW_UNGATED_SELF_EDIT", raising=False)
    assert ToolExecutor._run_eval_guard() == ""


def test_failure_aborts(monkeypatch):
    monkeypatch.setattr(evalcli, "run_evals", lambda *a, **k: (1, "1 failed"))
    out = ToolExecutor._run_eval_guard()
    assert "ryu-eval failed" in out


def test_skipped_suite_aborts(monkeypatch):
    monkeypatch.delenv("RYU_ALLOW_UNGATED_SELF_EDIT", raising=False)
    monkeypatch.setattr(evalcli, "run_evals", lambda *a, **k: (0, "ryu-eval: pytest not installed — skipped"))
    out = ToolExecutor._run_eval_guard()
    assert "did not run" in out
    assert "RYU_ALLOW_UNGATED_SELF_EDIT=1" in out


def test_explicit_override_permits_ungated_edit(monkeypatch):
    monkeypatch.setenv("RYU_ALLOW_UNGATED_SELF_EDIT", "1")
    monkeypatch.setattr(evalcli, "run_evals", lambda *a, **k: (0, "ryu-eval: pytest not installed — skipped"))
    assert ToolExecutor._run_eval_guard() == ""


def test_guard_error_aborts(monkeypatch):
    monkeypatch.delenv("RYU_ALLOW_UNGATED_SELF_EDIT", raising=False)

    def _boom(*a, **k):
        raise RuntimeError("import machinery broke")

    monkeypatch.setattr(evalcli, "run_evals", _boom)
    out = ToolExecutor._run_eval_guard()
    assert "could not run" in out
    assert "import machinery broke" in out


@pytest.mark.parametrize("rc", [2, 5])
def test_any_nonzero_rc_aborts(monkeypatch, rc):
    monkeypatch.setattr(evalcli, "run_evals", lambda *a, **k: (rc, "collected 0 items"))
    assert "ryu-eval failed" in ToolExecutor._run_eval_guard()
