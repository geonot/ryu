"""Opt-in critic pass before finish/task_complete commits."""

from __future__ import annotations

import subprocess
from pathlib import Path
from types import SimpleNamespace

from ryu_ai.tools import ToolExecutor


def _repo(tmp_path: Path) -> Path:
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    subprocess.run(
        ["git", "-c", "user.email=a@b", "-c", "user.name=t", "commit", "-q", "--allow-empty", "-m", "0"],
        cwd=tmp_path,
        check=True,
    )
    (tmp_path / "new.py").write_text("".join(f"x{i} = {i}\n" for i in range(10)))
    return tmp_path


class _Orch:
    def __init__(self, report: str):
        self.report = report
        self.calls: list[dict] = []

    def handle_tool(self, name, inp, caller_id=None):
        self.calls.append({"tool": name, **inp})
        return self.report


def _te(report: str, **cfg) -> tuple[ToolExecutor, _Orch]:
    orch = _Orch(report)
    config = SimpleNamespace(verify_before_commit=True, verify_min_diff_lines=5, verify_model="", **cfg)
    te = ToolExecutor.__new__(ToolExecutor)
    te.agent = SimpleNamespace(config=config, orchestrator=orch)
    return te, orch


def test_block_holds_commit_once_and_reaches_result(tmp_path):
    repo = _repo(tmp_path)
    te, orch = _te("new.py:3 wrong constant\nVERDICT: BLOCK")
    out = te._verify_diff(repo, "add constants")
    assert out and "Commit held" in out and "new.py:3 wrong constant" in out
    call = orch.calls[0]
    assert call["tool"] == "agent_create" and call["template"] == "code-reviewer"
    assert "add constants" in call["task"] and "+x3 = 3" in call["task"]
    assert te._verify_diff(repo, "add constants") is None
    assert len(orch.calls) == 1


def test_ok_verdict_small_diff_and_flag_off_all_proceed(tmp_path):
    repo = _repo(tmp_path)
    te, _ = _te("looks fine\nVERDICT: OK")
    assert te._verify_diff(repo, "r") is None
    te, orch = _te("VERDICT: BLOCK")
    te.agent.config.verify_min_diff_lines = 500
    assert te._verify_diff(repo, "r") is None and not orch.calls
    te.agent.config.verify_min_diff_lines = 5
    te.agent.config.verify_before_commit = False
    assert te._verify_diff(repo, "r") is None and not orch.calls


def test_verify_model_is_passed_to_critic(tmp_path):
    repo = _repo(tmp_path)
    te, orch = _te("VERDICT: OK")
    te.agent.config.verify_model = "haiku"
    te._verify_diff(repo, "r")
    assert orch.calls[0]["model"] == "haiku"
