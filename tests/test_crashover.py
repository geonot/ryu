"""Crashover path tests (Ryu._build_crashover_context / request_crashover).

Same partial-construction style as tests/test_compaction.py: Ryu is assembled
without __init__, data_root points at tmp, and the backend is a scriptable
FakeBackend — so the crashover round-trip is exercised for real, offline.
"""

from __future__ import annotations

from ryu_ai.context import ContextManager
from ryu_ai.core import Ryu
from ryu_ai.sessions import SessionManager

from .conftest import FakeBackend


def _make_ryu(base_config, tmp_path, responses=None) -> Ryu:
    ryu = object.__new__(Ryu)  # skip __init__ (no config file, no live backend)
    ryu.config = base_config
    ryu.config.data_root = tmp_path / ".ryu"
    ryu.config.ensure_dirs()
    ryu.api = FakeBackend(responses)
    ryu.session_cost = 0.0
    ryu.sessions = SessionManager(ContextManager(base_config, ryu.api))
    ryu.messages = []
    return ryu


def _crashover_files(ryu):
    return sorted(ryu.config.get_context_dir().glob("crashover_*.txt"))


# ── _build_crashover_context ──────────────────────────────────────────────


def test_context_includes_last_assistant_text(base_config, tmp_path):
    ryu = _make_ryu(base_config, tmp_path)
    ryu.messages = [
        {"role": "assistant", "content": [{"type": "text", "text": "OLD answer"}]},
        {"role": "assistant", "content": [{"type": "text", "text": "FINAL answer"}]},
    ]
    out = ryu._build_crashover_context()
    assert "[Last assistant response]\nFINAL answer" in out
    # Only the LAST assistant text is included, not earlier ones.
    assert "OLD answer" not in out


def test_context_skips_tool_only_assistant_turns(base_config, tmp_path):
    """An assistant turn holding only a tool_use block has no text — the scan
    must continue backwards to the most recent turn that actually said
    something, and the tool_use payload itself must not leak into context."""
    ryu = _make_ryu(base_config, tmp_path)
    ryu.messages = [
        {"role": "assistant", "content": [{"type": "text", "text": "real words"}]},
        {"role": "assistant", "content": [
            {"type": "tool_use", "id": "t1", "name": "bash",
             "input": {"command": "secret-payload"}},
        ]},
    ]
    out = ryu._build_crashover_context()
    assert "[Last assistant response]\nreal words" in out
    assert "secret-payload" not in out
    # The tool NAME is allowed — but only in the executed-tools roster.
    assert "[Tools executed (1 total)]\nbash" in out


def test_context_collects_five_recent_users_chronologically(base_config, tmp_path):
    ryu = _make_ryu(base_config, tmp_path)
    for i in range(1, 8):  # u1..u7
        ryu.messages.append(
            {"role": "user", "content": [{"type": "text", "text": f"u{i}"}]}
        )
    out = ryu._build_crashover_context()
    section = out.split("[Recent user messages]\n", 1)[1]
    # Last 5 only, restored to chronological order.
    assert section.split("\n---\n") == ["u3", "u4", "u5", "u6", "u7"]
    assert "u1" not in out and "u2" not in out


def test_context_skips_tool_result_blocks(base_config, tmp_path):
    """User turns that are pure tool_result carriers contribute no text and
    their payloads never appear in the crashover context."""
    ryu = _make_ryu(base_config, tmp_path)
    ryu.messages = [
        {"role": "user", "content": [{"type": "text", "text": "please fix"}]},
        {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "t1", "content": "raw tool spew"},
        ]},
    ]
    out = ryu._build_crashover_context()
    assert "please fix" in out
    assert "raw tool spew" not in out
    assert "tool_result" not in out


def test_context_respects_200k_char_cap(base_config, tmp_path):
    ryu = _make_ryu(base_config, tmp_path)
    ryu.messages = [
        {"role": "assistant", "content": [{"type": "text", "text": "A" * 250_000}]},
    ]
    out = ryu._build_crashover_context()
    assert out.endswith("\n...(truncated)")
    assert len(out) == 200_000 + len("\n...(truncated)")


def test_context_empty_history_is_empty_string(base_config, tmp_path):
    ryu = _make_ryu(base_config, tmp_path)
    assert ryu._build_crashover_context() == ""


# ── request_crashover ─────────────────────────────────────────────────────


def test_crashover_writes_file_and_resets_messages(base_config, tmp_path):
    ryu = _make_ryu(
        base_config, tmp_path,
        responses=[{
            "content": [{"type": "text", "text": "distilled state"}],
            "stop_reason": "end_turn",
        }],
    )
    ryu.messages = [
        {"role": "user", "content": [{"type": "text", "text": "old request"}]},
        {"role": "assistant", "content": [{"type": "text", "text": "old answer"}]},
    ]
    ryu.request_crashover()

    # Artifact in the context dir, containing the model's summary.
    files = _crashover_files(ryu)
    assert len(files) == 1
    assert "distilled state" in files[0].read_text()

    # Exactly one backend call, framed as the 3-message crashover exchange.
    assert len(ryu.api.calls) == 1
    sent = ryu.api.calls[0]["messages"]
    assert [m["role"] for m in sent] == ["user", "assistant", "user"]

    # Messages reset: sanitized last message + [CRASHOVER_SUMMARY].
    assert len(ryu.messages) == 2
    assert ryu.messages[0] == {
        "role": "assistant", "content": [{"type": "text", "text": "old answer"}]
    }
    final = ryu.messages[1]
    assert final["role"] == "user"
    assert final["content"][0]["text"].startswith("[CRASHOVER_SUMMARY]\n")
    assert "distilled state" in final["content"][0]["text"]


def test_crashover_sanitizes_tool_blocks_from_preserved_message(base_config, tmp_path):
    """The preserved last message must have tool_use/tool_result blocks
    stripped (an unpaired block would 400 on the next API call), and a turn
    reduced to NOTHING by stripping is skipped in favor of an earlier one."""
    ryu = _make_ryu(
        base_config, tmp_path,
        responses=[{
            "content": [{"type": "text", "text": "sum"}],
            "stop_reason": "end_turn",
        }],
    )
    ryu.messages = [
        {"role": "assistant", "content": [
            {"type": "text", "text": "kept text"},
            {"type": "tool_use", "id": "t9", "name": "bash", "input": {"command": "x"}},
        ]},
        # Last message is tool_result-only -> empties on sanitize -> skipped.
        {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "t9", "content": "output"},
        ]},
    ]
    ryu.request_crashover()

    assert len(ryu.messages) == 2
    preserved = ryu.messages[0]
    assert preserved["role"] == "assistant"
    assert preserved["content"] == [{"type": "text", "text": "kept text"}]
    types = {b["type"] for b in preserved["content"]}
    assert "tool_use" not in types and "tool_result" not in types


def test_crashover_empty_summary_leaves_everything_intact(base_config, tmp_path):
    before = [
        {"role": "user", "content": [{"type": "text", "text": "still here"}]},
        {"role": "assistant", "content": [{"type": "text", "text": "me too"}]},
    ]
    ryu = _make_ryu(
        base_config, tmp_path,
        responses=[{"content": [], "stop_reason": "end_turn"}],
    )
    ryu.messages = [dict(m) for m in before]
    ryu.request_crashover()

    assert ryu.messages == before, "history must survive a no-summary crashover"
    assert _crashover_files(ryu) == [], "no artifact for an empty summary"


def test_crashover_whitespace_only_summary_is_treated_as_empty(base_config, tmp_path):
    ryu = _make_ryu(
        base_config, tmp_path,
        responses=[{
            "content": [{"type": "text", "text": "   \n  "}],
            "stop_reason": "end_turn",
        }],
    )
    before = [{"role": "user", "content": [{"type": "text", "text": "x"}]}]
    ryu.messages = [dict(m) for m in before]
    ryu.request_crashover()
    assert ryu.messages == before
    assert _crashover_files(ryu) == []


def test_crashover_api_error_leaves_everything_intact(base_config, tmp_path):
    class _ExplodingBackend(FakeBackend):
        def send_message(self, *a, **kw):
            raise RuntimeError("backend down")

    ryu = _make_ryu(base_config, tmp_path)
    ryu.api = _ExplodingBackend()
    ryu.sessions = SessionManager(ContextManager(base_config, ryu.api))
    before = [{"role": "user", "content": [{"type": "text", "text": "x"}]}]
    ryu.messages = [dict(m) for m in before]
    ryu.request_crashover()  # must not raise
    assert ryu.messages == before
    assert _crashover_files(ryu) == []
