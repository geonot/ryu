"""Tests for the shared tool-result classifier (core.interpret_tool_result).

This is the single source of truth used by BOTH the CLI loop and the TUI
loop, so its correctness directly prevents divergence between the two.
"""

from __future__ import annotations

import pytest

from ryu_ai.core import ToolAction, interpret_tool_result


@pytest.mark.parametrize(
    "raw,action,payload",
    [
        ("__CLEAR_CONTEXT__", ToolAction.CLEAR_CONTEXT, ""),
        ("__FOCUS_TASK__:focus body", ToolAction.FOCUS_TASK, "focus body"),
        ("__FINISH__:done summary", ToolAction.FINISH, "done summary"),
        ("__TASK_DONE__:task 3 done", ToolAction.TASK_DONE, "task 3 done"),
        ("__COMPACT__:summary text", ToolAction.COMPACT, "summary text"),
        ("__RELOAD__", ToolAction.RELOAD, ""),
        ("__ROLLBACK__:v140", ToolAction.ROLLBACK, "v140"),
    ],
)
def test_sentinels_classified(raw, action, payload):
    sig = interpret_tool_result(raw)
    assert sig.action is action
    assert sig.payload == payload
    assert sig.raw == raw


def test_normal_result_is_normal():
    sig = interpret_tool_result("ordinary tool output")
    assert sig.action is ToolAction.NORMAL
    assert sig.is_normal
    assert sig.payload == "ordinary tool output"


def test_payload_with_colons_preserved():
    sig = interpret_tool_result("__FINISH__:a: b: c")
    assert sig.action is ToolAction.FINISH
    assert sig.payload == "a: b: c"


def test_empty_payload():
    sig = interpret_tool_result("__COMPACT__:")
    assert sig.action is ToolAction.COMPACT
    assert sig.payload == ""


def test_bare_sentinel_requires_exact_match():
    # A string that merely starts with the bare sentinel text but has more
    # content is NOT a clear-context signal.
    sig = interpret_tool_result("__CLEAR_CONTEXT__ but with trailing text")
    assert sig.action is ToolAction.NORMAL


def test_non_string_is_normal():
    sig = interpret_tool_result(None)  # type: ignore[arg-type]
    assert sig.action is ToolAction.NORMAL
