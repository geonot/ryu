"""Compaction path tests (Ryu._execute_compaction, core.py).

Hermetic: Ryu is assembled without __init__ (same pattern as
test_core_smoke) and ``send_user_message`` is stubbed with a recorder so no
backend round-trip happens.  What we prove:

  * a compaction writes BOTH artifacts into config.get_context_dir():
    - compaction_<TS>.txt  (the summary)
    - precompact_<TS>.json (full pre-compaction message history snapshot)
  * the message list is reset to the [COMPACTION CONTEXT] + ack pair and the
    loop is resumed via send_user_message('Compaction complete. Continue.')
  * the _compaction_active re-entrancy guard makes a nested compaction
    (triggered from within the post-compaction continue) a no-op
  * the summary is consolidated into durable memory via
    memory.capture(kind='summary')
"""

from __future__ import annotations

import json
from typing import Any

from ryu_ai.context import ContextManager
from ryu_ai.core import Ryu
from ryu_ai.sessions import SessionManager

from .conftest import FakeBackend


class _RecordingMemory:
    """Duck-typed MemoryStore stand-in that records capture() calls."""

    def __init__(self) -> None:
        self.captures: list[tuple[str, dict[str, Any]]] = []

    def capture(self, value: str, **kwargs: Any) -> str:
        self.captures.append((value, kwargs))
        return kwargs.get("key") or "k"


PRIOR_HISTORY = [
    {"role": "user", "content": [{"type": "text", "text": "original request"}]},
    {"role": "assistant", "content": [{"type": "text", "text": "long answer"}]},
]


def _make_ryu(base_config, tmp_path) -> Ryu:
    ryu = object.__new__(Ryu)  # skip __init__ (no config file, no live backend)
    ryu.config = base_config
    ryu.config.data_root = tmp_path / ".ryu"
    ryu.config.ensure_dirs()
    ryu.api = FakeBackend()
    ryu.session_cost = 0.0
    ryu.sessions = SessionManager(ContextManager(base_config, ryu.api))
    ryu.messages = [dict(m) for m in PRIOR_HISTORY]
    ryu.memory = _RecordingMemory()
    # Recorder in place of the real conversation loop.
    ryu._continue_calls = []
    ryu.send_user_message = lambda text: ryu._continue_calls.append(text)
    return ryu


def _context_files(ryu, pattern: str):
    return sorted(ryu.config.get_context_dir().glob(pattern))


def test_compaction_resets_messages_and_writes_both_files(base_config, tmp_path):
    ryu = _make_ryu(base_config, tmp_path)
    ryu._execute_compaction("THE SUMMARY of everything so far")

    # ── artifacts ──
    txt = _context_files(ryu, "compaction_*.txt")
    raw = _context_files(ryu, "precompact_*.json")
    assert len(txt) == 1, "exactly one compaction summary file"
    assert len(raw) == 1, "exactly one pre-compaction snapshot file"
    assert txt[0].read_text() == "THE SUMMARY of everything so far"
    # Snapshot is the FULL pre-compaction history, recoverable as JSON.
    assert json.loads(raw[0].read_text()) == PRIOR_HISTORY
    # Matching timestamps: the pair belongs to the same compaction event.
    assert txt[0].stem.split("_", 1)[1] == raw[0].stem.split("_", 1)[1]

    # ── message reset ──
    assert len(ryu.messages) == 2
    assert ryu.messages[0]["role"] == "user"
    first_text = ryu.messages[0]["content"][0]["text"]
    assert first_text.startswith("[COMPACTION CONTEXT]")
    assert "THE SUMMARY of everything so far" in first_text
    assert ryu.messages[1]["role"] == "assistant"
    assert "compaction context" in ryu.messages[1]["content"][0]["text"].lower()

    # ── continuation ──
    assert ryu._continue_calls == ["Compaction complete. Continue."]
    # Guard released once the compaction (incl. continuation) is finished.
    assert ryu._compaction_active is False


def test_reentrant_compaction_is_a_noop(base_config, tmp_path):
    """A compaction triggered from within the post-compaction continue must be
    swallowed by the _compaction_active guard — no second reset, no recursion."""
    ryu = _make_ryu(base_config, tmp_path)

    nested_returned = []

    def _continue_and_recompact(text: str) -> None:
        ryu._continue_calls.append(text)
        # Simulate the model immediately triggering compaction again while the
        # outer compaction is still on the stack.
        nested_returned.append(ryu._execute_compaction("NESTED summary"))

    ryu.send_user_message = _continue_and_recompact
    ryu._execute_compaction("OUTER summary")

    # Only the outer compaction ran: one continue call, guard did not recurse.
    assert ryu._continue_calls == ["Compaction complete. Continue."]
    assert nested_returned == [None]
    # No artifact from the nested attempt — every written summary is the outer one.
    for f in _context_files(ryu, "compaction_*.txt"):
        assert f.read_text() == "OUTER summary"
    assert len(_context_files(ryu, "compaction_*.txt")) == 1
    # Messages still reflect the OUTER compaction reset only.
    assert len(ryu.messages) == 2
    assert "OUTER summary" in ryu.messages[0]["content"][0]["text"]
    assert "NESTED" not in ryu.messages[0]["content"][0]["text"]
    # Guard is released afterwards, so a later legitimate compaction works.
    assert ryu._compaction_active is False
    ryu.send_user_message = lambda text: ryu._continue_calls.append(text)
    ryu._execute_compaction("SECOND summary")
    assert ryu._continue_calls[-1] == "Compaction complete. Continue."
    assert "SECOND summary" in ryu.messages[0]["content"][0]["text"]


def test_compaction_captures_summary_into_memory(base_config, tmp_path):
    ryu = _make_ryu(base_config, tmp_path)
    ryu._execute_compaction("summary worth remembering")

    assert len(ryu.memory.captures) == 1
    value, kwargs = ryu.memory.captures[0]
    assert value == "summary worth remembering"
    assert kwargs["kind"] == "summary"
    assert "compaction" in kwargs["tags"]
    assert kwargs["source"] == "compaction"
    assert kwargs["key"].startswith("compaction:")


def test_compaction_survives_memory_capture_failure(base_config, tmp_path):
    """memory.capture is best-effort — a raising store must not abort the
    compaction (the reset + continuation still happen)."""
    ryu = _make_ryu(base_config, tmp_path)

    class _Broken:
        def capture(self, *a, **kw):
            raise RuntimeError("store offline")

    ryu.memory = _Broken()
    ryu._execute_compaction("summary")
    assert ryu._continue_calls == ["Compaction complete. Continue."]
    assert len(ryu.messages) == 2
