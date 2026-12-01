"""One conversation, one turn loop (task 58).

Session 20261130T215527Z ran two main loops over one conversation from
23:19 to 23:33: dispatch_local check-and-claimed the busy slot, but
send_user_message and the TUI's _process_message did a bare busy.add(), so a
second start on a busy session ran instead of queueing.
"""

from __future__ import annotations

import asyncio
import contextvars
import threading
import time
from typing import Any

import pytest

from ryu_ai.backends import Backend
from ryu_ai.core import Ryu, StopReason

from .eval.conftest import make_eval_ryu


class GatedBackend(Backend):
    """Holds the first call open until released; records every call's interval."""

    def __init__(self) -> None:
        self.entered = threading.Event()
        self.release = threading.Event()
        self.intervals: list[tuple[float, float]] = []
        self.prompts: list[str] = []

    def send_message(self, messages, system=None, tools_override=None):
        start = time.monotonic()
        self.prompts.append(str(messages[-1].get("content")))
        self.entered.set()
        self.release.wait(5)
        self.intervals.append((start, time.monotonic()))
        return {"content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn"}

    @property
    def backend_name(self) -> str:
        return "gated"


def _no_overlap(intervals: list[tuple[float, float]]) -> bool:
    ordered = sorted(intervals)
    return all(a[1] <= b[0] for a, b in zip(ordered, ordered[1:], strict=False))


@pytest.fixture
def gated_ryu(base_config, monkeypatch, chdir_tmp):
    monkeypatch.setattr(Ryu, "_build_system_blocks", lambda self: "SYSTEM")
    ryu = make_eval_ryu(base_config, [])
    api = GatedBackend()
    ryu.api = api
    ryu.context_mgr.backend = api
    return ryu, api


def test_second_send_on_a_busy_session_queues_instead_of_running(gated_ryu):
    ryu, api = gated_ryu
    out: dict[str, Any] = {}
    t = threading.Thread(
        target=contextvars.copy_context().run,
        args=(lambda: out.setdefault("first", ryu.send_user_message("first-go", quiet=True)),),
    )
    t.start()
    assert api.entered.wait(5)
    second = ryu.send_user_message("second-go", quiet=True)
    assert second.stop_reason is StopReason.BUSY and not second.ok
    assert len(api.intervals) == 0 and len(api.prompts) == 1, "the second start must not reach the backend"
    api.release.set()
    t.join(10)
    assert out["first"].stop_reason is StopReason.END_TURN
    # The queued text is answered by the owner's follow-up turn, never concurrently.
    assert _no_overlap(api.intervals), api.intervals
    users = [str(m.get("content")) for m in ryu.messages if m.get("role") == "user"]
    assert len(api.prompts) == 2 and "second-go" in users[-1], users
    assert str(ryu.sessions.active.id) not in ryu._busy_sessions


def test_bound_callers_still_check_and_claim(gated_ryu):
    """Being bound is not owning the claim (task 59): two bound sends, one loop."""
    ryu, api = gated_ryu
    sess = ryu.sessions.active
    out: dict[str, Any] = {}

    def bound_send(key: str, text: str) -> None:
        ryu.bind_turn(sess)
        out[key] = ryu.send_user_message(text, quiet=True)

    t = threading.Thread(target=contextvars.copy_context().run, args=(bound_send, "first", "first-go"))
    t.start()
    assert api.entered.wait(5)
    contextvars.copy_context().run(bound_send, "second", "second-go")
    assert out["second"].stop_reason is StopReason.BUSY
    assert len(api.prompts) == 1, "a bound second send started a second loop"
    api.release.set()
    t.join(10)
    assert _no_overlap(api.intervals), api.intervals
    assert str(sess.id) not in ryu._busy_sessions


def test_dispatched_turn_with_the_claim_held_runs_and_releases(gated_ryu):
    """claimed=True is honoured: the dispatched path must not refuse its own claim."""
    ryu, api = gated_ryu
    api.release.set()
    sess = ryu.sessions.active
    replies: list[str] = []
    assert ryu.claim_session(sess)
    ryu._run_dispatched_turn(sess, "dispatched-go", "peer", lambda body, stop="done", cost=None: replies.append(stop))
    # One reply, and it is the turn's own result: a refused claim would report "busy".
    assert len(api.prompts) == 1 and replies == ["end_turn"], (api.prompts, replies)
    assert str(sess.id) not in ryu._busy_sessions


def test_claimed_true_without_a_claim_is_refused(gated_ryu):
    ryu, api = gated_ryu
    with pytest.raises(RuntimeError, match="not claimed"):
        ryu.send_user_message("x", quiet=True, claimed=True)
    assert api.prompts == []


def test_claim_session_is_check_and_claim(gated_ryu):
    ryu, _ = gated_ryu
    sess = ryu.sessions.active
    assert ryu.claim_session(sess, "a")
    assert not ryu.claim_session(sess, "b")
    assert sess.__dict__["inbox"] == ["b"]


textual = pytest.importorskip("textual")


@pytest.fixture
def gated_app(gated_ryu, monkeypatch, chdir_tmp):
    import tui

    monkeypatch.setenv("HOME", str(chdir_tmp))
    monkeypatch.setattr(tui, "_SETTINGS_PATH", chdir_tmp / ".ryu" / "tui_settings.json")
    ryu, api = gated_ryu
    monkeypatch.setattr(tui, "Ryu", lambda *a, **k: ryu)
    return tui.RyuTUI(), ryu, api


def test_tui_second_turn_on_the_same_session_does_not_run(gated_app):
    app, ryu, api = gated_app
    sess = ryu.sessions.active

    async def main():
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            wa = app._process_message("alpha-go", session=sess)
            for _ in range(200):
                if api.entered.is_set():
                    break
                await asyncio.sleep(0.01)
            wb = app._process_message("again-go", session=sess)
            await wb.wait()
            assert len(api.prompts) == 1, "second turn on a busy conversation reached the backend"
            api.release.set()
            await wa.wait()
            for _ in range(200):
                if not app._processing:
                    break
                await asyncio.sleep(0.01)
            await pilot.pause()

    asyncio.run(main())
    assert _no_overlap(api.intervals), api.intervals
    users = [str(m.get("content")) for m in sess.messages if m.get("role") == "user"]
    assert len(api.prompts) == 2 and any("again-go" in u for u in users[1:]), users
    assert str(sess.id) not in ryu._busy_sessions
    assert app._active_turns == 0
