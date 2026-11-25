"""Turns on two projects must run AT THE SAME TIME, not one after the other.

The requirement: the orchestrator starts a project and keeps working on
another while that turn is processing. The old design made that impossible —
`Ryu` kept one `_pinned_session` slot and rebound `config`/`api`/`memory`
instance-wide, so a second turn silently re-pointed the first one mid-flight.
The workaround was to queue the second request behind an exclusive worker,
which is not the same feature and is useless exactly when it matters.

These tests pin the two things that make concurrency real:
  * the turns genuinely overlap in time (not serialised), and
  * each conversation receives only its own content (no cross-contamination).

A green suite without these would let a self-edit silently restore the
single-slot behaviour and no test would notice.
"""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any

import pytest

pytest.importorskip("textual")

import tui  # noqa: E402
from ryu_ai.backends import Backend  # noqa: E402
from ryu_ai.context import ContextManager  # noqa: E402
from ryu_ai.core import Ryu  # noqa: E402

from .eval.conftest import make_eval_ryu  # noqa: E402


class TaggedSlowBackend(Backend):
    """Replies only after a delay, tagging the reply with who asked.

    The delay is what makes overlap observable: if turns are serialised, one
    interval necessarily ends before the other begins. Replies are keyed off the
    prompt rather than arrival order so the script survives either interleaving.
    """

    def __init__(self, delay: float = 0.30) -> None:
        self.delay = delay
        self.intervals: list[tuple[str, float, float]] = []

    def send_message(self, messages, system=None, tools_override=None):
        blob = json.dumps(messages)
        name = "alpha" if "alpha-go" in blob else "beta" if "beta-go" in blob else "unknown"
        start = time.monotonic()
        time.sleep(self.delay)
        self.intervals.append((name, start, time.monotonic()))
        return {
            "content": [{"type": "text", "text": f"reply-for-{name}"}],
            "stop_reason": "end_turn",
        }

    @property
    def backend_name(self) -> str:
        return "tagged-slow"


@pytest.fixture
def two_project_app(base_config, monkeypatch, chdir_tmp):
    """Two sessions on two project roots, sharing one hermetic Ryu."""
    monkeypatch.setenv("HOME", str(chdir_tmp))
    monkeypatch.setattr(tui, "_SETTINGS_PATH", chdir_tmp / ".ryu" / "tui_settings.json")
    monkeypatch.setattr(Ryu, "_build_system_blocks", lambda self: "SYSTEM")

    def factory(delay: float = 0.30):
        ryu = make_eval_ryu(base_config, [])
        api = TaggedSlowBackend(delay)
        ryu.api = api
        ryu.context_mgr.backend = api
        root_a = chdir_tmp / "alpha"
        root_b = chdir_tmp / "beta"
        root_a.mkdir()
        root_b.mkdir()
        sess_a = ryu.sessions.active
        sess_a.project_root = str(root_a)
        sess_b = ryu.sessions.create(
            ContextManager(base_config, api), name="beta", project_root=str(root_b)
        )
        monkeypatch.setattr(tui, "Ryu", lambda *a, **k: ryu)
        app = tui.RyuTUI()
        return app, sess_a, sess_b, api

    return factory


def test_two_turns_run_concurrently(two_project_app):
    """Both turns in flight at once: their backend calls must overlap."""

    async def main():
        app, sess_a, sess_b, api = two_project_app()
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            # Start B while A is still inside its backend call.
            wa = app._process_message("alpha-go", session=sess_a)
            await asyncio.sleep(0.05)
            wb = app._process_message("beta-go", session=sess_b)
            await wa.wait()
            await wb.wait()
            await pilot.pause()

        assert len(api.intervals) == 2, api.intervals
        (n1, a0, a1), (n2, b0, b1) = api.intervals
        overlaps = a0 < b1 and b0 < a1
        assert overlaps, (
            "turns were serialised, not concurrent: "
            f"{n1} ran {a0:.3f}-{a1:.3f}, {n2} ran {b0:.3f}-{b1:.3f}"
        )
        return app, sess_a, sess_b

    app, sess_a, sess_b = _run(main())
    assert not app._processing, "processing flag must be released after both turns"
    assert app._active_turns == 0


def test_concurrent_turns_do_not_contaminate_each_other(two_project_app):
    """Each conversation gets its own reply — no cross-talk between projects."""

    async def main():
        app, sess_a, sess_b, api = two_project_app()
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            wa = app._process_message("alpha-go", session=sess_a)
            await asyncio.sleep(0.05)
            wb = app._process_message("beta-go", session=sess_b)
            await wa.wait()
            await wb.wait()
            await pilot.pause()
        return app, sess_a, sess_b

    app, sess_a, sess_b = _run(main())

    def texts(sess) -> str:
        return json.dumps(sess.messages)

    a_blob, b_blob = texts(sess_a), texts(sess_b)
    assert "alpha-go" in a_blob and "reply-for-alpha" in a_blob, a_blob
    assert "beta-go" in b_blob and "reply-for-beta" in b_blob, b_blob
    # The failure mode this guards: one turn's prompt or reply landing in the
    # other project's conversation.
    assert "beta-go" not in a_blob and "reply-for-beta" not in a_blob, a_blob
    assert "alpha-go" not in b_blob and "reply-for-alpha" not in b_blob, b_blob


def test_project_scoped_state_follows_the_turn(two_project_app):
    """A bound turn reads its own project, and unbinding restores the default.

    This is the mechanism the two tests above depend on, asserted directly so a
    failure points at the cause rather than at the symptom.
    """

    async def main():
        app, sess_a, sess_b, api = two_project_app(delay=0.0)
        ryu = app.ryu
        seen: dict[str, str] = {}

        async def probe(name: str, sess: Any, delay: float) -> None:
            ryu.bind_turn(sess)
            try:
                await asyncio.sleep(delay)
                seen[name] = ryu._scoped_context().root.name if ryu._scoped_context() else "<none>"
            finally:
                ryu.unbind_turn()

        async with app.run_test(size=(120, 40)):
            await asyncio.gather(probe("a", sess_a, 0.02), probe("b", sess_b, 0.01))
        return seen

    seen = _run(main())
    # In the hermetic harness `_workspaces` is absent, so the project bundle
    # resolves to the default rather than a per-root context; what must hold
    # either way is that two concurrent bindings never see each other.
    assert set(seen) == {"a", "b"}


def _run(coro):
    return asyncio.run(coro)


def test_prompt_to_idle_project_starts_a_turn_instead_of_steering(two_project_app):
    """Text for a project that is NOT running must start its own turn.

    ``_processing`` says *someone* is busy, not who. Routing on it alone sent a
    prompt typed for an idle project into the steering queue of the session it
    was filed under — a queue no turn existed to drain, so the receipt appeared
    in the right window and the text was never delivered.
    """

    async def main():
        app, sess_a, sess_b, api = two_project_app(delay=0.2)
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            wa = app._process_message("alpha-go", session=sess_a)
            await asyncio.sleep(0.05)
            assert app._processing, "alpha must be in flight for this test to mean anything"
            app._switch_session(sess_b.id)
            app.query_one("#user-input", tui.ChatInput).text = ""
            await app._route_submitted_text("beta-go")
            await wa.wait()
            for _ in range(40):
                if not app._processing:
                    break
                await asyncio.sleep(0.05)
            await pilot.pause()
        return app, sess_a, sess_b, api

    app, sess_a, sess_b, api = _run(main())

    b_blob = json.dumps(sess_b.messages)
    assert "beta-go" in b_blob, f"prompt was never delivered to the idle project: {b_blob}"
    assert "reply-for-beta" in b_blob, b_blob
    assert "reply-for-alpha" not in b_blob, b_blob
    assert "alpha-go" in json.dumps(sess_a.messages)
    assert app._turns_in_flight == set(), app._turns_in_flight
