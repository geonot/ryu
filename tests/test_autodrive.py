"""Tests for auto-driver mode (Driver<->Worker loop)."""

from __future__ import annotations

from typing import Any

from ryu_ai.autodrive import AutoDriver, DriveResult, run_auto_drive
from tests.conftest import FakeBackend


def _text(s: str) -> dict[str, Any]:
    return {"content": [{"type": "text", "text": s}], "stop_reason": "end_turn"}


def test_driver_achieves_goal_first_round():
    # Driver immediately declares success; loop ends after one driver turn,
    # no worker turn needed.
    backend = FakeBackend([_text("Looks done. [[GOAL ACHIEVED]] all set")])
    drv = AutoDriver(backend, max_rounds=5)
    res = drv.run("make it so")
    assert isinstance(res, DriveResult)
    assert res.status == "achieved"
    assert res.succeeded
    assert res.rounds == 1
    # Exactly one (driver) turn recorded.
    assert [t.speaker for t in res.transcript] == ["driver"]


def test_driver_worker_alternation_until_success():
    # round1: driver directs, worker responds
    # round2: driver acknowledges + declares success
    backend = FakeBackend([
        _text("Driver: please compute 2+2"),       # driver r1
        _text("Worker: the answer is 4"),           # worker r1
        _text("Great. [[GOAL ACHIEVED]] result=4"),  # driver r2
    ])
    drv = AutoDriver(backend, max_rounds=5)
    res = drv.run("compute 2+2")
    assert res.status == "achieved"
    assert res.rounds == 2
    speakers = [t.speaker for t in res.transcript]
    assert speakers == ["driver", "worker", "driver"]


def test_unreachable_terminates():
    backend = FakeBackend([_text("Cannot do this. [[GOAL UNREACHABLE]] missing deps")])
    drv = AutoDriver(backend, max_rounds=5)
    res = drv.run("impossible")
    assert res.status == "unreachable"
    assert not res.succeeded


def test_max_rounds_cap():
    # Driver never declares success; loop must stop at max_rounds.
    # Provide plenty of generic responses; FakeBackend also auto-fills.
    backend = FakeBackend([_text("keep going") for _ in range(20)])
    drv = AutoDriver(backend, max_rounds=3)
    res = drv.run("loop forever")
    assert res.status == "max_rounds"
    assert res.rounds == 3
    # 3 driver + 3 worker turns
    assert len(res.transcript) == 6


def test_worker_agent_path_used_when_provided():
    # When a worker_agent is supplied, the backend is only used for driver turns.
    class _Worker:
        def __init__(self):
            self.calls: list[str] = []

        def run_worker_turn(self, directive: str) -> str:
            self.calls.append(directive)
            return f"did: {directive}"

    worker = _Worker()
    backend = FakeBackend([
        _text("directive one"),                  # driver r1
        _text("done [[GOAL ACHIEVED]]"),          # driver r2
    ])
    drv = AutoDriver(backend, worker_agent=worker, max_rounds=5)
    res = drv.run("goal")
    assert res.status == "achieved"
    assert worker.calls == ["directive one"]
    # worker turn text came from the worker agent, not the backend
    worker_turns = [t for t in res.transcript if t.speaker == "worker"]
    assert worker_turns[0].text == "did: directive one"


def test_worker_agent_error_is_contained():
    class _Boom:
        def run_worker_turn(self, directive: str) -> str:
            raise RuntimeError("kaboom")

    backend = FakeBackend([
        _text("directive"),                       # driver r1
        _text("ok [[GOAL ACHIEVED]]"),            # driver r2
    ])
    drv = AutoDriver(backend, worker_agent=_Boom(), max_rounds=5)
    res = drv.run("goal")
    assert res.status == "achieved"
    worker_turns = [t for t in res.transcript if t.speaker == "worker"]
    assert "worker error" in worker_turns[0].text


def test_on_turn_callback_invoked():
    seen = []
    backend = FakeBackend([
        _text("directive"),
        _text("worker reply"),
        _text("ok [[GOAL ACHIEVED]]"),
    ])
    drv = AutoDriver(backend, max_rounds=5, on_turn=seen.append)
    drv.run("goal")
    assert [t.speaker for t in seen] == ["driver", "worker", "driver"]


def test_render_and_transcript_persist(tmp_path):
    backend = FakeBackend([_text("[[GOAL ACHIEVED]] trivially")])

    class _FakeRyu:
        api = backend
        _record_cost = staticmethod(lambda resp: None)

    out = tmp_path / "sub" / "t.md"
    res = run_auto_drive(_FakeRyu(), "g", max_rounds=2, use_tools=False, transcript_path=out)
    assert res.succeeded
    assert out.exists()
    txt = out.read_text()
    assert "Auto-drive transcript" in txt
    assert "GOAL ACHIEVED" in txt


def test_custom_driver_system_prompt_is_used():
    # The driver_system passed to AutoDriver must be forwarded to the backend
    # as the system prompt on driver turns.
    backend = FakeBackend([_text("[[GOAL ACHIEVED]] ok")])
    custom = "CUSTOM-DRIVER-PROMPT-SENTINEL"
    drv = AutoDriver(backend, max_rounds=2, driver_system=custom)
    drv.run("g")
    # First (and only) call is a driver turn.
    assert backend.calls[0]["system"] == custom


def test_run_auto_drive_uses_config_templates(tmp_path):
    backend = FakeBackend([_text("[[GOAL ACHIEVED]] done")])

    class _Cfg:
        driver_prompt_template = "CFG-DRIVER-TEMPLATE"
        worker_prompt_template = "CFG-WORKER-TEMPLATE"

    class _FakeRyu:
        api = backend
        config = _Cfg()
        _record_cost = staticmethod(lambda resp: None)

    run_auto_drive(_FakeRyu(), "g", max_rounds=2, use_tools=False)
    assert backend.calls[0]["system"] == "CFG-DRIVER-TEMPLATE"


def test_sentinel_matched_case_insensitively():
    backend = FakeBackend([_text("done [[ goal achieved ]] yep")])
    drv = AutoDriver(backend, max_rounds=2)
    res = drv.run("g")
    assert res.status == "achieved"
