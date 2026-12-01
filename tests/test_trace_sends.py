"""Every backend send lands in the trace as exactly one api_call or api_error.

One success and one failure test per send site, plus the reconciliation that
fleet_stats and the trace agree on what a subagent turn cost.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from ryu_ai.agents import AgentOrchestrator
from ryu_ai.autodrive import AutoDriver
from ryu_ai.fleet_stats import FleetStats
from ryu_ai.trace import traced_send
from tests.conftest import FakeBackend

TOOLS_JSON = Path(__file__).resolve().parent.parent / "ryu_ai" / "tools.json"


class Rec:
    def __init__(self) -> None:
        self.events: list[dict[str, Any]] = []

    def emit(self, kind: str, **fields: Any) -> None:
        self.events.append({"kind": kind, **fields})

    def of(self, kind: str) -> list[dict[str, Any]]:
        return [e for e in self.events if e["kind"] == kind]


class Boom(Exception):
    status_code = 503


class BoomBackend(FakeBackend):
    def send_message(self, *a, **k):
        raise Boom("503 overloaded")


def _resp(text: str = "ok", cost: float = 0.0, **usage: int) -> dict[str, Any]:
    return {
        "content": [{"type": "text", "text": text}],
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 100, "output_tokens": 5, **usage},
        "cost": {"total_cost": cost},
    }


def _one(rec: Rec, kind: str, source: str) -> dict[str, Any]:
    hits = [e for e in rec.of(kind) if e.get("source") == source]
    assert len(hits) == 1, rec.events
    return hits[0]


# -- helper ----------------------------------------------------------------


def test_traced_send_success_and_error():
    rec = Rec()
    out = traced_send(rec, "x", lambda m: _resp(cost=0.5, cache_read_input_tokens=40), [1])
    assert out["cost"]["total_cost"] == 0.5
    ev = _one(rec, "api_call", "x")
    assert ev["cost"] == 0.5 and ev["cache_read_tokens"] == 40 and ev["input_tokens"] == 100

    def bad():
        raise Boom("503 overloaded")

    with pytest.raises(Boom):
        traced_send(rec, "y", bad, config=SimpleNamespace(backend="b", model="m"))
    err = _one(rec, "api_error", "y")
    assert err["status_code"] == 503 and err["transient"] is True
    assert (err["backend"], err["model"]) == ("b", "m")
    assert not rec.of("api_call")[1:]


def test_traced_send_without_tracer_is_passthrough():
    assert traced_send(None, "x", lambda: {"a": 1}) == {"a": 1}


# -- autodrive -------------------------------------------------------------


def test_autodrive_driver_and_worker_sends_traced():
    rec = Rec()
    backend = FakeBackend([_resp("do it", 0.1), _resp("done", 0.2), _resp("[[GOAL ACHIEVED]]", 0.3)])
    AutoDriver(backend, max_rounds=3, tracer=rec).run("g")
    sources = [e["source"] for e in rec.of("api_call")]
    assert sources == ["drive.driver", "drive.worker", "drive.driver"]
    assert [e["cost"] for e in rec.of("api_call")] == [0.1, 0.2, 0.3]


def test_autodrive_failed_send_traced():
    rec = Rec()
    with pytest.raises(Boom):
        AutoDriver(BoomBackend(), max_rounds=1, tracer=rec).run("g")
    _one(rec, "api_error", "drive.driver")
    assert not rec.of("api_call")


# -- subagent loop ---------------------------------------------------------


def _leader(api, rec: Rec, stats: FleetStats | None = None):
    return SimpleNamespace(
        api=api,
        config=SimpleNamespace(tools=json.loads(TOOLS_JSON.read_text())),
        tool_executor=SimpleNamespace(exec_tool=lambda tu: "ran"),
        tracer=rec,
        fleet_stats=stats or FleetStats(),
    )


def _dispatch(orch: AgentOrchestrator) -> str:
    orch.handle_tool("agent_create", {"name": "w", "system_prompt": "x"})
    return orch.handle_tool("agent_dispatch", {"dispatches": [{"agent_id": "a1", "task": "t"}]})


def test_subagent_send_traced_and_reconciles_with_fleet_stats(chdir_tmp):
    rec, stats = Rec(), FleetStats()
    tool_turn = {
        "content": [{"type": "tool_use", "id": "t1", "name": "bash", "input": {"command": "ls"}}],
        "stop_reason": "tool_use",
        "usage": {"input_tokens": 50, "output_tokens": 3, "cache_read_input_tokens": 150},
        "cost": {"total_cost": 0.0125},
    }
    orch = AgentOrchestrator(_leader(FakeBackend([tool_turn, _resp("report", 0.0075)]), rec, stats))
    _dispatch(orch)
    calls = [e for e in rec.of("api_call") if e.get("source") == "agent:a1"]
    assert len(calls) == 2
    row = next(r for r in stats.snapshot() if r["key"] == "agent:a1")
    assert row["total_cost"] == pytest.approx(sum(e["cost"] for e in calls)) == pytest.approx(0.02)
    assert row["calls"] == len(calls)


def test_subagent_failed_send_traced(chdir_tmp):
    rec = Rec()
    out = _dispatch(AgentOrchestrator(_leader(BoomBackend(), rec)))
    assert "503" in out
    err = _one(rec, "api_error", "agent:a1")
    assert err["error_type"] == "Boom"


# -- RyuClient -------------------------------------------------------------


def test_client_chat_traced(monkeypatch):
    from ryu_ai.client import RyuClient

    rec = Rec()
    c = RyuClient(tracer=rec)
    c._backend = FakeBackend([_resp(cost=0.4)])
    c.chat("hi")
    assert _one(rec, "api_call", "client")["cost"] == 0.4

    c._backend = BoomBackend()
    with pytest.raises(Boom):
        c.chat("again")
    _one(rec, "api_error", "client")


# -- core one-shot callers -------------------------------------------------


@pytest.fixture
def core_ryu(base_config, monkeypatch, chdir_tmp):
    from ryu_ai.core import Ryu

    from .eval.conftest import make_eval_ryu

    monkeypatch.setattr(Ryu, "_build_system_blocks", lambda self: "SYSTEM")
    base_config.data_root = chdir_tmp / ".ryu"

    def make(api):
        r = make_eval_ryu(base_config, [])
        r.api = api
        r.tracer = Rec()
        return r

    return make


def test_ensemble_sends_traced(core_ryu, monkeypatch):
    import ryu_ai.core as core

    r = core_ryu(FakeBackend())
    monkeypatch.setattr(core, "create_backend", lambda cfg: FakeBackend([_resp(cost=0.1)]))
    r._cmd_ensemble("--models a,b hi")
    assert sorted(e["source"] for e in r.tracer.of("api_call")) == ["compare", "compare"]

    monkeypatch.setattr(core, "create_backend", lambda cfg: BoomBackend())
    r._cmd_ensemble("--models a hi")
    _one(r.tracer, "api_error", "compare")


def test_init_send_traced(core_ryu):
    r = core_ryu(FakeBackend([_resp('{"domain": "x", "system_prompt": "p", "tasks": []}', 0.2)]))
    r._cmd_init("--force --no-tasks")
    assert _one(r.tracer, "api_call", "init")["cost"] == 0.2

    r = core_ryu(BoomBackend())
    r._cmd_init("--force --no-tasks")
    _one(r.tracer, "api_error", "init")


def test_set_system_send_traced(core_ryu):
    r = core_ryu(FakeBackend([_resp("PROMPT", 0.3)]))
    r._generate_custom_system_prompt("d", "t", "writing")
    assert _one(r.tracer, "api_call", "set_system")["cost"] == 0.3

    r = core_ryu(BoomBackend())
    assert "Error" in r._generate_custom_system_prompt("d", "t", "writing")
    _one(r.tracer, "api_error", "set_system")


def test_crashover_send_traced(core_ryu, monkeypatch):
    from ryu_ai.core import Ryu

    seen: list[object] = []

    def _ctx(self, messages=None):
        seen.append(messages)
        return "ctx"

    monkeypatch.setattr(Ryu, "_build_crashover_context", _ctx)
    r = core_ryu(FakeBackend([_resp("summary", 0.05)]))
    try:
        r.request_crashover()
    except Exception:
        pass
    assert _one(r.tracer, "api_call", "crashover")["cost"] == 0.05
    assert seen == [None], "request_crashover must take the no-argument branch"

    r = core_ryu(BoomBackend())
    r.request_crashover()
    _one(r.tracer, "api_error", "crashover")


def test_main_turn_emits_exactly_one_api_call(core_ryu):
    r = core_ryu(FakeBackend([_resp(cost=0.1)]))
    r.send_user_message("hi")
    calls = r.tracer.of("api_call")
    assert len(calls) == 1 and "source" not in calls[0]


# -- setup wizard ----------------------------------------------------------


def _wizard_home(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    (tmp_path / ".ryu").mkdir()
    (tmp_path / ".ryu" / "config.yml").write_text("backend: openrouter\nmodel: m\nopenrouter_api_key: sk-or\n")
    monkeypatch.chdir(tmp_path)


def _trace_kinds(tmp_path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for p in tmp_path.rglob("trace/*.jsonl") for ln in p.read_text().splitlines()]


@pytest.mark.parametrize("api,kind", [(FakeBackend([_resp()]), "api_call"), (BoomBackend(), "api_error")])
def test_setup_wizard_probe_traced(monkeypatch, tmp_path, api, kind):
    import ryu_ai.backends as backends
    from ryu_ai import setup_wizard as sw

    _wizard_home(monkeypatch, tmp_path)
    monkeypatch.setattr(backends, "create_backend", lambda cfg: api)
    sw.verify_config()
    recs = [r for r in _trace_kinds(tmp_path) if r.get("source") == "setup_wizard"]
    assert [r["kind"] for r in recs] == [kind]
