"""Fleet cost/cache/latency panel: stats model, rendering, wiring, and the TUI pane."""

from __future__ import annotations

import asyncio
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ryu_ai.fleet_stats import AGENT, IDLE, MODEL, TOOL, FleetStats, phase_for_tool, render, usage_numbers


def _synthetic() -> FleetStats:
    s = FleetStats()
    s.record_call("0", label="ryu", cost=0.12, input_tokens=2_000, cache_read=48_000, duration_s=12.0)
    s.record_call("0", label="ryu", cost=0.08, input_tokens=1_000, cache_read=49_000, duration_s=40.0)
    s.record_call("2", label="webapp#2", cost=1.40, input_tokens=90_000, cache_read=10_000, duration_s=30.0)
    s.record_call("agent:a1", label="a1 tester", kind="agent", cost=0.01, input_tokens=500)
    return s


def test_snapshot_sorts_most_expensive_first_and_computes_hit():
    rows = _synthetic().snapshot()
    assert [r["key"] for r in rows] == ["2", "0", "agent:a1"]
    top = rows[0]
    assert top["prompt_tokens"] == 100_000
    assert top["hit_pct"] == pytest.approx(10.0)
    ryu = rows[1]
    assert ryu["total_cost"] == pytest.approx(0.20)
    assert ryu["hit_pct"] == pytest.approx(98.0)
    assert ryu["p95_latency"] == 40.0


def test_turn_cost_resets_when_a_new_turn_starts():
    s = _synthetic()
    s.set_phase("0", MODEL)
    s.record_call("0", cost=0.05, input_tokens=10)
    s.set_phase("0", IDLE)
    row = next(r for r in s.snapshot() if r["key"] == "0")
    assert row["turn_cost"] == pytest.approx(0.05)
    assert row["total_cost"] == pytest.approx(0.25)


def test_version_bumps_only_on_change():
    s = FleetStats()
    s.set_phase("0", TOOL, "bash")
    v = s.version
    s.set_phase("0", TOOL, "bash")
    assert s.version == v
    s.set_phase("0", IDLE)
    assert s.version == v + 1


def test_phase_for_tool_marks_agent_waits():
    assert phase_for_tool("agent_dispatch") == AGENT
    assert phase_for_tool("bash") == TOOL


def test_usage_numbers_normalises_openai_inclusive_prompt():
    resp = {"usage": {"input_tokens": 1000, "cache_read_tokens": 700, "cache_write_tokens": 100}, "cost": {"total_cost": 0.3}}
    assert usage_numbers(resp) == (200, 700, 100, 0.3)
    anth = {"usage": {"input_tokens": 50, "cache_read_input_tokens": 900}}
    assert usage_numbers(anth) == (50, 900, 0, 0.0)


def test_render_snapshot_from_synthetic_stats():
    s = _synthetic()
    s.set_phase("2", TOOL, "bash")
    rows = s.snapshot(now=time.monotonic())
    for r in rows:
        r["phase_s"] = 7.0 if r["phase"] != IDLE else 0.0
    pad = 60 - 5 - 3
    assert render(rows, 60) == [
        f"$ {'webapp#2'.ljust(pad)} $1.40",
        "  last $1.40 · hit 10% · 100k · p95 30s · tool bash 7s",
        f"· {'ryu'.ljust(pad)} $.200",
        "  last $.200 · hit 98% · 50k · p95 40s · idle",
        f"· {'a1 tester'.ljust(pad)} $.010",
        "  last $.010 · hit 0% · 500 · idle",
    ]


def test_render_wraps_phase_on_narrow_pane():
    s = FleetStats()
    s.record_call("0", label="proj", cost=0.5, input_tokens=10, cache_read=90, duration_s=3)
    s.set_phase("0", AGENT, "agent_dispatch")
    lines = render(s.snapshot(), 30)
    assert all(len(line) <= 30 for line in lines)
    assert lines[-1].strip().startswith("wait agent_dispatch")
    assert render([], 30) == ["no API calls yet"]


def _ryu_double(stats: FleetStats, sid: str = "3", root: str = "/x/webapp"):
    from ryu_ai.core import Ryu

    r = Ryu.__new__(Ryu)
    r.__dict__["fleet_stats"] = stats
    sess = SimpleNamespace(id=sid, name="s", project_root=root)
    r.sessions = SimpleNamespace(default_root="/x/ryu")
    r._emit_trace = lambda *a, **k: None
    return r, sess


def test_trace_api_feeds_fleet_stats(monkeypatch):
    from ryu_ai.core import Ryu

    stats = FleetStats()
    r, sess = _ryu_double(stats)
    monkeypatch.setattr(Ryu, "_state_session", property(lambda self: sess))
    r.fleet_phase(MODEL)
    r._trace_api({"usage": {"input_tokens": 100, "cache_read_input_tokens": 900}, "cost": {"total_cost": 0.02}}, 4.0)
    [row] = stats.snapshot()
    assert row["key"] == "3" and row["label"] == "webapp#3"
    assert row["hit_pct"] == pytest.approx(90.0)
    assert row["phase"] == MODEL and row["turn_cost"] == pytest.approx(0.02)


def test_subagent_calls_and_phases_reach_fleet_stats():
    from ryu_ai.agents import AgentOrchestrator

    stats = FleetStats()
    orch = AgentOrchestrator.__new__(AgentOrchestrator)
    orch.agent = SimpleNamespace(fleet_stats=stats)
    sub = SimpleNamespace(id="a7", name="worker")
    orch._fleet(sub, "phase", TOOL, "bash")
    orch._fleet(sub, "call", {"usage": {"input_tokens": 10}, "cost": {"total_cost": 0.5}}, 2.0)
    [row] = stats.snapshot()
    assert row["key"] == "agent:a7" and row["kind"] == "agent"
    assert row["phase"] == TOOL and row["total_cost"] == pytest.approx(0.5)


@pytest.fixture()
def project(tmp_path, monkeypatch):
    import tui

    (tmp_path / ".ryu").mkdir()
    (tmp_path / ".ryu" / "config.yml").write_text(
        "backend: openrouter\nmodel: test-model\nopenrouter_api_key: test-key\nproject_name: fleet-test\n"
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(tui, "_SETTINGS_PATH", tmp_path / ".ryu" / "tui_settings.json")
    return tmp_path


async def _test_cost_panel_shows_synthetic_stats():
    import tui

    app = tui.RyuTUI()
    async with app.run_test(size=(200, 60)) as pilot:
        await pilot.pause()
        app.ryu.fleet_stats = _synthetic()
        app._refresh_panels()
        await pilot.pause()
        panel = app.query_one("#cost-panel", tui.CostPanel)
        body = str(panel.query_one("#cost-body").render())
        first = body.splitlines()[0]
        assert first.startswith("$ webapp#2") and first.endswith("$1.40")
        assert "hit 98%" in body
        assert panel.query_one(tui.PaneHeader)._badge == "$1.61"
        v = panel._version
        app._refresh_panels()
        assert panel._version == v
        t0 = time.perf_counter()
        for _ in range(50):
            panel.refresh_stats()
        assert (time.perf_counter() - t0) / 50 < 0.002


def test_cost_panel_shows_synthetic_stats(project):
    asyncio.run(_test_cost_panel_shows_synthetic_stats())
