"""Tests for structured JSONL session traces (ryu_ai.trace.SessionTracer)."""

from __future__ import annotations

import json

import pytest

from ryu_ai.trace import SessionTracer


@pytest.fixture
def tracer(tmp_path) -> SessionTracer:
    return SessionTracer(tmp_path / "trace")


def test_same_second_tracers_get_distinct_files(tmp_path):
    a = SessionTracer(tmp_path / "t")
    b = SessionTracer(tmp_path / "t")
    assert a.path != b.path
    a.emit("x")
    b.emit("x")
    assert [e["seq"] for e in a.read_events()] == [1]
    assert [e["seq"] for e in b.read_events()] == [1]


def test_malformed_lines_do_not_crash_trace_or_stats(tracer):
    tracer.emit("api_call", input_tokens=10, output_tokens=2, duration_s=1.0)
    with open(tracer.path, "a") as f:
        f.write("[1,2]\n")
        f.write(json.dumps({"kind": "api_call", "input_tokens": None, "duration_s": None}) + "\n")
        f.write(json.dumps({"kind": "tool_call", "name": "x", "duration_s": None, "result_len": None}) + "\n")
    assert all(isinstance(e, dict) for e in tracer.read_events())
    tracer.format_trace()
    assert "in 10" in tracer.format_stats()


def test_emit_writes_valid_jsonl_with_increasing_seq(tracer):
    tracer.emit("session_start", backend="fake", model="m")
    tracer.emit("api_call", duration_s=1.2, input_tokens=10, output_tokens=5)
    tracer.emit("tool_call", name="bash", duration_s=0.1, result_len=3)

    assert tracer.path is not None and tracer.path.exists()
    lines = tracer.path.read_text().splitlines()
    assert len(lines) == 3
    rows = [json.loads(ln) for ln in lines]
    assert [r["seq"] for r in rows] == [1, 2, 3]
    assert [r["kind"] for r in rows] == ["session_start", "api_call", "tool_call"]
    for r in rows:
        assert "ts" in r and "t_rel" in r
    assert rows[1]["input_tokens"] == 10
    assert rows[2]["name"] == "bash"


def test_read_events_round_trips_and_respects_limit(tracer):
    for i in range(5):
        tracer.emit("tool_call", name=f"t{i}")
    events = tracer.read_events()
    assert [e["seq"] for e in events] == [1, 2, 3, 4, 5]
    tail = tracer.read_events(limit=2)
    assert [e["name"] for e in tail] == ["t3", "t4"]


def test_emit_serializes_non_json_values(tracer, tmp_path):
    tracer.emit("session_start", cwd=tmp_path)
    rec = tracer.read_events()[0]
    assert rec["cwd"] == str(tmp_path)


def test_format_stats_reports_cache_hit_rate_and_tool_errors(tracer):
    tracer.emit(
        "api_call",
        duration_s=2.0,
        input_tokens=60,
        output_tokens=20,
        cache_read_tokens=200,
        cache_write_tokens=40,
    )
    tracer.emit(
        "api_call",
        duration_s=1.0,
        input_tokens=40,
        output_tokens=10,
        cache_read_tokens=100,
        cache_write_tokens=0,
    )
    tracer.emit("tool_call", name="bash", duration_s=0.5, result_len=10)
    tracer.emit("tool_call", name="bash", duration_s=0.5, result_len=0, error=True)
    tracer.emit("tool_call", name="test", duration_s=3.0, result_len=9, error=True)

    out = tracer.format_stats()
    assert "hit-rate 75%" in out
    assert "read 300" in out and "write 40" in out
    assert "API calls     : 2" in out
    assert "Tool calls    : 3  (2 errors)" in out
    assert "bash×2" in out and "test×1" in out


def test_format_stats_counts_lifecycle_events(tracer):
    tracer.emit("session_start", backend="fake")
    tracer.emit("compaction", note="summary 42 chars")
    tracer.emit("compaction", note="summary 7 chars")
    out = tracer.format_stats()
    assert "compaction×2" in out


def test_format_stats_empty_session(tracer):
    assert tracer.format_stats() == "No trace events this session."
    assert tracer.format_trace() == "No trace events this session."


def test_unwritable_dir_disables_tracing_silently(tmp_path):
    blocker = tmp_path / "blocker"
    blocker.write_text("a file where the trace dir should go")
    tracer = SessionTracer(blocker / "trace")
    assert tracer.path is None
    tracer.emit("api_call", input_tokens=1)
    assert tracer.read_events() == []
    assert tracer.format_stats() == "No trace events this session."
