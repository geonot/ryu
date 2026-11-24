"""The effectiveness metric must measure, and must refuse to invent numbers.

Two failure modes matter more than any single formula here:

1. **An unmeasurable axis scored as zero.** A backend that never reports cache
   tokens would read as a 0% hit rate — a catastrophic-looking regression no
   code change could fix. Missing data must be ``None`` and must drop out of
   the composite, not be averaged in as a failure.
2. **Windows that do not line up.** Trace files accumulate for months while the
   audit log is windowed in days. Loading every trace file measured a
   different period from the tool metrics and made per-call token figures
   meaningless (88k tokens per tool call, context pressure of 1.97).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ryu_ai import effectiveness as eff


def _trace(path: Path, calls: list[dict], *, max_context: int = 200_000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [{"seq": 1, "kind": "session_start", "backend": "bedrock", "model": "m", "max_context": max_context}]
    for i, call in enumerate(calls, start=2):
        rows.append({"seq": i, "kind": "api_call", **call})
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")


def _audit(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r) for r in records) + "\n")


def _record(ts: str, tool: str, *, error: bool = False) -> dict:
    return {
        "ts": ts,
        "session": ts.replace(":", "").replace("-", ""),
        "origin": "live",
        "tool": tool,
        "input": {},
        "result_len": 1,
        "result_preview": "x",
        "error": error,
    }


# -- token accounting ----------------------------------------------------


def test_cache_hit_rate_is_the_cached_share_of_the_prompt(tmp_path):
    trace = tmp_path / "trace"
    _trace(
        trace / "session_a.jsonl",
        [
            {
                "ts": "2026-11-24T10:00:00+00:00",
                "input_tokens": 100,
                "cache_read_tokens": 900,
                "cache_write_tokens": 0,
                "output_tokens": 10,
                "duration_s": 1.0,
            },
        ],
    )
    m = eff._load_trace(trace / "session_a.jsonl")
    assert m is not None
    assert m.prompt_tokens == 1000
    assert m.cache_hit_rate == pytest.approx(0.9)


def test_cache_hit_rate_is_none_when_no_session_reports_cache_tokens(tmp_path):
    """An unreported axis must not read as a 0% hit rate."""
    audit = tmp_path / "audit.log"
    _audit(audit, [_record("2026-11-24T10:00:00+00:00", "bash")])
    trace = tmp_path / "trace"
    _trace(
        trace / "session_a.jsonl",
        [{"ts": "2026-11-24T10:00:00+00:00", "input_tokens": 100, "output_tokens": 5}],
    )
    e = eff.collect(audit_path=audit, trace_dir=trace, days=None, origin="live")
    assert e.cache_hit_rate is None
    _, parts = eff.composite(e)
    assert parts["cache_hit_rate"] is None


def test_context_pressure_is_clamped_to_one(tmp_path):
    """A prompt cannot exceed its own window; a ratio above 1 is bad data."""
    trace = tmp_path / "trace"
    _trace(
        trace / "session_a.jsonl",
        [{"ts": "2026-11-24T10:00:00+00:00", "input_tokens": 500_000, "output_tokens": 5}],
        max_context=200_000,
    )
    m = eff._load_trace(trace / "session_a.jsonl")
    assert m is not None
    assert m.over_window_calls == 1
    assert m.context_pressure is None, "an over-window call must not set the peak"
    assert m.peak_prompt == 0


def test_over_window_calls_are_counted_not_averaged(tmp_path):
    trace = tmp_path / "trace"
    _trace(
        trace / "session_a.jsonl",
        [
            {"ts": "2026-11-24T10:00:00+00:00", "input_tokens": 100_000, "output_tokens": 5},
            {"ts": "2026-11-24T10:00:05+00:00", "input_tokens": 400_000, "output_tokens": 5},
        ],
        max_context=200_000,
    )
    m = eff._load_trace(trace / "session_a.jsonl")
    assert m is not None
    assert m.peak_prompt == 100_000
    assert m.context_pressure == pytest.approx(0.5)
    assert m.over_window_calls == 1


def test_truncation_rate_counts_max_tokens_stops(tmp_path):
    trace = tmp_path / "trace"
    _trace(
        trace / "session_a.jsonl",
        [
            {"ts": "2026-11-24T10:00:00+00:00", "input_tokens": 10, "output_tokens": 5, "stop_reason": "max_tokens"},
            {"ts": "2026-11-24T10:00:01+00:00", "input_tokens": 10, "output_tokens": 5, "stop_reason": "tool_use"},
            {"ts": "2026-11-24T10:00:02+00:00", "input_tokens": 10, "output_tokens": 5, "stop_reason": "end_turn"},
            {"ts": "2026-11-24T10:00:03+00:00", "input_tokens": 10, "output_tokens": 5, "stop_reason": "end_turn"},
        ],
    )
    m = eff._load_trace(trace / "session_a.jsonl")
    assert m is not None
    assert m.truncation_rate == pytest.approx(0.25)


# -- windowing -----------------------------------------------------------


def test_trace_sessions_outside_the_window_are_excluded(tmp_path):
    """All-time trace files must not leak into a 1-day measurement."""
    audit = tmp_path / "audit.log"
    _audit(audit, [_record("2026-11-24T10:00:00+00:00", "bash")])
    trace = tmp_path / "trace"
    _trace(
        trace / "session_recent.jsonl",
        [{"ts": "2026-11-24T09:00:00+00:00", "input_tokens": 1_000, "output_tokens": 5}],
    )
    _trace(
        trace / "session_ancient.jsonl",
        [{"ts": "2026-08-06T09:00:00+00:00", "input_tokens": 9_000_000, "output_tokens": 5}],
    )
    e = eff.collect(audit_path=audit, trace_dir=trace, days=1, origin="live")
    assert [s.session for s in e.sessions] == ["recent"]
    assert e.prompt_tokens == 1_000


def test_window_excludes_old_audit_records(tmp_path):
    audit = tmp_path / "audit.log"
    _audit(
        audit,
        [
            _record("2026-11-24T10:00:00+00:00", "bash"),
            _record("2026-08-06T10:00:00+00:00", "bash"),
        ],
    )
    e = eff.collect(audit_path=audit, trace_dir=tmp_path / "none", days=1, origin="live")
    assert e.audit_records == 1


def test_origin_filter_keeps_fixtures_out_of_the_model_measurement(tmp_path):
    audit = tmp_path / "audit.log"
    rec = _record("2026-11-24T10:00:00+00:00", "bash")
    fixture = dict(rec, origin="test")
    _audit(audit, [rec, fixture, fixture])
    e = eff.collect(audit_path=audit, trace_dir=tmp_path / "none", days=None, origin="live")
    assert e.audit_records == 1


# -- composite -----------------------------------------------------------


def test_composite_renormalises_instead_of_scoring_missing_axes(tmp_path):
    audit = tmp_path / "audit.log"
    _audit(audit, [_record("2026-11-24T10:00:00+00:00", "bash")])
    e = eff.collect(audit_path=audit, trace_dir=tmp_path / "none", days=None, origin="live")
    score, parts = eff.composite(e)
    assert parts["cache_hit_rate"] is None
    assert parts["success_rate"] == 1.0
    # Only success_rate is measurable, so it must carry the whole score.
    assert score == pytest.approx(1.0)


def test_composite_of_nothing_is_zero_not_an_error(tmp_path):
    e = eff.Effectiveness()
    score, parts = eff.composite(e)
    assert score == 0.0
    assert all(v is None for v in parts.values())


def test_weights_are_documented_in_the_report(tmp_path):
    """A score must state its own formula."""
    audit = tmp_path / "audit.log"
    _audit(audit, [_record("2026-11-24T10:00:00+00:00", "bash")])
    e = eff.collect(audit_path=audit, trace_dir=tmp_path / "none", days=None, origin="live")
    text = eff.render(e)
    assert "composite" in text
    for key in eff.WEIGHTS:
        assert key in text


# -- CLI ----------------------------------------------------------------


def test_cli_writes_and_diffs_a_baseline(tmp_path, capsys):
    audit = tmp_path / "audit.log"
    _audit(audit, [_record("2026-11-24T10:00:00+00:00", "bash")])
    trace = tmp_path / "trace"
    _trace(trace / "session_a.jsonl", [{"ts": "2026-11-24T10:00:00+00:00", "input_tokens": 10, "output_tokens": 5}])
    baseline = tmp_path / "base.json"

    rc = eff.main(["--audit", str(audit), "--trace-dir", str(trace), "--all-time", "--save-baseline", str(baseline)])
    assert rc == 0
    assert baseline.exists()
    payload = json.loads(baseline.read_text())
    assert payload["weights"] == eff.WEIGHTS
    capsys.readouterr()

    rc = eff.main(["--audit", str(audit), "--trace-dir", str(trace), "--all-time", "--baseline", str(baseline)])
    assert rc == 0
    assert "composite" in capsys.readouterr().out


def test_cli_reports_an_unreadable_baseline(tmp_path, capsys):
    rc = eff.main(["--baseline", str(tmp_path / "nope.json")])
    assert rc == 2
    assert "could not read baseline" in capsys.readouterr().out


def test_stats_effectiveness_is_declared_and_routable():
    """A handler branch with no ``Sub`` entry is unreachable dead code.

    ``/stats`` has shipped that bug before (the audit instrument was documented
    but shadowed). The subcommand must be both declared and resolvable.
    """
    from ryu_ai import commands as cmdreg

    cmd = cmdreg.get("stats")
    declared = {s.name for s in cmd.subs}
    assert "effectiveness" in declared
    sub, _ = cmdreg.resolve_sub(cmd, "effectiveness days 7")
    assert sub == "effectiveness"


def test_stats_effectiveness_renders_through_the_agent(tmp_path, monkeypatch):
    """The in-loop surface must produce a report, not an exception."""
    from ryu_ai.core import Ryu

    home = tmp_path / "home"
    (home / ".ryu").mkdir(parents=True)
    (home / ".ryu" / "config.yml").write_text(
        "log_level: ERROR\nbackend: venice\nvenice_api_key: VENICE_ADMIN_KEY_test\n"
    )
    boot = tmp_path / "boot"
    boot.mkdir()
    monkeypatch.chdir(boot)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("VENICE_API_KEY", "VENICE_ADMIN_KEY_test")
    ryu = Ryu(allow_user_input=False)

    out = ryu._cmd_stats("effectiveness days 7")
    assert "composite" in out
    assert "n/a" in out, "an empty project must degrade to n/a, not invent numbers"
    assert "Unknown window" in ryu._cmd_stats("effectiveness bogus")
