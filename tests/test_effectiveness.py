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


def test_malformed_trace_fields_do_not_abort_report(tmp_path):
    from datetime import datetime, timezone

    from ryu_ai.toolstats import Window

    p = tmp_path / "session_x.jsonl"
    p.write_text(
        "\n".join(
            json.dumps(r)
            for r in [
                {"kind": "session_start", "max_context": "200k"},
                {"kind": "api_call", "input_tokens": "n/a", "output_tokens": 5},
                {"kind": "api_error", "ts": "2026-11-01T00:00:00"},
            ]
        )
    )
    m = eff._load_trace(p)
    assert m is not None and m.api_calls == 1 and m.output_tokens == 5
    rec = eff.Recovery()
    win = Window(datetime(2026, 10, 1, tzinfo=timezone.utc), datetime(2026, 12, 1, tzinfo=timezone.utc), "w")
    eff._load_recovery(p, win, rec)
    assert rec.api_errors == 1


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


# -- recovery (v497 failure/recovery trace kinds) ------------------------


def _rows(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")


_TS = "2026-11-24T10:00:00+00:00"
_RECOVERY_MIX = [
    {"kind": "api_error", "ts": _TS, "status_code": 429, "transient": True, "error_type": "RateLimitError"},
    {"kind": "api_error", "ts": _TS, "status_code": 429, "transient": True, "error_type": "RateLimitError"},
    {"kind": "api_error", "ts": _TS, "transient": False, "error_type": "ValueError", "error": "429 in text only"},
    {"kind": "api_retry", "ts": _TS, "attempt": 1, "wait_s": 1.5},
    {"kind": "api_retry", "ts": _TS, "attempt": 2, "wait_s": 3.0},
    {"kind": "free_failover", "ts": _TS, "reason": "primary_error", "outcome": "exhausted"},
    {"kind": "free_model_cooldown", "ts": _TS, "model": "free/a", "status_code": 429, "cooldown_s": 60},
    {"kind": "free_model_cooldown", "ts": _TS, "model": "free/b", "status_code": 503, "cooldown_s": 60},
    {"kind": "free_exhausted", "ts": _TS, "action": "wait", "retry_in_s": 30},
    {"kind": "free_exhausted", "ts": _TS, "action": "stop", "retry_in_s": 900},
]


def test_recovery_kinds_are_tallied_from_their_fields(tmp_path):
    trace = tmp_path / "trace"
    audit = tmp_path / "audit.log"
    _audit(audit, [_record(_TS, "bash")])
    _trace(trace / "session_ok.jsonl", [{"ts": _TS, "input_tokens": 10, "output_tokens": 1}] * 7)
    # A session where every request failed has no api_call record; it must still count.
    _rows(trace / "session_failing.jsonl", [{"kind": "session_start", "backend": "openrouter"}, *_RECOVERY_MIX])

    e = eff.collect(audit_path=audit, trace_dir=trace, days=None, origin="live")
    r = e.recovery.as_dict(e.api_calls)
    assert r == {
        "api_errors": 3,
        "api_error_rate": pytest.approx(3 / 10),
        # The string "429" in a message without status_code is NOT a 429.
        "api_errors_by_status": {"429": 2, "none": 1},
        "api_errors_transient": 2,
        "api_retries": 2,
        "retry_wait_s": 4.5,
        "free_failovers": 1,
        "failovers_by_outcome": {"exhausted": 1},
        "free_model_cooldowns": 2,
        "cooldowns_by_model": {"free/a": 1, "free/b": 1},
        "free_exhausted_wait": 1,
        "free_exhausted_stop": 1,
    }
    assert "## recovery" in eff.render(e)


def test_recovery_records_outside_the_window_are_excluded(tmp_path):
    trace = tmp_path / "trace"
    audit = tmp_path / "audit.log"
    _audit(audit, [_record(_TS, "bash")])
    old = {"kind": "api_error", "ts": "2026-10-01T10:00:00+00:00", "status_code": 429, "transient": True}
    new = {"kind": "api_error", "ts": _TS, "status_code": 429, "transient": True}
    _rows(trace / "session_x.jsonl", [old, new])
    e = eff.collect(audit_path=audit, trace_dir=trace, days=7, origin="live")
    assert e.recovery.api_errors == 1


def test_legacy_trace_dir_yields_zero_recovery_not_an_error(tmp_path, capsys):
    trace = tmp_path / "trace"
    audit = tmp_path / "audit.log"
    _audit(audit, [_record(_TS, "bash")])
    _trace(trace / "session_a.jsonl", [{"ts": _TS, "input_tokens": 10, "output_tokens": 1}])
    _rows(trace / "session_b.jsonl", [{"kind": "tool_call", "ts": _TS, "name": "bash", "error": True}])

    assert eff.main(["--audit", str(audit), "--trace-dir", str(trace), "--all-time", "--json"]) == 0
    rec = json.loads(capsys.readouterr().out)["raw"]["recovery"]
    assert rec["api_errors"] == 0 and rec["api_error_rate"] == 0.0
    assert rec["api_errors_by_status"] == {} and rec["failovers_by_outcome"] == {}
    assert rec["api_retries"] == rec["free_failovers"] == rec["free_model_cooldowns"] == 0
    assert rec["free_exhausted_wait"] == rec["free_exhausted_stop"] == 0

    assert eff.main(["--audit", str(audit), "--trace-dir", str(tmp_path / "missing"), "--all-time"]) == 0
    assert "## recovery" in capsys.readouterr().out


def test_recovery_records_do_not_move_the_score_or_existing_raw(tmp_path, capsys):
    audit = tmp_path / "audit.log"
    _audit(audit, [_record(_TS, "bash"), _record(_TS, "multi_file_read", error=True)])
    calls = [{"ts": _TS, "input_tokens": 100, "cache_read_tokens": 400, "output_tokens": 5, "stop_reason": "end_turn"}]
    plain, noisy = tmp_path / "plain", tmp_path / "noisy"
    _trace(plain / "session_a.jsonl", calls)
    _trace(noisy / "session_a.jsonl", calls)
    with (noisy / "session_a.jsonl").open("a") as fh:
        fh.write("\n".join(json.dumps(r) for r in _RECOVERY_MIX) + "\n")

    out = {}
    for name, trace in (("plain", plain), ("noisy", noisy)):
        eff.main(["--audit", str(audit), "--trace-dir", str(trace), "--all-time", "--json"])
        out[name] = json.loads(capsys.readouterr().out)
    for p in out.values():
        p.pop("generated_at")
        p["raw"].pop("recovery")
    assert out["plain"] == out["noisy"]


def test_toolstats_still_reads_a_dir_holding_recovery_records(tmp_path, capsys):
    from ryu_ai import toolstats

    audit = tmp_path / ".ryu" / "audit.log"
    _audit(audit, [_record(_TS, "bash")])
    _rows(tmp_path / ".ryu" / "trace" / "session_x.jsonl", _RECOVERY_MIX)
    assert toolstats.main(["--log", str(audit), "--all-time"]) == 0
    assert capsys.readouterr().out
