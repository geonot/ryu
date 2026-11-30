"""Cache-miss attribution: every miss gets a named cause in the trace."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ryu_ai import cache_attrib as ca
from ryu_ai import effectiveness as eff

SYS = [{"type": "text", "text": "sys", "cache_control": {"type": "ephemeral"}}]
TOOLS = [{"name": "t"}]


def _msgs(*texts: str) -> list[dict[str, Any]]:
    return [{"role": "user", "content": t} for t in texts]


def test_hit_is_not_classified():
    fp = ca.fingerprint("m", SYS, TOOLS, _msgs("a"))
    assert ca.classify(fp, fp, 1.0, 900, 1000) is None


def test_causes_in_priority_order():
    base = ca.fingerprint("m", SYS, TOOLS, _msgs("a", "b", "status"))
    grown = ca.fingerprint("m", SYS, TOOLS, _msgs("a", "b", "c", "status2"))
    assert ca.classify(None, base, None, 0, 1000) == "first_call"
    assert ca.classify(base, ca.fingerprint("m2", SYS, TOOLS, _msgs("a")), 1, 0, 1000) == "model_switch"
    assert ca.classify(base, ca.fingerprint("m", SYS, [], _msgs("a")), 1, 0, 1000) == "prefix_changed:tools"
    assert ca.classify(base, ca.fingerprint("m", "other", TOOLS, _msgs("a")), 1, 0, 1000) == (
        "prefix_changed:system"
    )
    edited = ca.fingerprint("m", SYS, TOOLS, _msgs("a", "B", "c"))
    assert ca.classify(base, edited, 1, 0, 1000) == "prefix_changed:history@1"
    assert ca.classify(base, grown, 400, 0, 1000) == "ttl_gap"
    assert ca.classify(base, grown, 10, 0, 1000) == "unexplained"


def test_cache_control_marker_moves_do_not_count_as_changes():
    moved = [{"type": "text", "text": "sys"}]
    assert ca.fingerprint("m", SYS, TOOLS, []) == ca.fingerprint("m", moved, TOOLS, [])


def test_trace_api_emits_miss_cause(base_config, chdir_tmp):
    from ryu_ai.core import Ryu

    events: list[dict[str, Any]] = []
    ryu = Ryu.__new__(Ryu)
    ryu._emit_trace = lambda kind, **kw: events.append({"kind": kind, **kw})  # type: ignore[method-assign]
    miss = {"usage": {"input_tokens": 1000, "output_tokens": 1}, "cost": {}, "stop_reason": "end_turn"}
    hit = {"usage": {"input_tokens": 10, "output_tokens": 1, "cache_read_input_tokens": 990}, "cost": {}}
    fp1 = ca.fingerprint("m", SYS, TOOLS, _msgs("a", "s"))
    fp2 = ca.fingerprint("m", SYS, TOOLS, _msgs("a", "b", "s"))
    fp3 = ca.fingerprint("m", "changed", TOOLS, _msgs("a", "b", "s"))
    Ryu._trace_api(ryu, miss, 1.0, fp=fp1)
    Ryu._trace_api(ryu, hit, 1.0, fp=fp2)
    Ryu._trace_api(ryu, miss, 1.0, fp=fp3)
    assert events[0]["miss_cause"] == "first_call"
    assert "miss_cause" not in events[1] and "gap_s" in events[1]
    assert events[2]["miss_cause"] == "prefix_changed:system"
    assert events[2]["sys_hash"] == fp3["sys_hash"]


def test_effectiveness_counts_single_call_rounds(tmp_path: Path):
    path = tmp_path / "session_y.jsonl"
    seq = ["api", "t:bash", "api", "t:multi_file_read", "t:search_files", "api", "t:bash", "api", "t:git"]
    rows = [{"kind": "session_start", "model": "m"}]
    for s in seq:
        if s == "api":
            rows.append({"kind": "api_call", "input_tokens": 10})
        else:
            rows.append({"kind": "tool_call", "name": s[2:]})
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    m = eff._load_trace(path)
    assert m is not None and m.tool_rounds == 4
    assert m.single_call_rounds == {"bash": 2, "git": 1}
    e = eff.Effectiveness(window_label="w", sessions=[m])
    assert e.single_call_round_rate == 0.75
    assert "single-call rounds" in eff.render(e)


def test_effectiveness_counts_and_renders_miss_causes(tmp_path: Path):
    path = tmp_path / "session_x.jsonl"
    rows = [{"kind": "session_start", "model": "m", "max_context": 200_000}]
    for cause in ["first_call", "ttl_gap", "ttl_gap", "prefix_changed:history@3", None]:
        rec = {"kind": "api_call", "input_tokens": 10, "cache_read_tokens": 5}
        if cause:
            rec["miss_cause"] = cause
        rows.append(rec)
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    m = eff._load_trace(path)
    assert m is not None and m.miss_causes["ttl_gap"] == 2
    e = eff.Effectiveness(window_label="w", sessions=[m])
    assert e.miss_causes == {"ttl_gap": 2, "first_call": 1, "prefix_changed:history": 1}
    text = eff.render(e)
    assert "## cache misses (4 calls" in text
    assert "prefix_changed:history" in text
