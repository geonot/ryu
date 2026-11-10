"""Tests for the tool-selection instrument (ryu_ai.toolstats).

The instrument exists to indict tools with data, so its own correctness is
load-bearing: a classifier bug here deletes the wrong tool. Two failures are
pinned as regression tests because both were found in the real log during
development, not imagined.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import pytest

from ryu_ai.toolstats import (
    Window,
    bypass_table,
    classify_segment,
    composition,
    load_records,
    make_window,
    regret_pairs,
    render_report,
    segments,
    segments_with_context,
)

ALL = Window(None, None, "all time")


def _write_log(tmp_path, rows):
    p = tmp_path / "audit.log"
    with p.open("w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    return p


def _rec(tool, command="", ts="2026-08-16T12:00:00Z", **kw):
    d = {"ts": ts, "tool": tool, "input": {"command": command} if command else {}}
    d.update(kw)
    return d


# ── segmentation ──────────────────────────────────────────────────────────


def test_chained_command_splits_into_all_segments():
    """Head-only classification undercounts: ~72% of bash calls are chains."""
    segs = segments("cd /repo && grep -n foo bar.py | head -20")
    assert segs == ["cd /repo", "grep -n foo bar.py", "head -20"]


def test_segments_with_context_marks_only_pipe_stages():
    pairs = segments_with_context("grep foo f.py | head -20 && cat g.py")
    assert pairs == [("grep foo f.py", False), ("head -20", True), ("cat g.py", False)]


# ── THE CLASSIFIER BUG (found in the real log) ────────────────────────────


def test_piped_pager_is_not_a_file_read():
    """REGRESSION. `grep ... | head -60` is a pager consuming stdin, not a
    file read. Counting it as one inflated read-bypass from 50.9% to 88.3%
    (1285 of 1595 read-ish segments in the real log are pure pipe stages) and
    would have indicted multi_file_read for a crime it did not commit."""
    assert classify_segment("head -60", piped_in=True) is None
    assert classify_segment("tail -1", piped_in=True) is None


def test_bare_pager_without_file_operand_is_not_a_read():
    assert classify_segment("head", piped_in=False) is None
    assert classify_segment("head -20", piped_in=False) is None


def test_heredoc_write_is_not_a_read():
    """REGRESSION, found by hand-validating flagged regret pairs (which is
    what the DoD's hand-validation step is FOR). `cat > /tmp/x.py <<'EOF'`
    is a file WRITE. Counting it as a read meant multi_file_read was being
    blamed for bypasses on calls that wrote files -- exactly backwards."""
    assert classify_segment("cat > /tmp/x.py <<'EOF'") is None
    assert classify_segment("cat >> log.txt") is None


def test_read_with_real_file_operand_still_counts():
    assert classify_segment("cat ryu_ai/core.py") == "read"
    assert classify_segment("head -40 setup.py") == "read"


def test_phrase_rules_win_over_head_rules():
    """`git diff | head` is a diff, not a read."""
    assert classify_segment("git diff --stat") == "diff"
    assert classify_segment("python -m pytest tests/ -q") == "test"
    assert classify_segment("git commit -m x") == "commit"


@pytest.mark.parametrize(
    "seg,cap",
    [
        ("grep -rn foo .", "search"),
        ("rg pattern src/", "search"),
        ("ls -la", "list"),
        ("find . -name '*.py'", "list"),
        ("ruff check .", "lint"),
    ],
)
def test_capability_classification(seg, cap):
    assert classify_segment(seg) == cap


# ── robustness ────────────────────────────────────────────────────────────


def test_corrupt_line_is_counted_not_crashed(tmp_path):
    """A torn write (NUL run from a partial flush) exists in the real log.
    The instrument must skip it AND report it -- silent drops are how a
    metric starts lying."""
    p = tmp_path / "audit.log"
    p.write_text(json.dumps(_rec("bash", "ls")) + "\n" + "\x00\x00\x00\x00\n")
    records, report = load_records(p)
    assert len(records) == 1
    assert report.corrupt == 1


def test_missing_log_is_not_an_error(tmp_path):
    records, report = load_records(tmp_path / "nope.log")
    assert records == [] and report.parsed == 0


def test_non_dict_json_line_is_corrupt(tmp_path):
    p = tmp_path / "audit.log"
    p.write_text('"just a string"\n[1,2,3]\n')
    records, report = load_records(p)
    assert records == [] and report.corrupt == 2


# ── windowing (the core correctness requirement) ──────────────────────────


def test_window_is_anchored_on_data_not_wall_clock(tmp_path):
    """An audit log is read long after the run that produced it. A
    clock-anchored window would silently return the empty set."""
    old = (datetime.now(timezone.utc) - timedelta(days=400)).isoformat()
    p = _write_log(tmp_path, [_rec("bash", "ls", ts=old)])
    records, _ = load_records(p)
    win = make_window(7, records)
    assert win.contains(records[0].ts)


def test_window_excludes_out_of_range_records(tmp_path):
    rows = [
        _rec("bash", "grep x .", ts="2026-01-01T00:00:00Z"),
        _rec("bash", "grep y .", ts="2026-08-16T00:00:00Z"),
    ]
    records, _ = load_records(_write_log(tmp_path, rows))
    win = make_window(7, records)
    rows_out = bypass_table(records, win)
    assert sum(r.bash_segments for r in rows_out) == 1


def test_window_label_always_states_itself():
    assert "all time" in str(Window(None, None, "all time"))
    assert "last 7d" in str(make_window(7, []))


# ── bypass ────────────────────────────────────────────────────────────────


def test_bypass_counts_specialist_against_shell(tmp_path):
    rows = [
        _rec("bash", "grep -rn foo ."),
        _rec("bash", "grep -rn bar ."),
        _rec("search_files"),
    ]
    records, _ = load_records(_write_log(tmp_path, rows))
    row = next(r for r in bypass_table(records, ALL) if r.capability == "search")
    assert (row.bash_segments, row.specialist_calls) == (2, 1)
    assert row.bypass_rate == pytest.approx(2 / 3)


def test_piped_grep_is_not_a_search():
    """REGRESSION. `grep -v test` consuming another command's stdout is a
    POST-FILTER, not a search. search_files cannot accept a pipe, so counting
    these as bypass blamed it for 114 jobs it was never offered (86.5% instead
    of 82.8% on the real log). Same class as the pager and heredoc bugs."""
    assert classify_segment("grep -v test", piped_in=True) is None
    assert classify_segment("grep -E 'passed'", piped_in=True) is None
    assert classify_segment("grep -c '[f]leet.py'", piped_in=True) is None


def test_unpiped_grep_is_still_a_search():
    assert classify_segment("grep -rn foo .") == "search"
    assert classify_segment("rg pattern src/") == "search"


def test_piped_grep_does_not_inflate_search_bypass(tmp_path):
    rows = [
        _rec("bash", "ls | grep -v test"),
        _rec("bash", "grep -rn foo ."),
        _rec("search_files"),
    ]
    records, _ = load_records(_write_log(tmp_path, rows))
    row = next(r for r in bypass_table(records, ALL) if r.capability == "search")
    assert (row.bash_segments, row.specialist_calls) == (1, 1)


def test_capability_table_declares_only_tools_that_exist():
    """The instrument's own capability table drifted from the registry: it
    claimed a `diff_files` specialist that does not exist (its bypass could
    never be escaped) and claimed lint had NO specialist when `lint` has
    shipped for dozens of versions. A metric that misnames the tool is worse
    than no metric: it sends you building what already exists."""
    from pathlib import Path

    from ryu_ai.toolstats import CAPABILITIES

    registry = {t["name"] for t in json.loads((Path(__file__).parent.parent / "ryu_ai" / "tools.json").read_text())}
    ghost = {
        cap: spec["tool"]
        for cap, spec in CAPABILITIES.items()
        if spec["tool"] is not None and spec["tool"] not in registry
    }
    assert not ghost, f"CAPABILITIES names tools that are not registered: {ghost}"

    assert CAPABILITIES["lint"]["tool"] == "lint", "lint specialist must be the `lint` tool"
    assert CAPABILITIES["diff"]["tool"] is None, "no diff specialist exists in the registry"


def test_lint_bypass_now_has_a_specialist(tmp_path):
    """REGRESSION. The gap was real once; it is closed now. Leaving it marked
    `tool: None` made the report print '<- no specialist exists' for a tool
    shipped long ago, so the one actionable row was the one lie."""
    records, _ = load_records(_write_log(tmp_path, [_rec("bash", "ruff check .")]))
    row = next(r for r in bypass_table(records, ALL) if r.capability == "lint")
    assert row.specialist == "lint"
    assert row.bypass_rate == 1.0


# ── miss vs bypass (offer tracking) ───────────────────


def test_offered_specialist_makes_it_a_bypass(tmp_path):
    """The specialist was on the table and the model still chose the shell.
    That is a description problem and the tool is indictable."""
    rows = [_rec("bash", "grep -rn foo .", cap=["search"])]
    records, _ = load_records(_write_log(tmp_path, rows))
    row = next(r for r in bypass_table(records, ALL) if r.capability == "search")
    assert (row.bash_segments, row.missed_segments) == (1, 0)
    assert row.bypass_rate == 1.0
    assert row.miss_rate == 0.0


def test_hidden_specialist_makes_it_a_miss_not_a_bypass(tmp_path):
    """REGRESSION. The tool was never offered, so the model had no choice.
    Counting that as bypass would indict search_files for a toolset decision
    it had no part in -- the harness left the gap, not the description."""
    rows = [_rec("bash", "grep -rn foo .", cap=["read", "test"])]
    records, _ = load_records(_write_log(tmp_path, rows))
    row = next(r for r in bypass_table(records, ALL) if r.capability == "search")
    assert (row.bash_segments, row.missed_segments) == (1, 1)
    assert row.bypass_rate == 0.0
    assert row.miss_rate == 1.0


def test_untracked_record_is_neither_bypass_nor_miss(tmp_path):
    """Every record written before the field shipped has no offer list.
    Absent is not empty: an untracked call cannot distinguish preference from
    limitation, so it keeps the old behaviour rather than inventing a verdict."""
    records, _ = load_records(_write_log(tmp_path, [_rec("bash", "grep -rn foo .")]))
    assert records[0].tracked is False
    row = next(r for r in bypass_table(records, ALL) if r.capability == "search")
    assert (row.bash_segments, row.missed_segments) == (1, 0)
    assert row.bypass_rate == 1.0


def test_miss_and_bypass_split_within_one_window(tmp_path):
    rows = [
        _rec("bash", "grep -rn a .", cap=["search"]),
        _rec("bash", "grep -rn b .", cap=["read"]),
        _rec("bash", "grep -rn c ."),
        _rec("search_files"),
    ]
    records, _ = load_records(_write_log(tmp_path, rows))
    row = next(r for r in bypass_table(records, ALL) if r.capability == "search")
    assert (row.bash_segments, row.missed_segments, row.specialist_calls) == (3, 1, 1)
    assert row.bypass_segments == 2
    assert row.bypass_rate == pytest.approx(2 / 4)
    assert row.miss_rate == pytest.approx(1 / 4)


def test_report_notes_that_miss_data_predates_tracking(tmp_path):
    """An all-dash miss column must explain itself, or it reads as zero."""
    records, report = load_records(_write_log(tmp_path, [_rec("bash", "grep -rn foo .")]))
    text = render_report(records, report, ALL)
    assert "miss column" in text and "v365" in text
    assert "1 bash call(s) in window predate" in text


# ── composition ───────────────────────────────────────────────────────────


def test_composition_tracks_chaining_and_cd(tmp_path):
    rows = [
        _rec("bash", "cd /repo && ls", session="s1"),
        _rec("bash", "cd /repo && ls", session="s1"),
    ]
    records, _ = load_records(_write_log(tmp_path, rows))
    comp = composition(records, ALL)
    assert comp.calls == 2
    assert comp.chained == 2
    assert comp.cd_prefixed == 2
    assert comp.redundant_cd == 1


def test_per_day_series_exists(tmp_path):
    """The daily series is the windowing acceptance test: the lifetime cd rate
    (38.1%) once justified re-fixing a problem v286 had already solved."""
    rows = [
        _rec("bash", "cd /a && ls", ts="2026-08-14T01:00:00Z"),
        _rec("bash", "ls", ts="2026-08-15T01:00:00Z"),
    ]
    records, _ = load_records(_write_log(tmp_path, rows))
    comp = composition(records, ALL)
    assert comp.per_day["2026-08-14"] == (1, 1)
    assert comp.per_day["2026-08-15"] == (0, 1)


# ── regret ────────────────────────────────────────────────────────────────


def test_regret_requires_intent_match(tmp_path):
    """Raw adjacency is dominated by legitimate edit-then-test and
    clear-then-resume pairs. Only a SAME-JOB follow-up is regret."""
    rows = [
        _rec("str_replace_based_edit_tool"),
        _rec("bash", "python -m pytest tests/"),
    ]
    records, _ = load_records(_write_log(tmp_path, rows))
    assert regret_pairs(records, ALL) == []


def test_regret_detects_same_job_followup(tmp_path):
    rows = [_rec("search_files"), _rec("bash", "grep -rn foo .")]
    records, _ = load_records(_write_log(tmp_path, rows))
    pairs = regret_pairs(records, ALL)
    assert len(pairs) == 1 and pairs[0].specialist == "search_files"


def test_regret_does_not_cross_sessions(tmp_path):
    rows = [
        _rec("search_files", session="a"),
        _rec("bash", "grep -rn foo .", session="b"),
    ]
    records, _ = load_records(_write_log(tmp_path, rows))
    assert regret_pairs(records, ALL) == []


# ── report ────────────────────────────────────────────────────────────────


def test_report_states_window_and_origin_coverage(tmp_path):
    rows = [_rec("bash", "grep -rn foo ."), _rec("bash", "ls", origin="live")]
    records, report = load_records(_write_log(tmp_path, rows))
    text = render_report(records, report, ALL)
    assert "window: all time" in text
    assert "origin coverage" in text


def test_report_warns_when_origin_coverage_is_thin(tmp_path):
    """Origin tagging shipped at v296; 97% of the real log predates it. The
    report must say so rather than let a 2.9%-coverage sample look decisive."""
    rows = [_rec("bash", "ls") for _ in range(20)]
    records, report = load_records(_write_log(tmp_path, rows))
    text = render_report(records, report, ALL)
    assert "WARNING" in text and "v296" in text
