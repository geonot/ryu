"""Tool-selection telemetry over the audit log.

Answers one question: when the model reached for the shell instead of a
specialist tool, what did it actually do? Every number is reported over an
explicit WINDOW, because the audit log is a longitudinal record of a harness
that changed underneath it -- a lifetime average once justified re-fixing an
already-fixed problem (the cd tax, solved at v286: the daily series ran
87.0% -> 63.1% -> 25.3% while the lifetime figure sat at 38.1%).

Three metrics:

BYPASS -- share of a capability's uses that went through bash rather than the
specialist. Classified per SEGMENT of a chained command, not per call: ~75% of
bash calls are chains, so head-only classification undercounts badly.

COMPOSITION -- segments per call, cd-prefix share, redundant-cd share. This is
why specialists lose: they cannot be piped into the next stage.

REGRET -- a specialist immediately followed by bash doing the SAME job. Requires
an intent match; raw bigrams are dominated by legitimate edit-then-test and
clear-then-resume pairs.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable

SPLIT_RE = re.compile(r"\s*(?:&&|\|\||;|\|)\s*")
CD_RE = re.compile(r"^cd\s+(?P<path>\S+)")

CAPABILITIES: dict[str, dict[str, Any]] = {
    "search": {
        "tool": "search_files",
        "heads": {"grep", "rg", "ag", "ack", "egrep", "fgrep"},
    },
    "read": {
        "tool": "multi_file_read",
        "heads": {"cat", "head", "tail", "less", "more", "bat"},
    },
    "list": {
        "tool": "file_overview",
        "heads": {"ls", "tree", "find"},
    },
    "diff": {
        "tool": "git",
        "heads": set(),
        "phrases": ("diff ", "git diff"),
    },
    "test": {
        "tool": "test",
        "heads": set(),
        "phrases": ("pytest", "python -m pytest", "cargo test", "npm test", "go test"),
    },
    "lint": {
        "tool": "lint",
        "heads": set(),
        "phrases": ("ruff ", "flake8", "eslint", "mypy ", "pylint", "clippy"),
    },
    "commit": {
        "tool": "finish",
        "heads": set(),
        "phrases": ("git commit",),
    },
}

_REGRET_INTENT: dict[str, str] = {
    "search_files": "search",
    "multi_file_read": "read",
    "file_overview": "list",
    "git": "diff",
    "test": "test",
    "lint": "lint",
    "finish": "commit",
}


@dataclass
class Record:
    ts: datetime | None
    tool: str
    command: str
    origin: str
    session: str
    error: bool
    raw: dict[str, Any]
    offered: list[str] | None = None

    @property
    def tracked(self) -> bool:
        """True when the entry records which specialists were offered.

        Absent on every record written before the field shipped, and absent is
        not the same as empty: an untracked call cannot tell a preference from
        a limitation, so it must never be counted as either.
        """
        return self.offered is not None


@dataclass
class LoadReport:
    total_lines: int = 0
    parsed: int = 0
    corrupt: int = 0
    undated: int = 0

    def summary(self) -> str:
        s = f"{self.parsed} records parsed"
        if self.corrupt:
            s += f", {self.corrupt} corrupt line(s) skipped"
        if self.undated:
            s += f", {self.undated} undated"
        return s


@dataclass
class Window:
    """An explicit, stated time window. Never implicitly all-time."""

    start: datetime | None
    end: datetime | None
    label: str

    def contains(self, ts: datetime | None) -> bool:
        if ts is None:
            return self.start is None and self.end is None
        if self.start is not None and ts < self.start:
            return False
        if self.end is not None and ts > self.end:
            return False
        return True

    def __str__(self) -> str:
        return self.label


def _parse_ts(value: str) -> datetime | None:
    if not value:
        return None
    text = value.strip().replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


def load_records(path: str | Path) -> tuple[list[Record], LoadReport]:
    """Parse the audit log, counting rather than hiding corrupt lines.

    A torn write (observed: a run of NUL bytes from a partial flush) must not
    crash the instrument, and must not vanish silently either -- silent drops
    are how a metric starts lying.
    """
    report = LoadReport()
    out: list[Record] = []
    p = Path(path)
    if not p.exists():
        return out, report
    with p.open("r", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            report.total_lines += 1
            try:
                obj = json.loads(line)
            except Exception:
                report.corrupt += 1
                continue
            if not isinstance(obj, dict):
                report.corrupt += 1
                continue
            report.parsed += 1
            ts = _parse_ts(obj.get("ts", ""))
            if ts is None:
                report.undated += 1
            inp = obj.get("input") or {}
            cmd = inp.get("command", "") if isinstance(inp, dict) else ""
            cap = obj.get("cap")
            offered = [c for c in cap if isinstance(c, str)] if isinstance(cap, list) else None
            out.append(
                Record(
                    ts=ts,
                    tool=obj.get("tool", "") or "",
                    command=cmd if isinstance(cmd, str) else "",
                    origin=obj.get("origin", "") or "",
                    session=obj.get("session", "") or "",
                    error=bool(obj.get("error")),
                    raw=obj,
                    offered=offered,
                )
            )
    return out, report


def make_window(days: int | None, records: Iterable[Record], label: str | None = None) -> Window:
    """Build a window ending at the newest record.

    Anchored on the DATA, not on wall clock: an audit log is usually read well
    after the run that produced it, and a clock-anchored window would silently
    return an empty set.
    """
    dated = [r.ts for r in records if r.ts is not None]
    end = max(dated) if dated else None
    if days is None:
        return Window(None, None, label or "all time")
    start = end - timedelta(days=days) if end else None
    if label:
        return Window(start, end, label)
    span = f"last {days}d"
    if start and end:
        span += f" ({start.date()}..{end.date()})"
    return Window(start, end, span)


def segments(command: str) -> list[str]:
    """Split a shell command into its pipeline/chain stages."""
    if not command:
        return []
    return [s.strip() for s in SPLIT_RE.split(command) if s.strip()]


def segments_with_context(command: str) -> list[tuple[str, bool]]:
    """Split into ``(segment, piped_in)`` pairs.

    ``piped_in`` marks a stage whose stdin comes from the previous stage. It is
    the difference between reading a file and paging someone else's output, and
    getting it wrong inflates the read-bypass rate by ~4x (measured: 1285 of
    1595 ``head``/``tail`` segments are pure pipe stages).
    """
    if not command:
        return []
    parts = re.split(r"(&&|\|\||;|\|)", command)
    out: list[tuple[str, bool]] = []
    piped = False
    for part in parts:
        tok = part.strip()
        if tok in ("&&", "||", ";"):
            piped = False
            continue
        if tok == "|":
            piped = True
            continue
        if tok:
            out.append((tok, piped))
        piped = False
    return out


def _head(segment: str) -> str:
    seg = segment.lstrip("( \t")
    for prefix in ("sudo ", "time ", "timeout "):
        if seg.startswith(prefix):
            seg = seg[len(prefix) :].lstrip()
    parts = seg.split()
    return parts[0] if parts else ""


def _is_redirect_write(segment: str) -> bool:
    """True for ``cat > f <<'EOF'`` and friends -- a WRITE, not a read.

    Found by hand-validating flagged regret pairs: heredoc writes were being
    counted as reads bypassing ``multi_file_read``, which is backwards. The
    tool was being blamed for calls that wrote files.
    """
    return bool(re.search(r"(?<![0-9<>])>{1,2}[^>]|<<", segment))


def _has_file_operand(segment: str) -> bool:
    """True if the segment names something to act on, vs. reading stdin."""
    toks = segment.split()[1:]
    for tok in toks:
        if tok.startswith("-"):
            continue
        if tok.lstrip("0123456789") == "" and tok:
            continue
        if tok.startswith(("<", ">", "$", "`")):
            continue
        return True
    return False


def classify_segment(segment: str, piped_in: bool = False) -> str | None:
    """Map one shell segment to a capability name, or None.

    ``piped_in`` marks a stage consuming another command's stdout. That is a
    FILTER, not a fetch: ``| head -60`` is not a file read, and ``| grep -v
    test`` is not a search. Counting either as a bypass indicted a specialist
    for a job it was never able to accept -- the exact mistake that once read
    88% instead of 50.9% on reads.

    Phrase rules run first so ``git diff | head`` classifies as diff.
    """
    if not segment:
        return None
    head = _head(segment)
    low = segment.lower()
    for name, spec in CAPABILITIES.items():
        for phrase in spec.get("phrases", ()):
            if phrase in low:
                return name
    for name, spec in CAPABILITIES.items():
        if head in spec["heads"]:
            if name == "search" and piped_in:
                return None
            if name == "read" and (piped_in or _is_redirect_write(segment) or not _has_file_operand(segment)):
                return None
            return name
    return None


@dataclass
class BypassRow:
    capability: str
    specialist: str | None
    bash_segments: int = 0
    missed_segments: int = 0
    specialist_calls: int = 0

    @property
    def total(self) -> int:
        return self.bash_segments + self.specialist_calls

    @property
    def bypass_segments(self) -> int:
        """Bash did the job while the specialist was on the table."""
        return self.bash_segments - self.missed_segments

    @property
    def bypass_rate(self) -> float | None:
        return (self.bypass_segments / self.total) if self.total else None

    @property
    def miss_rate(self) -> float | None:
        """Bash did the job while the specialist was never offered."""
        return (self.missed_segments / self.total) if self.total else None

    @property
    def tracked(self) -> bool:
        return self.missed_segments > 0


def bypass_table(records: Iterable[Record], window: Window) -> list[BypassRow]:
    rows = {name: BypassRow(name, spec["tool"]) for name, spec in CAPABILITIES.items()}
    tool_to_cap = {spec["tool"]: name for name, spec in CAPABILITIES.items() if spec["tool"]}
    for r in records:
        if not window.contains(r.ts):
            continue
        if r.tool == "bash":
            for seg, piped in segments_with_context(r.command):
                cap = classify_segment(seg, piped)
                if cap:
                    rows[cap].bash_segments += 1
                    if r.offered is not None and cap not in r.offered:
                        rows[cap].missed_segments += 1
        elif r.tool in tool_to_cap:
            rows[tool_to_cap[r.tool]].specialist_calls += 1
    return [row for row in rows.values() if row.total]


@dataclass
class Composition:
    calls: int = 0
    total_segments: int = 0
    chained: int = 0
    cd_prefixed: int = 0
    redundant_cd: int = 0
    per_day: dict[str, tuple[int, int]] = field(default_factory=dict)

    @property
    def avg_segments(self) -> float:
        return self.total_segments / self.calls if self.calls else 0.0

    @property
    def chained_rate(self) -> float:
        return self.chained / self.calls if self.calls else 0.0

    @property
    def cd_rate(self) -> float:
        return self.cd_prefixed / self.calls if self.calls else 0.0

    @property
    def redundant_cd_rate(self) -> float:
        return self.redundant_cd / self.calls if self.calls else 0.0


def composition(records: Iterable[Record], window: Window) -> Composition:
    """Segment/cd profile, plus the per-day cd series.

    The per-day series is the point. An aggregate cd rate is the exact number
    that once justified re-fixing a solved problem; the daily trend is what
    shows whether a shipped change moved anything.
    """
    comp = Composition()
    day_calls: Counter[str] = Counter()
    day_cd: Counter[str] = Counter()
    cwd_by_session: dict[str, str] = {}
    for r in records:
        if r.tool != "bash" or not window.contains(r.ts):
            continue
        segs = segments(r.command)
        if not segs:
            continue
        comp.calls += 1
        comp.total_segments += len(segs)
        if len(segs) > 1:
            comp.chained += 1
        day = r.ts.date().isoformat() if r.ts else "undated"
        day_calls[day] += 1
        m = CD_RE.match(segs[0])
        if m:
            comp.cd_prefixed += 1
            day_cd[day] += 1
            target = m.group("path")
            key = r.session or "<untagged>"
            if cwd_by_session.get(key) == target:
                comp.redundant_cd += 1
            cwd_by_session[key] = target
    comp.per_day = {d: (day_cd.get(d, 0), day_calls[d]) for d in sorted(day_calls)}
    return comp


@dataclass
class RegretPair:
    specialist: str
    capability: str
    command: str
    ts: str


def regret_pairs(records: list[Record], window: Window) -> list[RegretPair]:
    """Specialist immediately followed by bash doing the SAME job.

    The intent match is what makes this meaningful. Raw adjacency is dominated
    by edit-then-test and clear-then-resume, which are correct behaviour, not
    regret.
    """
    out: list[RegretPair] = []
    scoped = [r for r in records if window.contains(r.ts)]
    for prev, nxt in zip(scoped, scoped[1:], strict=False):
        intent = _REGRET_INTENT.get(prev.tool)
        if not intent or nxt.tool != "bash":
            continue
        if prev.session and nxt.session and prev.session != nxt.session:
            continue
        for seg, piped in segments_with_context(nxt.command):
            if classify_segment(seg, piped) == intent:
                out.append(RegretPair(prev.tool, intent, seg[:120], nxt.ts.isoformat() if nxt.ts else "?"))
                break
    return out


def filter_origin(records: Iterable[Record], origin: str | None) -> tuple[list[Record], int]:
    """Filter by origin, reporting how many records predate origin tagging.

    Origin tagging shipped at v296; earlier records carry no tag. Treating
    untagged as live would fold the test suite into the metrics, and the log
    already holds fixture pollution (no_such_tool x37, bash typos x13).
    """
    recs = list(records)
    untagged = sum(1 for r in recs if not r.origin)
    if not origin:
        return recs, untagged
    return [r for r in recs if r.origin == origin], untagged


def _pct(x: float | None) -> str:
    return "  n/a" if x is None else f"{100 * x:5.1f}%"


def render_report(
    records: list[Record],
    report: LoadReport,
    window: Window,
    origin: str | None = None,
    show_days: int = 10,
) -> str:
    scoped, untagged = filter_origin(records, origin)
    lines: list[str] = []
    lines.append(f"# tool-selection stats — window: {window}")
    lines.append(f"  source: {report.summary()}")
    if origin:
        lines.append(f"  origin filter: {origin!r}")
    coverage = (len(records) - untagged) / len(records) if records else 0.0
    lines.append(f"  origin coverage: {_pct(coverage).strip()} of records tagged ({untagged} untagged)")
    if coverage < 0.5:
        lines.append(
            "  WARNING: most records predate origin tagging (v296). Origin-filtered\n"
            "  figures below are drawn from a small recent sample — do NOT delete a\n"
            "  tool on them without recomputing on a larger tagged window."
        )
    in_window = [r for r in scoped if window.contains(r.ts)]
    lines.append(f"  records in window: {len(in_window)}")
    lines.append("")

    lines.append("## bypass — specialist vs bash, classified per segment")
    rows = sorted(bypass_table(scoped, window), key=lambda r: -(r.bypass_rate or 0))
    if not rows:
        lines.append("  (no classifiable activity in window)")
    else:
        lines.append(
            f"  {'capability':<10} {'specialist':<14} {'bash':>5} {'tool':>5} "
            f"{'bypass':>7} {'miss':>7}  n"
        )
        for row in rows:
            name = row.specialist or "(none)"
            flag = "  <- no specialist exists" if row.specialist is None else ""
            miss = _pct(row.miss_rate) if row.missed_segments else "      -"
            lines.append(
                f"  {row.capability:<10} {name:<14} {row.bash_segments:>5} "
                f"{row.specialist_calls:>5} {_pct(row.bypass_rate):>7} {miss:>7}  {row.total}{flag}"
            )
        untracked = sum(1 for r in in_window if r.tool == "bash" and not r.tracked)
        if untracked:
            lines.append(
                f"  miss column: '-' where no bash call carried an offer record.\n"
                f"  {untracked} bash call(s) in window predate offer tracking (v365), so\n"
                f"  bypass there still folds in calls the toolset never offered."
            )
    lines.append("")

    comp = composition(scoped, window)
    lines.append("## composition — why specialists lose")
    lines.append(f"  bash calls           {comp.calls}")
    lines.append(f"  segments/call        {comp.avg_segments:.2f}")
    lines.append(f"  chained (>1 segment) {_pct(comp.chained_rate).strip()}")
    lines.append(f"  cd-prefixed          {_pct(comp.cd_rate).strip()}")
    lines.append(f"  redundant cd         {_pct(comp.redundant_cd_rate).strip()}")
    if comp.per_day:
        lines.append("")
        lines.append(f"  cd-prefix rate by day (last {show_days}) — the windowing acceptance test:")
        for day in list(comp.per_day)[-show_days:]:
            cd, calls = comp.per_day[day]
            rate = cd / calls if calls else 0.0
            bar = "#" * int(round(rate * 30))
            lines.append(f"    {day}  {_pct(rate)}  n={calls:<5} {bar}")
    lines.append("")

    pairs = regret_pairs(scoped, window)
    lines.append("## regret — specialist then bash doing the same job (intent-matched)")
    if not pairs:
        lines.append("  none in window")
    else:
        by_tool = Counter(p.specialist for p in pairs)
        for tool, n in by_tool.most_common():
            lines.append(f"  {tool:<24} {n}")
        lines.append("")
        lines.append("  sample (hand-validate before acting):")
        for p in pairs[:10]:
            lines.append(f"    {p.ts[:19]}  {p.specialist} -> {p.command}")
    return "\n".join(lines)


def _default_log() -> Path:
    return Path.cwd() / ".ryu" / "audit.log"


def toolstats_report(
    log_path: str | Path | None = None,
    days: int | None = 7,
    origin: str | None = None,
) -> str:
    records, report = load_records(log_path or _default_log())
    if not records:
        return f"No audit records found at {log_path or _default_log()}"
    window = make_window(days, records)
    return render_report(records, report, window, origin=origin)


def main(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(
        prog="ryu-toolstats",
        description="Tool-selection telemetry over the audit log.",
    )
    ap.add_argument("--log", default=None, help="path to audit.log (default: ./.ryu/audit.log)")
    ap.add_argument(
        "--days",
        type=int,
        default=7,
        help="window size in days, anchored at the newest record (default: 7)",
    )
    ap.add_argument("--all-time", action="store_true", help="disable windowing (states so explicitly)")
    ap.add_argument("--origin", choices=["live", "test"], default=None, help="filter by origin tag")
    args = ap.parse_args(argv)
    print(toolstats_report(args.log, None if args.all_time else args.days, args.origin))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
