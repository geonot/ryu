#!/usr/bin/env python3
"""Harness A/B: isolate what *the harness* contributes, holding the model fixed.

Motivation
----------
SWE-bench measures ``model + harness`` jointly. A score of X% says nothing
about which half earned it, so it cannot answer the only question that
matters for a harness project: *does this machinery help?*

This runner replays an identical instance set across harness CONFIGURATIONS
with the model pinned, and reports paired deltas. Because the same model
sees the same problems, a difference is attributable to the harness.

Configurations are expressed as extra ``ryu-cli`` flags, so this measures
real end-to-end behaviour rather than a simulation.

Suggested arms
--------------
* ``baseline``  — default settings
* ``plan``      — ``--plan`` (read-only; upper bound on "can it even localize")
* ``gated``     — permission gating overhead
* ``jail``      — ``--sandbox jail``; does confinement break real work?

Roadmap-relevant arms once those land:
* full tool schemas vs. lazy/index-only (H2) — the decisive H2 experiment
* free/local model waterfall (H1) — work-per-dollar at $0
* cache-aware eviction vs. naive (H7)

Output is a paired table plus a per-instance matrix, so regressions are
visible per problem, not just in aggregate.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import statistics
import sys
import time
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from swebench_run import run_instance  # noqa: E402


def parse_arm(spec: str) -> tuple[str, list[str]]:
    """``name=--flag,--flag2`` → ("name", ["--flag", "--flag2"])."""
    if "=" not in spec:
        return spec, []
    name, _, rest = spec.partition("=")
    flags = [f for f in rest.split(",") if f]
    return name, flags


class OutDirBusy(RuntimeError):
    pass


def lock_outdir(outdir: Path) -> int:
    """Hold an exclusive flock on ``<outdir>/.lock`` for the life of the process.

    Two runs sharing an out dir spliced ``runs.jsonl`` mid-record and
    overwrote each other's predictions (task 22).
    """
    fd = os.open(outdir / ".lock", os.O_RDWR | os.O_CREAT, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        holder = os.pread(fd, 32, 0).decode(errors="replace").strip() or "?"
        os.close(fd)
        raise OutDirBusy(f"{outdir} is in use by pid {holder}") from None
    os.ftruncate(fd, 0)
    os.pwrite(fd, str(os.getpid()).encode(), 0)
    return fd


def bad_jsonl_lines(path: Path) -> list[int]:
    """1-based numbers of lines in *path* that are not one JSON object each."""
    if not path.exists():
        return []
    data = path.read_bytes()
    bad = []
    lines = data.split(b"\n")
    for n, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            ok = isinstance(json.loads(line), dict)
        except ValueError:
            ok = False
        if not ok or (n == len(lines) and data and not data.endswith(b"\n")):
            bad.append(n)
    return bad


def append_record(fd: int, rec: dict) -> None:
    """One ``write()`` on an O_APPEND fd: a concurrent writer cannot splice a line."""
    os.write(fd, (json.dumps(rec) + "\n").encode())


def main() -> int:
    ap = argparse.ArgumentParser(description="A/B harness configurations on identical instances")
    ap.add_argument(
        "--arm",
        action="append",
        required=True,
        help="NAME=--flag,--flag2 (repeatable). e.g. --arm baseline --arm plan=--plan --arm jail=--sandbox,jail",
    )
    ap.add_argument("--dataset", default="princeton-nlp/SWE-bench_Verified")
    ap.add_argument("--split", default="test")
    ap.add_argument("--limit", type=int, default=5)
    ap.add_argument("--repo", default="", help="pin to one repo (keeps grading to ONE image)")
    ap.add_argument("--instance", action="append", default=[])
    ap.add_argument("--timeout", type=int, default=900)
    ap.add_argument(
        "--repeats",
        type=int,
        default=1,
        help="runs per (arm,instance). >1 measures NON-DETERMINISM, "
        "which is essential: a single run cannot distinguish a "
        "harness effect from model sampling noise.",
    )
    ap.add_argument("--run-id", default=time.strftime("ab_%Y%m%dT%H%M%S"))
    ap.add_argument("--out", default="bench/results")
    ap.add_argument("--cache", default=str(Path.home() / ".cache" / "ryu-bench" / "repos"))
    args = ap.parse_args()

    arms = [parse_arm(a) for a in args.arm]
    outdir = Path(args.out) / args.run_id
    outdir.mkdir(parents=True, exist_ok=True)
    try:
        lock_fd = lock_outdir(outdir)
    except OutDirBusy as exc:
        print(f"refusing to start: {exc}", file=sys.stderr)
        return 3
    runs_path = outdir / "runs.jsonl"
    bad = bad_jsonl_lines(runs_path)
    if bad:
        print(f"refusing to start: {runs_path} is not valid JSONL (lines {bad})", file=sys.stderr)
        return 3
    clash = [a for a, _ in arms if (outdir / f"predictions.{a}.jsonl").exists()]
    if clash:
        print(f"refusing to start: {outdir} already has predictions for {clash}; use a new --run-id", file=sys.stderr)
        return 3

    try:
        from datasets import load_dataset
    except ImportError:
        print("pip install datasets", file=sys.stderr)
        return 2

    rows = [dict(r) for r in load_dataset(args.dataset, split=args.split)]
    if args.repo:
        rows = [r for r in rows if r["repo"] == args.repo]
    if args.instance:
        want = set(args.instance)
        rows = [r for r in rows if r["instance_id"] in want]
    if args.limit:
        rows = rows[: args.limit]
    if not rows:
        print("no instances selected", file=sys.stderr)
        return 2

    import tempfile

    root = Path(tempfile.mkdtemp(prefix="ryuab_"))
    cache = Path(args.cache)

    print(f"run_id={args.run_id}  arms={[a for a, _ in arms]}  instances={len(rows)}  repeats={args.repeats}")

    recs: list[dict] = []
    per_arm_preds: dict[str, list[dict]] = {a: [] for a, _ in arms}

    #: Write each record as it lands, not once at the end. A wall-clock timeout
    #: (the likeliest failure on a slow free model) used to discard every
    #: completed run with it, which for a budget-limited experiment means the
    #: spend buys nothing. Appending makes a killed run still analysable.
    runs_fd = os.open(runs_path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)

    for arm_name, flags in arms:
        for rep in range(args.repeats):
            for i, inst in enumerate(rows, 1):
                iid = inst["instance_id"]
                tag = f"{arm_name}[{rep}] {i}/{len(rows)} {iid}"
                print(f"  {tag} ... ", end="", flush=True)
                res, patch = run_instance(inst, root, cache, args.timeout, flags)
                rec = {"arm": arm_name, "rep": rep, **asdict(res)}
                recs.append(rec)
                append_record(runs_fd, rec)
                per_arm_preds[arm_name].append(
                    {
                        "instance_id": iid,
                        "model_name_or_path": f"ryu-{arm_name}",
                        "model_patch": patch,
                    }
                )
                print(
                    "EMPTY" if res.empty_patch else f"{res.files_changed}f/{res.patch_lines}L",
                    f" {res.wall_s:.0f}s api={res.api_calls}",
                )

    os.close(runs_fd)
    for arm_name, preds in per_arm_preds.items():
        p = outdir / f"predictions.{arm_name}.jsonl"
        p.write_text("\n".join(json.dumps(x) for x in preds))
    os.close(lock_fd)

    def agg(arm: str, key: str) -> float:
        v = [r[key] for r in recs if r["arm"] == arm]
        return round(statistics.mean(v), 2) if v else 0.0

    print("\n" + "=" * 78)
    print(f"{'arm':<14}{'patch%':>8}{'wall_s':>9}{'api':>7}{'tools':>7}{'outTok':>9}{'timeout':>9}")
    print("-" * 78)
    for arm_name, _ in arms:
        sub = [r for r in recs if r["arm"] == arm_name]
        n = len(sub)
        pr = sum(1 for r in sub if not r["empty_patch"]) / n * 100 if n else 0
        to = sum(1 for r in sub if r["timed_out"])
        print(
            f"{arm_name:<14}{pr:>7.0f}%{agg(arm_name, 'wall_s'):>9}"
            f"{agg(arm_name, 'api_calls'):>7}{agg(arm_name, 'tool_calls'):>7}"
            f"{agg(arm_name, 'output_tokens'):>9}{to:>9}"
        )
    print("=" * 78)

    print("\nper-instance patch produced (repeat 0):")
    ids = [r["instance_id"] for r in rows]
    hdr = "".join(f"{a[:9]:>11}" for a, _ in arms)
    print(f"{'instance':<34}{hdr}")
    for iid in ids:
        cells = ""
        for arm_name, _ in arms:
            m = [r for r in recs if r["arm"] == arm_name and r["instance_id"] == iid and r["rep"] == 0]
            cells += f"{('-' if not m else ('no' if m[0]['empty_patch'] else 'yes')):>11}"
        print(f"{iid[:33]:<34}{cells}")

    if args.repeats > 1:
        print("\nNON-DETERMINISM (same arm+instance, differing patch outcome across repeats):")
        flaky = 0
        for arm_name, _ in arms:
            for iid in ids:
                outs = {r["empty_patch"] for r in recs if r["arm"] == arm_name and r["instance_id"] == iid}
                if len(outs) > 1:
                    flaky += 1
                    print(f"  {arm_name:<12} {iid}")
        print(f"  flaky cells: {flaky}")
        print("  NOTE: any harness delta smaller than this noise floor is not a result.")

    print(f"\nartifacts: {outdir}")
    print("Grade each arm separately, then compare RESOLVE rates:")
    for arm_name, _ in arms:
        print(f"  --predictions_path {outdir}/predictions.{arm_name}.jsonl --run_id {args.run_id}_{arm_name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
