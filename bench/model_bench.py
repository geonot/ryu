#!/usr/bin/env python3
"""Model bench: score models on REAL task completion, holding the harness fixed.

Why this exists
---------------
``ryu_ai/modelrank.py`` probes price, speed and tool-calling with a cheap
battery (8 calls, ~$0.03 for 12 models). That battery has a known and fatal
ceiling: 11 of 12 models score 10.0/10 on it. It separates BROKEN from
WORKING, not GOOD from GREAT. Any claim that model A is better than model B
for agentic work cannot be sourced from it.

This runner closes that gap by measuring the only thing that actually
matters: does the model, driving the real Ryu loop, produce a patch that
solves a real bug.

Relationship to ``harness_ab.py``
---------------------------------
``harness_ab.py`` pins the MODEL and varies harness FLAGS, so a delta is
attributable to the harness. This is the exact inverse: it pins the harness
and varies the MODEL, so a delta is attributable to the model. Same instance
set, same flags, same prompts — only ``-m <model>`` changes.

The headline number
-------------------
Not "score". **Cost per solved instance.** A model that solves 40% at $0.02
is worth more to an agent loop than one that solves 45% at $1.50, and only a
denominator of *solved* (never *attempted*) expresses that.

Measurement is tri-state
------------------------
Carried over from a defect found building modelrank: a model that 429s or
times out has NOT "scored zero" — it is UNMEASURED. Recording infrastructure
failure as capability failure is how a ranking lies. Runs are therefore
bucketed solved / failed / unmeasured, and unmeasured runs are excluded from
rate denominators and reported separately.

Usage
-----
    python bench/model_bench.py \
        --model deepseek/deepseek-v4-flash \
        --model qwen/qwen3.8-27b \
        --repo django/django --limit 5 --repeats 2

Grading is deliberately NOT done here: this emits SWE-bench predictions files
per model, graded by the same official harness ``harness_ab.py`` uses. An
agent grading its own homework is worth nothing.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from swebench_run import run_instance  # noqa: E402

#: Run outcomes. UNMEASURED is not a score — see module docstring.
SOLVED = "solved"
FAILED = "failed"
UNMEASURED = "unmeasured"

#: Substrings in an error/stop_reason that indicate INFRASTRUCTURE failure
#: rather than model incapability. These must never be graded as "the model
#: could not do it".
_INFRA_MARKERS = (
    "429",
    "rate limit",
    "rate_limit",
    "502",
    "503",
    "504",
    "overloaded",
    "no endpoints",
    "provider returned error",
    "provider error",
    "insufficient credits",
    "connection",
    "timed out waiting",
    "setup:",
    # OpenRouter reports upstream failures IN-BAND (HTTP 200, choices=None),
    # which surfaced as this opaque Python traceback. In run hype1 it made
    # qwen/qwen3.8-27b look like a 0/7 model when the provider was 504ing.
    # Kept as a marker so historical runs reclassify correctly.
    "'nonetype' object is not subscriptable",
    "api_error",
)


def classify(res) -> tuple[str, str]:
    """Bucket one run as solved / failed / unmeasured.

    Returns ``(bucket, reason)``. "Solved" here means "produced a non-empty,
    non-test-touching patch" — a NECESSARY condition graded properly later by
    the official harness, not a sufficient one. It is deliberately named
    ``produced_patch`` in the output to avoid overclaiming.
    """
    err = f"{getattr(res, 'error', '')} {getattr(res, 'stop_reason', '')}".lower()
    if any(m in err for m in _INFRA_MARKERS):
        return UNMEASURED, (getattr(res, "error", "") or getattr(res, "stop_reason", ""))[:120]
    if getattr(res, "timed_out", False):
        # A timeout is ambiguous: slow model or hard problem. Bucketing it as
        # a capability failure would penalise slow-but-correct models, so it
        # is called out separately rather than silently graded.
        return UNMEASURED, "timed out"
    if getattr(res, "empty_patch", True):
        return FAILED, "empty patch"
    return SOLVED, ""


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Score models on real task completion, harness held fixed"
    )
    ap.add_argument(
        "--model",
        action="append",
        required=True,
        help="Model id to test (repeatable). Passed to ryu-cli as -m.",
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
        help="runs per (model,instance). >1 measures NON-DETERMINISM. A single "
        "run cannot distinguish a model effect from sampling noise; with "
        "repeats=1 the spread column is meaningless and is reported as n/a.",
    )
    ap.add_argument(
        "--backend",
        default="openrouter",
        help="ryu-cli backend for every model (default: openrouter). Without "
        "this, `-m deepseek/...` runs against whatever backend is configured "
        "and 404s — the model id namespace is backend-specific.",
    )
    ap.add_argument(
        "--budget",
        type=float,
        default=0.0,
        help="Abort before starting a run that would push measured spend past "
        "this USD figure. 0 disables. Spend is read from real per-run cost, "
        "so this is a HARD stop, not an estimate.",
    )
    ap.add_argument(
        "--flags",
        default="",
        help="extra ryu-cli flags applied to EVERY model, comma separated. "
        "Held constant so deltas stay attributable to the model.",
    )
    ap.add_argument("--run-id", default=time.strftime("model_%Y%m%dT%H%M%S"))
    ap.add_argument("--out", default="bench/results")
    ap.add_argument("--cache", default=str(Path.home() / ".cache" / "ryu-bench" / "repos"))
    args = ap.parse_args()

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

    common = [f for f in args.flags.split(",") if f]
    outdir = Path(args.out) / args.run_id
    outdir.mkdir(parents=True, exist_ok=True)
    import tempfile

    root = Path(tempfile.mkdtemp(prefix="ryumodel_"))
    cache = Path(args.cache)

    print(
        f"run_id={args.run_id}  models={args.model}  instances={len(rows)}  "
        f"repeats={args.repeats}  backend={args.backend}  "
        f"budget={f'${args.budget:.2f}' if args.budget else 'none'}  "
        f"common_flags={common or 'none'}"
    )

    recs: list[dict] = []
    per_model_preds: dict[tuple[str, int], list[dict]] = {
        (m, rep): [] for m in args.model for rep in range(args.repeats)
    }
    spent = 0.0
    aborted = False

    for model in args.model:
        if aborted:
            break
        flags = ["-m", model, "--backend", args.backend, *common]
        for rep in range(args.repeats):
            if aborted:
                break
            for i, inst in enumerate(rows, 1):
                # Hard budget stop, checked against REAL measured spend rather
                # than an estimate. Stops BEFORE starting a run that could
                # exceed the cap, so the cap is never blown by the run that
                # discovers it.
                if args.budget and spent >= args.budget:
                    print(f"\n  BUDGET STOP: ${spent:.4f} >= ${args.budget:.2f} cap")
                    aborted = True
                    break
                iid = inst["instance_id"]
                print(f"  {model}[{rep}] {i}/{len(rows)} {iid} ... ", end="", flush=True)
                res, patch = run_instance(inst, root, cache, args.timeout, flags)
                spent += res.cost_usd or 0.0
                bucket, reason = classify(res)
                rec = {"model": model, "rep": rep, "bucket": bucket, "reason": reason, **asdict(res)}
                recs.append(rec)
                # Key predictions by (model, rep). SWE-bench keys on
                # instance_id, so writing every repeat into ONE file makes
                # reps collide and silently drops all but one — destroying
                # the non-determinism signal repeats exist to measure.
                # Observed in run hype1: pytest-5262 produced a 482B patch on
                # rep 0 and a 552B patch on rep 1; pytest-10081 produced 778B
                # on rep 0 and nothing on rep 1.
                per_model_preds[(model, rep)].append(
                    {
                        "instance_id": iid,
                        "model_name_or_path": f"ryu-{model.replace('/', '_')}-rep{rep}",
                        "model_patch": patch,
                    }
                )
                tag = {
                    SOLVED: f"{res.files_changed}f/{res.patch_lines}L",
                    FAILED: "EMPTY",
                    UNMEASURED: f"UNMEASURED({reason[:40]})",
                }[bucket]
                print(
                    f"{tag}  {res.wall_s:.0f}s api={res.api_calls} "
                    f"${res.cost_usd:.4f}  (run total ${spent:.4f})"
                )

    (outdir / "runs.jsonl").write_text("\n".join(json.dumps(r) for r in recs))
    for (model, rep), preds in per_model_preds.items():
        if not preds:
            continue
        p = outdir / f"predictions.{model.replace('/', '_')}.rep{rep}.jsonl"
        p.write_text("\n".join(json.dumps(x) for x in preds))

    print(f"\nwrote {outdir}/runs.jsonl and per-model predictions")
    print(f"measured spend: ${spent:.4f}\n")
    print(summarise(recs, args.repeats))
    print(
        "\nNOTE: 'patch' counts a non-empty, non-test-touching diff — a NECESSARY\n"
        "condition, not a solve. Grade the predictions files with the official\n"
        "SWE-bench harness for real resolve rates."
    )
    return 0


def summarise(recs: list[dict], repeats: int = 1) -> str:
    """Per-model table. Cost per patch is the headline, not raw rate."""
    models = list(dict.fromkeys(r["model"] for r in recs))
    lines = [
        "Model bench — harness fixed, model varied",
        "",
        f"  {'Model':<34} {'Patch':>7} {'Rate':>7} {'Unmeas':>7} {'$/run':>8} "
        f"{'$/patch':>9} {'API':>5} {'Wall':>7} {'Spread':>7}",
        "  " + "-" * 100,
    ]
    for m in models:
        rs = [r for r in recs if r["model"] == m]
        unmeasured = [r for r in rs if r["bucket"] == UNMEASURED]
        graded = [r for r in rs if r["bucket"] != UNMEASURED]
        solved = [r for r in graded if r["bucket"] == SOLVED]

        # Denominator EXCLUDES unmeasured runs: infrastructure failure is not
        # model failure. If nothing was gradeable, there is no rate at all.
        if not graded:
            lines.append(
                f"  {m:<34} {'—':>7} {'—':>7} {len(unmeasured):>7} {'—':>8} "
                f"{'—':>9} {'—':>5} {'—':>7} {'—':>7}   NO GRADEABLE RUNS"
            )
            continue

        rate = len(solved) / len(graded)
        cost = sum(r.get("cost_usd", 0) or 0 for r in graded)
        cost_per_run = cost / len(graded)
        cost_per_patch = (cost / len(solved)) if solved else float("inf")
        api = statistics.mean([r.get("api_calls", 0) or 0 for r in graded])
        wall = statistics.mean([r.get("wall_s", 0) or 0 for r in graded])

        # Spread across repeats is the honest non-determinism signal. With a
        # single run there is nothing to spread, so say so instead of printing
        # a fake 0.00.
        if repeats > 1:
            per_rep = []
            for rep in {r["rep"] for r in graded}:
                sub = [r for r in graded if r["rep"] == rep]
                if sub:
                    per_rep.append(sum(1 for r in sub if r["bucket"] == SOLVED) / len(sub))
            spread = f"{max(per_rep) - min(per_rep):.2f}" if len(per_rep) > 1 else "n/a"
        else:
            spread = "n/a"

        cpp = "—" if cost_per_patch == float("inf") else f"{cost_per_patch:.3f}"
        lines.append(
            f"  {m:<34} {len(solved):>3}/{len(graded):<3} {rate:>6.0%} "
            f"{len(unmeasured):>7} {cost_per_run:>8.4f} {cpp:>9} "
            f"{api:>5.1f} {wall:>6.0f}s {spread:>7}"
        )

    lines += [
        "",
        "  Rate    = patches / GRADEABLE runs (unmeasured runs excluded from denominator)",
        "  Unmeas  = runs lost to rate limits / infra / timeouts — NOT model failures",
        "  $/patch = the number that actually matters for agent economics",
        "  Spread  = max-min patch rate across repeats; n/a unless --repeats > 1",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    raise SystemExit(main())
