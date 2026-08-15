#!/usr/bin/env python3
"""SWE-bench prediction generator for Ryu.

Produces a `predictions.jsonl` in the exact schema the official SWE-bench
harness expects::

    {"instance_id": ..., "model_name_or_patch": ..., "model_patch": "<diff>"}

Evaluation is deliberately NOT done here. Generation (running the agent) and
evaluation (running the repo's tests in a pinned container) are separate
concerns with different dependencies; conflating them is how harnesses end
up unable to reproduce their own numbers. Evaluate with::

    python -m swebench.harness.run_evaluation \
        --dataset_name princeton-nlp/SWE-bench_Verified \
        --predictions_path bench/results/<run>/predictions.jsonl \
        --run_id <run> --max_workers 4

Design notes
------------
* **Each instance runs in a throwaway git clone at ``base_commit``.** No
  shared state between instances; a crash cannot contaminate a neighbour.
* **The patch is extracted with ``git diff``**, never from agent narration.
  The agent is not asked to emit a diff — asking a model to reproduce its
  own edits as a patch is a well-known source of phantom results.
* **``test_patch`` files are reverted before diffing.** If the agent edits a
  test to make it pass, that edit is discarded — otherwise the harness would
  reward cheating.
* **Cost/latency are recorded per instance** from Ryu's own trace file, so a
  run yields a cost curve, not just a score.

Known limitation: Ryu's ``claude-code`` backend currently misreports
``input_tokens`` (observed: 1-3 on multi-thousand-token prompts) and
``cost`` (always 0.0). Token/cost columns from that backend are unusable
until that is fixed. Wall-clock latency IS reliable. See task 14.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

DEFAULT_DATASET = "princeton-nlp/SWE-bench_Verified"

PROMPT = """You are fixing a bug in the {repo} repository.

<problem_statement>
{problem_statement}
</problem_statement>

The repository is checked out at {workdir} at the relevant commit.

Instructions:
- Investigate the code, find the root cause, and fix it by editing source files.
- Do NOT modify any test files. Tests will be supplied separately to grade you.
- Do NOT create new files unless the fix genuinely requires it.
- Keep the change minimal and targeted. Do not reformat unrelated code.
- When you are confident the fix is complete, stop. Do not commit.
"""


@dataclass
class InstanceResult:
    instance_id: str
    repo: str
    ok: bool                      # agent ran to completion without harness error
    empty_patch: bool
    stop_reason: str = ""         # from the agent's JSON envelope
    truncated: bool = False       # hit a step cap -> work may be incomplete
    exit_code: int | None = None
    patch_lines: int = 0
    files_changed: int = 0
    wall_s: float = 0.0
    api_calls: int = 0
    tool_calls: int = 0
    api_wall_s: float = 0.0
    output_tokens: int = 0
    cost_usd: float = 0.0
    tools_used: dict[str, int] = field(default_factory=dict)
    error: str = ""
    timed_out: bool = False


def sh(cmd: list[str], cwd: Path | None = None, timeout: int = 300) -> subprocess.CompletedProcess:
    return subprocess.run(
        cmd, cwd=cwd, timeout=timeout,
        capture_output=True, text=True,
    )


def prepare_repo(inst: dict[str, Any], root: Path, cache: Path) -> Path:
    """Clone (from a local mirror cache) and hard-reset to base_commit."""
    repo = inst["repo"]
    url = f"https://github.com/{repo}.git"
    mirror = cache / repo.replace("/", "__")
    if not mirror.exists():
        mirror.parent.mkdir(parents=True, exist_ok=True)
        r = sh(["git", "clone", "--bare", url, str(mirror)], timeout=1800)
        if r.returncode != 0:
            raise RuntimeError(f"clone failed for {repo}: {r.stderr[-400:]}")

    work = root / inst["instance_id"]
    if work.exists():
        shutil.rmtree(work)
    r = sh(["git", "clone", "--shared", str(mirror), str(work)], timeout=600)
    if r.returncode != 0:
        raise RuntimeError(f"worktree clone failed: {r.stderr[-400:]}")
    r = sh(["git", "checkout", "-f", inst["base_commit"]], cwd=work, timeout=300)
    if r.returncode != 0:
        raise RuntimeError(f"checkout {inst['base_commit'][:10]} failed: {r.stderr[-400:]}")
    sh(["git", "clean", "-fdx"], cwd=work)
    return work


def test_files_in_patch(test_patch: str) -> list[str]:
    """Paths touched by the grading test_patch — agent edits here are discarded."""
    out = []
    for line in test_patch.splitlines():
        if line.startswith(("--- a/", "+++ b/")):
            p = line[6:].strip()
            if p and p != "/dev/null":
                out.append(p)
    return sorted(set(out))


# Artifacts the harness/agent creates inside the worktree that must never
# reach the prediction patch. Discovered the hard way: `git add -A` swept
# Ryu's own .ryu/ trace+audit files into the first smoke-test patch, turning
# a 1-file/3-line fix into a reported "3 files / 36 lines".
HARNESS_ARTIFACTS = (".ryu/", ".ryu", "__pycache__/", ".pytest_cache/")


def _is_artifact(path: str) -> bool:
    return (
        path == ".ryu"
        or path.startswith((".ryu/", "__pycache__/", ".pytest_cache/"))
        or "/__pycache__/" in f"/{path}"
    )


def extract_patch(work: Path, protected: list[str]) -> str:
    """git diff of agent edits only.

    Excludes (a) files owned by the grading test_patch, so an agent that edits
    a test to make it pass gets no credit, and (b) harness/agent artifacts such
    as .ryu/ telemetry, which are not part of the solution.
    """
    for p in protected:
        sh(["git", "checkout", "--", p], cwd=work)

    # Stage everything, then unstage what must not be graded. Staging is what
    # lets a legitimately-new source file appear in the diff.
    sh(["git", "add", "-A"], cwd=work)

    staged = sh(["git", "diff", "--cached", "--name-only"], cwd=work, timeout=120).stdout.split()
    drop = [p for p in staged if _is_artifact(p)] + [p for p in protected if p in staged]
    for p in sorted(set(drop)):
        sh(["git", "reset", "-q", "HEAD", "--", p], cwd=work)
        sh(["git", "checkout", "--", p], cwd=work)

    r = sh(["git", "diff", "--cached", "--no-color"], cwd=work, timeout=120)
    return r.stdout or ""


def read_trace(work: Path) -> dict[str, Any]:
    """Pull per-instance telemetry out of Ryu's own trace file."""
    tdir = work / ".ryu" / "trace"
    if not tdir.exists():
        return {}
    files = sorted(tdir.glob("*.jsonl"))
    if not files:
        return {}
    api_calls = tool_calls = out_tok = 0
    api_wall = cost = 0.0
    tools: dict[str, int] = {}
    for f in files:
        for line in f.read_text(errors="ignore").splitlines():
            try:
                e = json.loads(line)
            except Exception:
                continue
            k = e.get("kind")
            if k == "api_call":
                api_calls += 1
                api_wall += e.get("duration_s", 0) or 0
                out_tok += e.get("output_tokens", 0) or 0
                cost += e.get("cost", 0) or 0
            elif k == "tool_call":
                tool_calls += 1
                n = e.get("name", "?")
                tools[n] = tools.get(n, 0) + 1
    return {
        "api_calls": api_calls, "tool_calls": tool_calls,
        "api_wall_s": round(api_wall, 1), "output_tokens": out_tok,
        "cost_usd": round(cost, 6), "tools_used": tools,
    }


def run_instance(inst: dict[str, Any], root: Path, cache: Path,
                 timeout: int, extra_args: list[str]) -> tuple[InstanceResult, str]:
    iid = inst["instance_id"]
    res = InstanceResult(instance_id=iid, repo=inst["repo"], ok=False, empty_patch=True)
    t0 = time.time()
    try:
        work = prepare_repo(inst, root, cache)
    except Exception as e:
        res.error = f"setup: {e}"
        res.wall_s = round(time.time() - t0, 1)
        return res, ""

    prompt = PROMPT.format(
        repo=inst["repo"],
        problem_statement=inst["problem_statement"].strip(),
        workdir=str(work),
    )

    # Instance isolation relies on Config.data_root defaulting to
    # ``Path.cwd() / ".ryu"`` (config.py:410) and the agent being launched with
    # cwd=work. There is deliberately NO env override: adding one would be a
    # second source of truth. The recorded `test_isolation_data_root` pitfall
    # says chdir alone does not isolate an in-process Config — but here each
    # instance is a fresh subprocess, so cwd binding is sufficient and each
    # instance gets its own memory/tasks/trace store under <work>/.ryu.
    env = dict(os.environ)

    # --format json gives a machine-readable envelope and a real exit code, so
    # the runner no longer has to INFER success from patch presence (the vanity
    # metric trap documented in README §4).
    cmd = ["ryu-cli", "--format", "json", *extra_args, "-x", prompt]
    try:
        proc = subprocess.run(
            cmd, cwd=work, env=env, timeout=timeout,
            capture_output=True, text=True, stdin=subprocess.DEVNULL,
        )
        res.exit_code = proc.returncode
        res.ok = proc.returncode == 0
        try:
            env_json = json.loads(proc.stdout[proc.stdout.index("{"):])
            res.stop_reason = env_json.get("stop_reason", "")
            res.truncated = bool(env_json.get("truncated"))
            if env_json.get("error"):
                res.error = str(env_json["error"])[-500:]
        except (ValueError, KeyError):
            if proc.returncode != 0:
                res.error = (proc.stderr or proc.stdout)[-500:]
    except subprocess.TimeoutExpired:
        res.timed_out = True
        res.stop_reason = "wall_timeout"
        res.error = f"agent timeout after {timeout}s"
    except Exception as e:
        res.error = f"run: {type(e).__name__}: {e}"

    patch = ""
    try:
        patch = extract_patch(work, test_files_in_patch(inst.get("test_patch", "")))
    except Exception as e:
        res.error = (res.error + f" | patch: {e}").strip(" |")

    res.empty_patch = not patch.strip()
    res.patch_lines = len(patch.splitlines())
    res.files_changed = sum(1 for ln in patch.splitlines() if ln.startswith("diff --git"))
    for k, v in read_trace(work).items():
        setattr(res, k, v)
    res.wall_s = round(time.time() - t0, 1)
    return res, patch


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate SWE-bench predictions with Ryu")
    ap.add_argument("--dataset", default=DEFAULT_DATASET)
    ap.add_argument("--split", default="test")
    ap.add_argument("--limit", type=int, default=5, help="number of instances (0=all)")
    ap.add_argument("--instance", action="append", default=[], help="specific instance_id(s)")
    ap.add_argument("--repo", default="", help="filter to a single repo, e.g. django/django")
    ap.add_argument("--timeout", type=int, default=1200, help="per-instance wall-clock timeout (s)")
    ap.add_argument("--max-turns", type=int, default=40,
                    help="step cap per instance (default 40). Published agent "
                         "benchmarks always state one; a wall-clock timeout is "
                         "not a substitute because it is machine-dependent.")
    ap.add_argument("--run-id", default=time.strftime("run_%Y%m%dT%H%M%S"))
    ap.add_argument("--model-name", default="ryu")
    ap.add_argument("--out", default="bench/results")
    ap.add_argument("--cache", default=str(Path.home() / ".cache" / "ryu-bench" / "repos"))
    ap.add_argument("--workdir", default="", help="scratch dir (default: temp)")
    ap.add_argument("--ryu-arg", action="append", default=[],
                    help="extra arg passed to ryu-cli (repeatable), e.g. --ryu-arg=--plan")
    args = ap.parse_args()

    try:
        from datasets import load_dataset
    except ImportError:
        print("pip install datasets", file=sys.stderr)
        return 2

    ds = load_dataset(args.dataset, split=args.split)
    rows = [dict(r) for r in ds]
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

    outdir = Path(args.out) / args.run_id
    outdir.mkdir(parents=True, exist_ok=True)
    root = Path(args.workdir) if args.workdir else Path(tempfile.mkdtemp(prefix="ryubench_"))
    root.mkdir(parents=True, exist_ok=True)
    cache = Path(args.cache)

    print(f"run_id={args.run_id}  instances={len(rows)}  workdir={root}")
    print(f"results -> {outdir}\n")

    preds = outdir / "predictions.jsonl"
    meta = outdir / "instances.jsonl"
    results: list[InstanceResult] = []

    with preds.open("w") as fp, meta.open("w") as fm:
        for i, inst in enumerate(rows, 1):
            iid = inst["instance_id"]
            print(f"[{i}/{len(rows)}] {iid} ... ", end="", flush=True)
            ryu_args = [*args.ryu_arg, "--max-turns", str(args.max_turns)]
            res, patch = run_instance(inst, root, cache, args.timeout, ryu_args)
            results.append(res)
            fp.write(json.dumps({
                "instance_id": iid,
                "model_name_or_path": args.model_name,
                "model_patch": patch,
            }) + "\n")
            fp.flush()
            fm.write(json.dumps(asdict(res)) + "\n")
            fm.flush()
            status = ("TIMEOUT" if res.timed_out else
                      "CAPPED" if res.truncated else
                      "EMPTY" if res.empty_patch else
                      f"patch {res.files_changed}f/{res.patch_lines}L")
            print(f"{status}  {res.wall_s:.0f}s  api={res.api_calls} tools={res.tool_calls}")

    n = len(results)
    nonempty = sum(1 for r in results if not r.empty_patch)
    timeouts = sum(1 for r in results if r.timed_out)
    errs = sum(1 for r in results if r.error and not r.timed_out)
    wall = sum(r.wall_s for r in results)
    tools: dict[str, int] = {}
    for r in results:
        for k, v in r.tools_used.items():
            tools[k] = tools.get(k, 0) + v

    summary = {
        "run_id": args.run_id,
        "dataset": args.dataset,
        "n": n,
        "patch_generated": nonempty,
        "patch_rate": round(nonempty / n, 3) if n else 0,
        "timeouts": timeouts,
        "truncated_by_cap": sum(1 for r in results if r.truncated),
        "stop_reasons": dict(sorted(collections.Counter(
            r.stop_reason for r in results if r.stop_reason).items())),
        "harness_errors": errs,
        "wall_s_total": round(wall, 1),
        "wall_s_mean": round(wall / n, 1) if n else 0,
        "api_calls_mean": round(sum(r.api_calls for r in results) / n, 1) if n else 0,
        "tool_calls_mean": round(sum(r.tool_calls for r in results) / n, 1) if n else 0,
        "cost_usd_total": round(sum(r.cost_usd for r in results), 4),
        "tool_histogram": dict(sorted(tools.items(), key=lambda kv: -kv[1])),
        "note": "patch_rate is NOT resolve rate. Run swebench.harness.run_evaluation to grade.",
    }
    (outdir / "summary.json").write_text(json.dumps(summary, indent=2))

    print("\n" + "=" * 60)
    print(f"instances          : {n}")
    print(f"patch generated    : {nonempty}/{n} ({summary['patch_rate']*100:.0f}%)")
    print(f"timeouts / errors  : {timeouts} / {errs}")
    print(f"wall mean          : {summary['wall_s_mean']}s   total {wall/60:.1f}min")
    print(f"api/tool per inst  : {summary['api_calls_mean']} / {summary['tool_calls_mean']}")
    if tools:
        top = ", ".join(f"{k}×{v}" for k, v in list(summary["tool_histogram"].items())[:8])
        print(f"tools              : {top}")
    print("=" * 60)
    print("\nNEXT — grade the predictions (needs Docker or Podman socket):")
    print(f"  python -m swebench.harness.run_evaluation \\\n"
          f"      --dataset_name {args.dataset} \\\n"
          f"      --predictions_path {preds} \\\n"
          f"      --run_id {args.run_id} --max_workers 4")
    return 0


if __name__ == "__main__":
    sys.exit(main())
