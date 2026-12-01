"""ryu-eval — regression eval harness entry point.

Runs the deterministic tool-loop eval scenarios in ``tests/eval/``.  This is
the guardrail for self-modification: it proves the *loop* still works end to
end (send -> tool_use -> tool_result -> send) after an edit to core.py,
tools.py, or agents.py — hermetically, offline, in a few seconds.

Usage:
    ryu-eval            # run the eval suite
    ryu-eval -v         # extra pytest args pass through

Exit code is pytest's exit code (0 = all scenarios pass).
"""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path


def find_eval_dir() -> Path | None:
    """Locate tests/eval relative to the installed package (repo checkout)."""
    repo_root = Path(__file__).resolve().parent.parent
    cand = repo_root / "tests" / "eval"
    if cand.is_dir():
        return cand
    cwd_cand = Path.cwd() / "tests" / "eval"
    if cwd_cand.is_dir():
        return cwd_cand
    return None


def run_evals(extra_args: list[str] | None = None, timeout: int = 120) -> tuple[int, str]:
    """Run the eval suite; return (returncode, combined output).

    Returns (0, ...) on success.  A missing pytest or missing eval dir is
    reported as a *skip* (rc 0 with a notice) so `finish` outside a dev
    environment does not hard-fail — the guardrail only binds where the
    suite exists.
    """
    eval_dir = find_eval_dir()
    if eval_dir is None:
        return 0, "ryu-eval: tests/eval not found (not a repo checkout) — skipped"
    # find_spec, not import: importing pytest into a live ryu process is what
    # made the pre-57b audit rule tag every later live call ``test``.
    if importlib.util.find_spec("pytest") is None:
        return 0, "ryu-eval: pytest not installed — skipped"
    cmd = [sys.executable, "-m", "pytest", str(eval_dir), "-q", *(extra_args or [])]
    try:
        proc = subprocess.run(
            cmd,
            cwd=eval_dir.parent.parent,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return 1, f"ryu-eval: timed out after {timeout}s"
    out = (proc.stdout or "") + (proc.stderr or "")
    return proc.returncode, out.strip()


def main() -> None:
    rc, out = run_evals(sys.argv[1:])
    print(out)
    sys.exit(rc)


if __name__ == "__main__":
    main()
