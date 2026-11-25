"""Dependency-aware workflows: a DAG of local commands and cross-project dispatches.

ryu already has the two halves that make orchestration possible: sibling
terminals are addressable by project (:mod:`ryu_ai.projects`), and the fleet
ledger (:mod:`ryu_ai.fleet`) remembers what was handed out. What was missing is
the *plan*: a way to say "do this, then that, and only if the first actually
landed" across several projects, and to run it from inside a terminal.

This module is that plan and its executor. It is deliberately native to ryu
rather than a dependency on the standalone ``orchestration`` package: a ryu
install must work on a machine that has never heard of that package, and the
step bodies need ryu's own socket resolution, not a reimplementation of it.

A step is **exactly one** of two things
---------------------------------------
``command``
    An argv list, executed without a shell. No quoting rules, no globbing, and
    no way for a prompt-shaped string to become a shell injection.
``project`` + ``prompt``
    A hand-off to another ryu terminal, which runs the prompt as its own turn
    under its own permission gate.

Failure semantics are the point of the DAG: a step whose dependency did not
succeed is ``skipped`` and never runs. That is what makes dispatch safe — a
refused hand-off cannot be followed by downstream work that confidently builds
on instructions the peer never received.

Ordering is a pure function of the graph
----------------------------------------
Ready steps are taken alphabetically (Kahn's algorithm over a heap), so a plan
and a dry-run of it are reproducible and diffable. Definition order in the YAML
file does not affect execution order.
"""

from __future__ import annotations

import heapq
import subprocess
import time
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

import yaml

__all__ = [
    "Plan",
    "PlanError",
    "RunReport",
    "Step",
    "StepResult",
    "StepStatus",
    "WorkflowError",
    "describe_plan",
    "list_workflows",
    "load_workflow",
    "parse_workflow",
    "record_dispatches",
    "render_plan",
    "render_overview",
    "resolve_workflow_file",
    "run_plan",
    "workflow_dir",
]

_STEP_KEYS = frozenset({"name", "command", "project", "prompt", "depends_on", "retries", "timeout"})
#: Trim command output kept in a report to the tail, in characters. A view or a
#: tool result needs to see why a step failed, not the whole build log.
_DETAIL_TAIL = 2000


class WorkflowError(Exception):
    """Base class for every workflow failure that is the user's to fix."""


class PlanError(WorkflowError):
    """A workflow definition is structurally invalid."""


class StepStatus(str, Enum):
    """Terminal state of one step after a run."""

    SUCCEEDED = "succeeded"
    FAILED = "failed"
    SKIPPED = "skipped"


def _tail(text: str, limit: int = _DETAIL_TAIL) -> str:
    """Last *limit* characters of *text*, on a line boundary when possible."""
    text = text.strip()
    if len(text) <= limit:
        return text
    return "…" + text[-limit:]


@dataclass(frozen=True)
class Step:
    """One unit of work in a plan.

    ``run`` returns a short detail string (command output tail, or the dispatch
    receipt) that is recorded in the report. Raising any exception marks the
    attempt as failed; ``retries`` counts *extra* attempts, so a step runs at
    most ``retries + 1`` times.
    """

    name: str
    run: Callable[[], str]
    depends_on: tuple[str, ...] = ()
    retries: int = 0
    #: True when the body hands a prompt to another terminal. Kept as data, not
    #: inferred, so a plan can be described without executing any of it.
    is_dispatch: bool = False
    #: For dispatch steps: who the prompt went to and what it said. Kept on the
    #: step so a run can record it in the fleet ledger without re-parsing the
    #: file — "did that hand-off land?" must be answerable after the peer exits.
    target: str = ""
    prompt: str = ""

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("step name must be a non-empty string")
        if self.retries < 0:
            raise ValueError(f"step {self.name!r}: retries must be >= 0")
        if self.name in self.depends_on:
            raise ValueError(f"step {self.name!r} cannot depend on itself")
        if len(set(self.depends_on)) != len(self.depends_on):
            raise ValueError(f"step {self.name!r}: depends_on contains duplicates")


@dataclass(frozen=True)
class StepResult:
    """Outcome of one step, including how many attempts it consumed."""

    name: str
    status: StepStatus
    attempts: int
    detail: str = ""
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "status": self.status.value,
            "attempts": self.attempts,
            "detail": self.detail,
            "error": self.error,
        }


@dataclass
class RunReport:
    """Every step result for one run, keyed by step name in execution order."""

    results: dict[str, StepResult] = field(default_factory=dict)
    started: float = field(default_factory=time.time)
    elapsed: float = 0.0

    @property
    def ok(self) -> bool:
        """True when every step succeeded (skips count as not-ok)."""
        return all(r.status is StepStatus.SUCCEEDED for r in self.results.values())

    @property
    def failures(self) -> tuple[StepResult, ...]:
        return tuple(r for r in self.results.values() if r.status is StepStatus.FAILED)

    @property
    def skipped(self) -> tuple[StepResult, ...]:
        return tuple(r for r in self.results.values() if r.status is StepStatus.SKIPPED)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "elapsed": round(self.elapsed, 3),
            "steps": [r.to_dict() for r in self.results.values()],
        }

    def render(self) -> str:
        """One line per step, in execution order — the shape a terminal reads."""
        if not self.results:
            return "No steps ran."
        width = max(len(name) for name in self.results)
        marks = {StepStatus.SUCCEEDED: "✓", StepStatus.FAILED: "✗", StepStatus.SKIPPED: "·"}
        lines = []
        for result in self.results.values():
            line = f"  {marks[result.status]} {result.name:<{width}}  {result.status.value}"
            if result.attempts > 1:
                line += f"  ({result.attempts} attempts)"
            if result.error:
                line += f"  — {result.error}"
            lines.append(line)
        done = sum(1 for r in self.results.values() if r.status is StepStatus.SUCCEEDED)
        lines.append(f"\n{done}/{len(self.results)} steps succeeded in {self.elapsed:.1f}s")
        return "\n".join(lines)


class Plan:
    """A validated, acyclic collection of named steps.

    Construction is eager: duplicate names, unknown dependencies and cycles all
    raise :class:`PlanError` before a single step can run.
    """

    def __init__(self, steps: Iterable[Step]) -> None:
        self._steps: dict[str, Step] = {}
        for step in steps:
            if step.name in self._steps:
                raise PlanError(f"duplicate step name {step.name!r}")
            self._steps[step.name] = step
        if not self._steps:
            raise PlanError("plan must contain at least one step")
        for step in self._steps.values():
            for dep in step.depends_on:
                if dep not in self._steps:
                    raise PlanError(f"step {step.name!r} depends on unknown step {dep!r}")
        self._order: tuple[str, ...] = _topological_order(self._steps)

    @property
    def order(self) -> tuple[str, ...]:
        """Step names in a valid, deterministic execution order."""
        return self._order

    def __len__(self) -> int:
        return len(self._steps)

    def __contains__(self, name: object) -> bool:
        return name in self._steps

    def __iter__(self) -> Iterator[Step]:
        return (self._steps[name] for name in self._order)

    def step(self, name: str) -> Step:
        return self._steps[name]


def _topological_order(steps: dict[str, Step]) -> tuple[str, ...]:
    """Kahn's algorithm, always taking the alphabetically smallest ready step.

    Choosing by name rather than by input order makes the schedule a pure
    function of the graph, so a run and a dry-run agree and both are diffable.
    """
    indegree = {name: len(step.depends_on) for name, step in steps.items()}
    dependents: dict[str, list[str]] = {name: [] for name in steps}
    for name, step in steps.items():
        for dep in step.depends_on:
            dependents[dep].append(name)

    ready = [name for name, degree in indegree.items() if degree == 0]
    heapq.heapify(ready)
    ordered: list[str] = []
    while ready:
        name = heapq.heappop(ready)
        ordered.append(name)
        for child in dependents[name]:
            indegree[child] -= 1
            if indegree[child] == 0:
                heapq.heappush(ready, child)

    if len(ordered) != len(steps):
        stuck = sorted(name for name, degree in indegree.items() if degree > 0)
        raise PlanError(f"plan contains a dependency cycle among: {', '.join(stuck)}")
    return tuple(ordered)


def run_plan(
    plan: Plan,
    *,
    retry_delay: float = 0.0,
    sleep: Callable[[float], None] = time.sleep,
) -> RunReport:
    """Run every step in topological order, skipping steps with failed deps.

    A step runs only after all of its dependencies succeeded. If any dependency
    failed or was skipped, the step is marked ``SKIPPED`` rather than run, so one
    failure never causes unrelated downstream work to execute against a state it
    was not written for.
    """
    if retry_delay < 0:
        raise ValueError("retry_delay must be >= 0")
    report = RunReport()
    started = time.monotonic()

    for step in plan:
        blocked = [
            dep for dep in step.depends_on if report.results[dep].status is not StepStatus.SUCCEEDED
        ]
        if blocked:
            report.results[step.name] = StepResult(
                name=step.name,
                status=StepStatus.SKIPPED,
                attempts=0,
                error=f"blocked by {', '.join(blocked)}",
            )
            continue
        report.results[step.name] = _run_step(step, retry_delay, sleep)

    report.elapsed = time.monotonic() - started
    return report


def _run_step(step: Step, retry_delay: float, sleep: Callable[[float], None]) -> StepResult:
    attempts = 0
    last_error = ""
    for attempt in range(step.retries + 1):
        attempts = attempt + 1
        try:
            detail = step.run()
        except Exception as exc:  # a failing step is data, not a crash in the runner
            last_error = f"{type(exc).__name__}: {exc}"
            if attempt < step.retries and retry_delay:
                sleep(retry_delay)
            continue
        return StepResult(
            name=step.name,
            status=StepStatus.SUCCEEDED,
            attempts=attempts,
            detail=detail or "",
        )
    return StepResult(
        name=step.name,
        status=StepStatus.FAILED,
        attempts=attempts,
        error=last_error,
    )


# ── describing a plan without running it ─────────────────────────────────


def describe_plan(plan: Plan) -> list[dict[str, Any]]:
    """Structural rows for a view or a ``--check``: no execution, no sockets."""
    rows = []
    for name in plan.order:
        step = plan.step(name)
        rows.append(
            {
                "name": step.name,
                "kind": "dispatch" if step.is_dispatch else "command",
                "depends_on": list(step.depends_on),
                "retries": step.retries,
                "target": step.target,
                "prompt": step.prompt,
            }
        )
    return rows


def render_plan(plan: Plan, *, source: str = "") -> str:
    """Human/terminal rendering of :func:`describe_plan`."""
    rows = describe_plan(plan)
    width = max(len(r["name"]) for r in rows)
    lines = [f"Workflow: {source}" if source else "Workflow", ""]
    for r in rows:
        deps = f"  after {', '.join(r['depends_on'])}" if r["depends_on"] else ""
        retries = f"  retries={r['retries']}" if r["retries"] else ""
        lines.append(f"  {r['name']:<{width}}  {r['kind']:<8}{deps}{retries}")
    lines.append("")
    lines.append(f"{len(rows)} step(s), execution order above")
    return "\n".join(lines)


# ── workflow files ───────────────────────────────────────────────────────


def parse_workflow(
    text: str,
    *,
    source: str = "<workflow>",
    cwd: Path | None = None,
    timeout: float = 10.0,
) -> Plan:
    """Parse workflow *text* into a validated :class:`Plan`.

    *cwd* is where ``command`` steps execute (the project root, normally).
    *timeout* is the per-dispatch socket timeout for ``project`` steps.
    """
    try:
        raw: Any = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise PlanError(f"invalid YAML in {source}: {exc}") from exc

    if not isinstance(raw, dict) or not isinstance(raw.get("steps"), list):
        raise PlanError(f"{source}: a workflow must be a mapping with a 'steps' list")

    steps: list[Step] = []
    for index, entry in enumerate(raw["steps"]):
        steps.append(_parse_step(entry, index, cwd, timeout))
    try:
        return Plan(steps)
    except PlanError as exc:
        raise PlanError(f"{source}: {exc}") from exc


def _parse_step(entry: object, index: int, cwd: Path | None, timeout: float) -> Step:
    where = f"steps[{index}]"
    if not isinstance(entry, dict):
        raise PlanError(f"{where} must be a mapping")

    unknown = set(entry) - _STEP_KEYS
    if unknown:
        raise PlanError(f"{where} has unknown key(s): {', '.join(sorted(unknown))}")

    depends_on = entry.get("depends_on", [])
    retries = entry.get("retries", 0)
    if not isinstance(depends_on, list) or not all(isinstance(d, str) and d.strip() for d in depends_on):
        raise PlanError(f"{where}.depends_on must be a list of non-empty strings")
    if isinstance(retries, bool) or not isinstance(retries, int):
        raise PlanError(f"{where}.retries must be an integer")
    if retries < 0:
        raise PlanError(f"{where}.retries must be >= 0")
    # Step enforces these too; naming the offending step here is what makes a
    # typo in a 100-line workflow findable.
    if len(set(depends_on)) != len(depends_on):
        raise PlanError(f"{where}.depends_on contains duplicates")

    has_command = "command" in entry
    has_project = "project" in entry
    if has_command == has_project:
        raise PlanError(f"{where} must set exactly one of 'command' or 'project'")

    name = entry.get("name", entry.get("project"))
    if not isinstance(name, str) or not name.strip():
        raise PlanError(f"{where}.name must be a non-empty string")

    deps = tuple(d.strip() for d in depends_on)
    if has_command:
        argv = _argv(entry.get("command"), where)
        step_timeout = _command_timeout(entry, where)
        return _build_step(
            where,
            name.strip(),
            _command_runner(argv, cwd, step_timeout),
            deps,
            retries,
            is_dispatch=False,
        )

    project = entry.get("project")
    prompt = entry.get("prompt")
    if not isinstance(project, str) or not project.strip():
        raise PlanError(f"{where}.project must be a non-empty string")
    if not isinstance(prompt, str) or not prompt.strip():
        raise PlanError(f"{where}.prompt must be a non-empty string")
    if "timeout" in entry:
        raise PlanError(f"{where}.timeout applies to 'command' steps only")
    return _build_step(
        where,
        name.strip(),
        _dispatch_runner(project.strip(), prompt, timeout),
        deps,
        retries,
        is_dispatch=True,
        target=project.strip(),
        prompt=prompt,
    )


def _build_step(
    where: str,
    name: str,
    run: Callable[[], str],
    deps: tuple[str, ...],
    retries: int,
    *,
    is_dispatch: bool,
    target: str = "",
    prompt: str = "",
) -> Step:
    """Construct a :class:`Step`, translating its invariant errors.

    ``Step`` raises ``ValueError`` for a self-dependency; left uncaught that
    escapes as a traceback, which is not an answer to someone who mistyped a
    workflow file. Everything else is pre-validated above so the message can
    name the offending ``steps[i]``.
    """
    try:
        return Step(
            name=name,
            run=run,
            depends_on=deps,
            retries=retries,
            is_dispatch=is_dispatch,
            target=target,
            prompt=prompt,
        )
    except ValueError as exc:
        raise PlanError(f"{where}: {exc}") from exc


def _argv(command: object, where: str) -> list[str]:
    if (
        not isinstance(command, list)
        or not command
        or not all(isinstance(part, str) for part in command)
    ):
        raise PlanError(f"{where}.command must be a non-empty list of strings")
    return [str(part) for part in command]


def _command_timeout(entry: dict[str, Any], where: str) -> float | None:
    if "timeout" not in entry:
        return None
    raw = entry["timeout"]
    if isinstance(raw, bool) or not isinstance(raw, (int, float)) or raw <= 0:
        raise PlanError(f"{where}.timeout must be a positive number of seconds")
    return float(raw)


def _command_runner(argv: list[str], cwd: Path | None, timeout: float | None) -> Callable[[], str]:
    """Capture a command's combined output and fail on a non-zero exit.

    Output is captured rather than streamed: a workflow runs inside a turn or a
    view, and a step's diagnostic belongs in the report next to its status, not
    sprayed into the conversation that started it.
    """

    def run_command() -> str:
        try:
            completed = subprocess.run(
                argv,
                cwd=str(cwd) if cwd else None,
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise WorkflowError(f"step timed out after {timeout}s: {argv[0]}") from exc
        except OSError as exc:
            raise WorkflowError(f"could not run {argv[0]!r}: {exc}") from exc
        output = _tail((completed.stdout or "") + (completed.stderr or ""))
        if completed.returncode != 0:
            raise WorkflowError(f"{' '.join(argv)} exited {completed.returncode}" + (f"\n{output}" if output else ""))
        return output

    return run_command


def _dispatch_runner(project: str, prompt: str, timeout: float) -> Callable[[], str]:
    """A step body that hands *prompt* to *project*.

    Raising on refusal is what makes retries and failure propagation work: a
    peer that is not running is retried if the step says so, and anything
    depending on it is skipped rather than run against a project that never got
    its instruction.
    """
    from . import projects as proj

    def run_dispatch() -> str:
        reply = proj.send_prompt(project, prompt, timeout=timeout)
        if not reply.get("ok"):
            raise WorkflowError(f"project {project!r} refused the dispatch: {reply.get('error') or 'unknown'}")
        if reply.get("busy"):
            return f"queued as steering (peer mid-turn): {project}"
        return f"delivered: {project}"

    return run_dispatch


def record_dispatches(plan: Plan, report: RunReport, ledger: Any) -> int:
    """Record every dispatch step's outcome in a fleet ledger; return the count.

    A workflow's receipts are as durable as any hand-typed dispatch, and more
    important to keep: nobody watching a six-step run remembers which peer
    refused. Recording happens *after* the run so a crash mid-plan cannot leave
    a half-written record, and skipped steps are recorded too — "it never even
    tried because ``bad`` failed" is exactly the fact that explains the outcome
    later.

    Bookkeeping is strictly best-effort. ``.ryu/`` may be unwritable and the
    lock may time out, and none of that is a reason for a workflow that already
    ran to report failure. Each write is guarded separately so one bad entry
    cannot drop the rest of the record.

    The status is prefixed onto a failure's reason: a skipped step was never
    *sent*, so recording it as a bare refusal would read like the peer declined.
    """
    written = 0
    for name in plan.order:
        step = plan.step(name)
        if not step.is_dispatch or not step.target:
            continue
        result = report.results.get(name)
        if result is None:
            continue
        ok = result.status is StepStatus.SUCCEEDED
        why = "" if ok else f"{result.status.value}: {result.error or 'no detail'}"
        try:
            ledger.record(
                step.target,
                step.prompt,
                ok=ok,
                busy="steering" in result.detail,
                error=why,
            )
            written += 1
        except Exception:  # keep recording the remaining steps
            continue
    return written


def render_overview(
    data_root: Path,
    *,
    cwd: Path | None = None,
    name: str = "",
    report: RunReport | None = None,
    ledger_summary: str = "",
    loop_events: list | None = None,
) -> str:
    """The whole orchestration picture, as one block of terminal text.

    Sections in the order an operator reads them: what workflows exist, the plan
    of the one in focus, the loop (turns finishing and being re-tasked), and the
    record of what has been handed out. Kept here rather than in the TUI so the
    same rendering is unit-testable and a future CLI can print it without
    importing Textual.
    """
    lines: list[str] = ["⬢  orchestration", "═" * 64, ""]

    found = list_workflows(data_root)
    lines.append("workflows")
    lines.append("─" * 64)
    if not found:
        lines.append(f"  none in {workflow_dir(data_root)}")
        lines.append("  add a .yaml file there with a `steps:` list")
    else:
        width = max(len(n) for n, _ in found)
        for wname, path in found:
            try:
                plan = load_workflow(path, cwd=cwd)
                desc = f"{len(plan)} step(s)"
            except WorkflowError as exc:
                desc = f"invalid — {exc}"
            marker = "▸ " if wname == name else "  "
            lines.append(f"  {marker}{wname:<{width}}  {desc}")
    lines.append("")

    if name:
        lines.append(f"plan · {name}")
        lines.append("─" * 64)
        try:
            plan = load_workflow(resolve_workflow_file(data_root, name), cwd=cwd)
        except WorkflowError as exc:
            lines.append(f"  error: {exc}")
        else:
            for row in describe_plan(plan):
                deps = f"  after {', '.join(row['depends_on'])}" if row["depends_on"] else ""
                retries = f"  retries={row['retries']}" if row["retries"] else ""
                lines.append(f"  {row['name']:<16} {row['kind']:<9}{deps}{retries}")
        lines.append("")

    if report is not None:
        lines.append("last run")
        lines.append("─" * 64)
        lines.extend(report.render().splitlines())
        lines.append("")

    lines.append("loop")
    lines.append("─" * 64)
    if not loop_events:
        lines.append("  (no turns yet — dispatch work, and each finished turn is listed here)")
        lines.append("")
    else:
        width = max((len(getattr(e, "target", "") or "") for e in loop_events), default=0)
        for event in loop_events:
            target = getattr(event, "target", "") or ""
            shown = Path(target).name if target else ""
            detail = getattr(event, "detail", "") or ""
            suffix = f"  {detail}" if detail else ""
            lines.append(
                f"  {getattr(event, 'clock', '')}  {_LOOP_LABELS.get(getattr(event, 'kind', ''), getattr(event, 'kind', '')):<18}"
                f"{shown:<{width}}{suffix}"
            )
        lines.append("")

    lines.append("ledger")
    lines.append("─" * 64)
    for line in (ledger_summary or "  (no dispatch history)").splitlines():
        lines.append(line if line.startswith("  ") else f"  {line}")
    lines.append("")
    lines.append("type to instruct the orchestrator · esc — back to conversation")
    return "\n".join(lines)


#: Human labels for loop transitions. The stored kind stays machine-readable
#: (``turn_finished``) while the window reads as a sentence, which is the point
#: of showing the loop at all.
_LOOP_LABELS = {
    "turn_finished": "turn finished",
    "instructions_sent": "new instructions",
    "context_cleared": "context cleared",
    "check_in": "check-in",
    "dispatch_sent": "dispatched",
    "dispatch_failed": "dispatch failed",
    "marked_done": "settled",
}


def workflow_dir(data_root: Path) -> Path:
    """Where a project keeps its workflow files: ``<data_root>/workflows``."""
    return Path(data_root) / "workflows"


def list_workflows(data_root: Path) -> list[tuple[str, Path]]:
    """``[(name, path)]`` for every ``*.yaml``/``*.yml`` under the workflow dir."""
    directory = workflow_dir(data_root)
    if not directory.is_dir():
        return []
    found: dict[str, Path] = {}
    for pattern in ("*.yaml", "*.yml"):
        for path in sorted(directory.glob(pattern)):
            found.setdefault(path.stem, path)
    return sorted(found.items())


def load_workflow(
    path: Path,
    *,
    cwd: Path | None = None,
    timeout: float = 10.0,
) -> Plan:
    """Read and validate a workflow file."""
    try:
        text = Path(path).read_text(encoding="utf-8")
    except FileNotFoundError as exc:
        raise PlanError(f"workflow file not found: {path}") from exc
    except OSError as exc:
        raise PlanError(f"cannot read {path}: {exc}") from exc
    return parse_workflow(text, source=str(path), cwd=cwd, timeout=timeout)


def resolve_workflow_file(data_root: Path, name: str) -> Path:
    """Resolve *name* to a workflow file: an existing path, or a name in the dir.

    A bare name (``release``) is looked up as ``<data_root>/workflows/release``
    with either extension. An explicit path is used as given, so a one-off
    workflow need not be installed under ``.ryu`` first.
    """
    raw = Path(name).expanduser()
    if raw.is_file():
        return raw
    for candidate in (workflow_dir(data_root) / raw,):
        for suffix in ("", ".yaml", ".yml"):
            path = candidate if suffix == "" else candidate.with_name(candidate.name + suffix)
            if path.is_file():
                return path
    available = list_workflows(data_root)
    hint = ", ".join(n for n, _ in available) if available else "none"
    raise PlanError(f"no workflow named {name!r} (available: {hint})")
