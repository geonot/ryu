"""Multi-agent orchestration: leader-dispatched subagents with recursion.

Design
------
The primary Ryu instance is the *leader* (orchestrator).  It can:
  * ``agent_create``  — define a subagent with custom system instructions
  * ``agent_dispatch``— run one or more tasks on subagents (parallel threads)
  * ``agent_send``    — message a subagent (and, for subagents, a peer/parent)
  * ``agent_list`` / ``agent_get`` — observability
  * ``drive_start`` / ``drive_status`` / ``drive_close`` — spawn & supervise a
    background Driver↔Worker auto-drive unit (see DriveUnit)

Peer messaging: ``agent_send`` is caller-aware. The leader uses it to reply to
a subagent; a subagent uses it to message a sibling/peer or its parent. The
inbound message is attributed to its sender so the receiver can reply back.

Supervised drive units: a coordinator (the leader, or a leader-tier subagent)
calls ``drive_start`` to launch a background unit where a Driver persona
autonomously directs a tool-capable Worker toward a goal. The leader does not
block — it polls ``drive_status`` (reading any reports the Driver pushed up via
the ``[[REPORT TO LEADER]]`` sentinel) and ``drive_close``s the unit when done.
This decouples long-running, self-supervising objectives from the leader's own
turn loop and lets several such objectives run concurrently.

Subagents run a bounded, non-interactive tool loop against the SAME backend
as the leader but with their OWN message list, their OWN system prompt, and a
restricted toolset.  Subagents may themselves create and dispatch subagents
(recursive delegation) up to ``max_depth``.

Dispatch is blocking by default: the leader's ``agent_dispatch`` tool call
returns the aggregated results of every subtask, so the leader always gets a
single response covering all subtasks and can clarify / re-dispatch / synthesize
in its next turn.

``agent_dispatch {background: true}`` breaks that contract deliberately. The
call returns immediately with handles, the workers run in daemon threads, and
each one posts an advisory when it finishes — which the leader already sees in
its prompt on the next turn (``advisory_digest`` is injected every turn), so it
learns of completions without polling. ``agent_collect`` returns and clears the
pending reports. Use blocking dispatch when the leader needs the result to think
next; use background dispatch for fan-out while the leader keeps working.

Thread model: each dispatch runs in a worker thread (ThreadPoolExecutor).
State mutations on the registry are guarded by an RLock; per-agent message
lists are only touched by the single thread running that agent.
``on_event`` is invoked (from worker threads) on every status transition so
a UI can refresh live — TUI bridges it with ``call_from_thread``.
"""

from __future__ import annotations

import contextvars
import copy
import logging
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeoutError
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Callable

from .agent_templates import format_template_table, get_template
from .backends import create_backend
from .fleet_stats import phase_for_tool, usage_numbers
from .trace import traced_send

log = logging.getLogger("ryu")

SUBAGENT_BASE_TOOLS = {
    "bash",
    "multi_file_read",
    "multi_file_edit",
    "file_overview",
    "search_files",
    "git",
    "build",
    "run",
    "test",
    "lint",
    "fetch_result",
}

AGENT_TOOL_NAMES = {
    "agent_create",
    "agent_dispatch",
    "agent_collect",
    "agent_send",
    "agent_list",
    "agent_get",
    "advisory",
    "drive_start",
    "drive_status",
    "drive_close",
}

DRIVE_TOOL_NAMES = {
    "drive_start",
    "drive_status",
    "drive_close",
}

LEADER_EXTRA_TOOLS = {
    "task_create",
    "task_list",
    "task_get",
    "task_update",
    "task_complete",
    "memory",
    "memory_list",
    "memory_get",
}


class AgentStatus(str, Enum):
    IDLE = "idle"
    RUNNING = "running"
    DONE = "done"
    ERROR = "error"


def _control_result_cls() -> type:
    from .core import ControlResult

    return ControlResult


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


@dataclass
class SubAgent:
    """A subagent: identity, instructions, and an isolated conversation."""

    id: str
    name: str
    system_prompt: str
    parent_id: str | None = None
    depth: int = 1
    leader: bool = False
    status: AgentStatus = AgentStatus.IDLE
    messages: list[dict[str, Any]] = field(default_factory=list)
    result: str = ""
    error: str = ""
    iterations: int = 0
    #: Model/backend override, resolved at create time. Empty means "same as the
    #: leader", which is the old behaviour: subagents inherited the leader's
    #: backend because neither field existed to say otherwise.
    model: str = ""
    backend: str = ""
    #: A background dispatch is running, or finished with a report the caller
    #: has not read yet. ``agent_list`` surfaces it and ``agent_collect``
    #: returns-and-clears it.
    bg_pending: bool = False
    #: Messages from peers/leader that arrived while this agent was RUNNING.
    #: Rendered into the prompt tail on each iteration and drained as it is
    #: sent. Before this, ``agent_send`` to a busy agent was refused outright:
    #: the sender had to poll until it went idle or drop the message, which is
    #: exactly the round trip a push channel exists to remove.
    inbox: deque = field(default_factory=deque)
    #: Project root the agent was created for. Agents are dispatched by a
    #: session, so the pane that lists them has to know which project's work
    #: this is — a global list showed every project's workers as if they were
    #: the current one's.
    project: str = ""
    created_at: str = field(default_factory=_now)
    updated_at: str = field(default_factory=_now)


@dataclass
class DriveUnit:
    """A supervised, background Driver↔Worker auto-drive unit.

    The leader spawns a unit toward a goal; it runs in its own thread. The
    Driver directs the Worker until the goal is achieved/unreachable or rounds
    run out. The Driver may push interim notes up to the leader's ``outbox``
    (the leader reads them via ``drive_status``).
    """

    id: str
    goal: str
    status: str = "running"
    rounds: int = 0
    max_rounds: int = 40
    owner_id: str | None = None
    outbox: list[str] = field(default_factory=list)
    last_driver: str = ""
    last_worker: str = ""
    error: str = ""
    created_at: str = field(default_factory=_now)
    updated_at: str = field(default_factory=_now)


class AdvisoryBoard:
    """A tiny, thread-safe shared bulletin for cross-agent situational awareness.

    Agents working in the *same* source tree post short advisories about what
    they are doing ("rebuilding X", "editing tools.py", "cleared the cache") so
    peers — and the leader — don't misinterpret transient weirdness.  The human
    can post too (via ``/advisory``) to steer everyone at once.

    Context discipline is the whole point: the board is a small ring buffer and
    renders to a hard-capped digest, so injecting it into every prompt costs a
    bounded handful of tokens no matter how chatty agents get.
    """

    def __init__(self, maxlen: int = 12) -> None:
        self._items: deque[dict[str, str]] = deque(maxlen=maxlen)
        self._lock = threading.Lock()
        self._seq = 0

    def post(self, source: str, text: str) -> dict[str, str]:
        text = " ".join((text or "").split())[:240]
        source = (source or "?").strip()[:24]
        with self._lock:
            if self._items and self._items[-1]["from"] == source and self._items[-1]["text"] == text:
                return dict(self._items[-1])
            self._seq += 1
            item = {"id": str(self._seq), "from": source, "text": text, "ts": _now()}
            self._items.append(item)
        return dict(item)

    def list(self) -> list[dict[str, str]]:
        with self._lock:
            return [dict(i) for i in self._items]

    def clear(self) -> int:
        with self._lock:
            n = len(self._items)
            self._items.clear()
        return n

    def digest(self, max_items: int = 6, max_chars: int = 600, exclude: str | None = None) -> str:
        """Render a compact, token-bounded digest for prompt injection.

        ``exclude`` drops advisories whose source matches (an agent need not be
        told about its own posts).  Returns ``""`` when there's nothing to say,
        so callers inject nothing rather than an empty header.
        """
        with self._lock:
            items = [i for i in self._items if i["from"] != exclude]
        if not items:
            return ""
        recent = items[-max_items:]
        lines = ["## Active advisories (peer/user situational awareness)"]
        for i in recent:
            lines.append(f"- [{i['from']}] {i['text']}")
        out = "\n".join(lines)
        if len(out) > max_chars:
            out = out[:max_chars].rstrip() + "…"
        return out


def _write_paths_of(tool_name: str, tool_input: dict[str, Any]) -> list[str]:
    """Paths a tool call will WRITE, for the file-claim registry."""
    try:
        if tool_name == "multi_file_edit":
            return sorted({e.get("path") for e in tool_input.get("edits", []) if e.get("path")})
    except Exception:
        pass
    return []


class FileClaimRegistry:
    """Advisory write-claim tracking for concurrently running agents.

    Parallel subagents editing the same file silently last-write-win each
    other. This registry does not block writes (agents often legitimately
    touch shared files sequentially) — it *detects* an overlapping claim by a
    concurrently RUNNING peer and injects a loud warning into the tool result
    so the agent (and its leader) can coordinate via advisory/agent_send.
    """

    def __init__(self) -> None:
        self._claims: dict[str, str] = {}
        self._lock = threading.Lock()

    @staticmethod
    def _norm(path: str) -> str:
        try:
            return str(Path(path).resolve())
        except Exception:
            return path

    def claim(self, owner: str, paths: list[str]) -> list[str]:
        """Claim paths for *owner*; return conflict descriptions (if any)."""
        conflicts: list[str] = []
        with self._lock:
            for p in paths:
                key = self._norm(p)
                holder = self._claims.get(key)
                if holder and holder != owner:
                    conflicts.append(f"{p} (also being written by {holder})")
                self._claims[key] = owner
        return conflicts

    def release(self, owner: str) -> None:
        with self._lock:
            for key in [k for k, v in self._claims.items() if v == owner]:
                del self._claims[key]


def format_transcript(messages: list[dict[str, Any]], max_chars: int = 0) -> str:
    """Render an Anthropic-format message list as a readable transcript."""
    lines: list[str] = []
    for msg in messages:
        role = msg.get("role", "?")
        content = msg.get("content", [])
        if isinstance(content, str):
            lines.append(f"[{role}] {content}")
            continue
        for block in content:
            btype = block.get("type")
            if btype == "text":
                text = (block.get("text") or "").strip()
                if text:
                    lines.append(f"[{role}] {text}")
            elif btype == "tool_use":
                inp = block.get("input", {}) or {}
                args = ", ".join(f"{k}={str(v)[:60]}" for k, v in list(inp.items())[:4])
                lines.append(f"  → {block.get('name', '?')}({args})")
            elif btype == "tool_result":
                body = block.get("content", "")
                if isinstance(body, list):
                    body = " ".join(b.get("text", "") for b in body if isinstance(b, dict))
                body = str(body).strip().replace("\n", " ⏎ ")
                if len(body) > 200:
                    body = body[:200] + "…"
                lines.append(f"  ← {body}")
    out = "\n".join(lines)
    if max_chars and len(out) > max_chars:
        out = "…" + out[-max_chars:]
    return out


class AgentOrchestrator:
    """Registry + execution engine for subagents.

    ``agent`` is the leader Ryu instance (duck-typed: needs ``.api``,
    ``.config``, ``.tool_executor``; ``._record_cost`` is optional).
    """

    def __init__(
        self,
        agent: Any,
        max_depth: int = 3,
        max_concurrency: int = 4,
        max_iterations: int = 30,
    ) -> None:
        self.agent = agent
        self.max_depth = max_depth
        self.max_concurrency = max_concurrency
        self.max_iterations = max_iterations
        self.agents: dict[str, SubAgent] = {}
        self._lock = threading.RLock()
        self._cost_lock = threading.Lock()
        self._next_id = 1
        self.advisories = AdvisoryBoard()
        self.file_claims = FileClaimRegistry()
        self.drives: dict[str, DriveUnit] = {}
        self._drive_threads: dict[str, threading.Thread] = {}
        self._next_drive_id = 1
        #: ``(backend, model) -> (resolved_model, resolved_backend, Backend)``.
        #: Shared so twenty cheap workers cost one client, not twenty.
        self._backends: dict[tuple[str, str], tuple[str, str, Any]] = {}
        self._backend_lock = threading.Lock()
        #: Per-agent ``ContextManager`` so each subagent history is evicted
        #: against its own turns, never the leader's pins.
        self._context_mgrs: dict[str, Any] = {}
        #: Agent ids with a background dispatch currently in flight. Guarded by
        #: ``_lock``; combined with ``SubAgent.bg_pending`` (uncollected report)
        #: it lets ``agent_collect`` tell "still running" from "ready to read"
        #: without a lost-update window at spawn time.
        self._bg_inflight: set[str] = set()
        #: Background worker id -> owner its report goes to instead of its
        #: dispatcher, set when the dispatcher stopped waiting for it (see
        #: ``_await_children``). ``None`` is the session leader.
        self._report_to: dict[str, str | None] = {}
        self.on_event: Callable[[dict[str, Any]], None] | None = None

    def snapshot(self) -> list[dict[str, Any]]:
        """Thread-safe lightweight view of all agents for UI panels."""
        with self._lock:
            return [
                {
                    "id": a.id,
                    "name": a.name,
                    "parent_id": a.parent_id,
                    "depth": a.depth,
                    "leader": a.leader,
                    "status": a.status.value,
                    "iterations": a.iterations,
                    "result": a.result,
                    "model": a.model,
                    "backend": a.backend,
                    "bg_pending": a.bg_pending,
                    "project": a.project,
                    "updated_at": a.updated_at,
                }
                for a in self.agents.values()
            ]

    def get_transcript(self, agent_id: str) -> str:
        with self._lock:
            sub = self.agents.get(agent_id)
        if sub is None:
            return f"(unknown agent {agent_id})"
        model_note = f", model {sub.model}" if sub.model else ""
        header = (
            f"agent {sub.id} '{sub.name}' — {sub.status.value}"
            f" (depth {sub.depth}, {sub.iterations} iterations{model_note})\n"
            f"{'─' * 50}\n"
            f"[system] {sub.system_prompt[:300]}\n"
            f"{'─' * 50}\n"
        )
        return header + format_transcript(sub.messages)

    def handle_tool(self, name: str, inp: dict[str, Any], caller_id: str | None = None) -> str:
        """Execute an agent_* tool on behalf of the leader (caller_id=None)
        or a subagent (caller_id=<its id>, enabling recursive delegation)."""
        try:
            if name == "agent_create":
                return self._t_create(inp, caller_id)
            if name == "agent_dispatch":
                return self._t_dispatch(inp, caller_id)
            if name == "agent_collect":
                return self._t_collect(inp, caller_id)
            if name == "agent_send":
                return self._t_send(inp, caller_id)
            if name == "agent_list":
                return self._t_list()
            if name == "agent_get":
                return self._t_get(inp)
            if name == "advisory":
                return self._t_advisory(inp, caller_id)
            if name == "drive_start":
                return self._t_drive_start(inp, caller_id)
            if name == "drive_status":
                return self._t_drive_status(inp)
            if name == "drive_close":
                return self._t_drive_close(inp)
            return f"Error: Unknown agent tool '{name}'"
        except Exception as e:
            log.exception("agent tool %s failed", name)
            return f"Error executing {name}: {e}"

    def _create_agent(self, inp: dict, caller_id: str | None) -> tuple[str | None, str]:
        """Register one agent. Returns ``(agent_id, message)``; on failure the
        id is None and the message is the error to show the caller."""
        name = (inp.get("name") or "").strip()
        system_prompt = (inp.get("system_prompt") or "").strip()
        leader = bool(inp.get("leader", False))
        template_name = (inp.get("template") or "").strip()
        if template_name:
            tpl = get_template(template_name, self._project_root())
            if tpl is None:
                return None, f"Error: unknown template '{template_name}'.\n" + format_template_table(
                    self._project_root()
                )
            name = name or tpl.name
            system_prompt = system_prompt or tpl.system_prompt
            if "leader" not in inp:
                leader = tpl.leader
        if not name:
            return None, "Error: No name provided"
        if not system_prompt:
            return None, 'Error: No system_prompt provided (or pass template: "<name>")'
        model, backend, err = self._resolve_override(inp)
        if err:
            return None, err
        depth = 1
        if caller_id:
            with self._lock:
                parent = self.agents.get(caller_id)
            depth = (parent.depth + 1) if parent else 1
        if depth > self.max_depth:
            return None, (
                f"Error: max agent depth ({self.max_depth}) exceeded — complete this work yourself"
            )
        with self._lock:
            agent_id = f"a{self._next_id}"
            self._next_id += 1
            sub = SubAgent(
                id=agent_id,
                name=name,
                system_prompt=system_prompt,
                parent_id=caller_id,
                depth=depth,
                leader=leader,
                model=model,
                backend=backend,
                project=str(self._project_root()),
            )
            self.agents[agent_id] = sub
        self._notify("create", sub)
        can_recurse = depth < self.max_depth
        recurse = " It may delegate further (agent_create/agent_dispatch)." if can_recurse else ""
        tier = "leader-tier coordinator" if leader else f"worker (depth {depth})"
        where = f" on {backend + ':' if backend else ''}{model}" if model or backend else ""
        # With a task the dispatch already happened, so telling the caller how to
        # dispatch would contradict the report printed immediately below it.
        hint = (
            ""
            if (inp.get("task") or "").strip()
            else (
                "\nDispatch work with agent_dispatch: "
                f'{{dispatches: [{{agent_id: "{agent_id}", task: "..."}}]}}'
            )
        )
        return agent_id, (
            f"Created agent {agent_id} '{name}' — {tier}{where}.{recurse}{hint}"
        )

    def _t_create(self, inp: dict, caller_id: str | None) -> str:
        """Create an agent, and run ``task`` on it immediately when given.

        Passing ``task`` folds create+dispatch into one call: the model cannot
        leave behind an agent it forgot to dispatch, and a spawn-then-assign
        pair that would otherwise sit idle between two turns becomes one call.
        """
        agent_id, message = self._create_agent(inp, caller_id)
        if agent_id is None:
            return message
        task = (inp.get("task") or "").strip()
        if not task:
            return message
        return message + "\n\n" + self._t_dispatch(
            {"dispatches": [{"agent_id": agent_id, "task": task}]}, caller_id
        )

    def _t_dispatch(self, inp: dict, caller_id: str | None) -> str:
        dispatches = inp.get("dispatches") or []
        if not dispatches:
            return "Error: No dispatches provided"
        parallel = inp.get("parallel", True)
        background = bool(inp.get("background", False))

        jobs: list[tuple[SubAgent, str]] = []
        seen: set[str] = set()
        for d in dispatches:
            agent_id = (d.get("agent_id") or "").strip()
            task = (d.get("task") or "").strip()
            if not agent_id or not task:
                return "Error: every dispatch needs agent_id and task"
            if agent_id in seen:
                # Two threads racing the same agent would fight over its message
                # list; _run would reject the loser mid-flight instead of here.
                return f"Error: agent {agent_id} appears twice in one dispatch"
            seen.add(agent_id)
            with self._lock:
                sub = self.agents.get(agent_id)
            if sub is None:
                return f"Error: Unknown agent '{agent_id}' — create it first with agent_create"
            if sub.id in self._bg_inflight:
                return (
                    f"Error: Agent {agent_id} already has a background dispatch in "
                    f'flight — collect it with agent_collect first'
                )
            if sub.status is AgentStatus.RUNNING:
                return f"Error: Agent {agent_id} is already running"
            if caller_id and agent_id == caller_id:
                return "Error: an agent cannot dispatch to itself"
            jobs.append((sub, task))

        if background:
            return self._dispatch_background(jobs, caller_id)

        timeout = float(getattr(self.agent.config, "agent_dispatch_timeout", 60.0) or 0) or None
        if len(jobs) == 1 or not parallel:
            results = [self._run(sub, task) for sub, task in jobs]
        else:
            workers = min(len(jobs), self.max_concurrency)
            pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="ryu-agent")
            # One context copy per job: a Context cannot be entered by two
            # threads at once, and without any copy the pool workers would see
            # no turn binding at all (ThreadPoolExecutor does not propagate).
            futures = [pool.submit(contextvars.copy_context().run, self._run, sub, task) for sub, task in jobs]
            deadline = (time.monotonic() + timeout) if timeout else None
            results = []
            for (sub, _task), fut in zip(jobs, futures, strict=True):
                remaining = None
                if deadline is not None:
                    remaining = max(0.0, deadline - time.monotonic())
                try:
                    results.append(fut.result(timeout=remaining))
                except FuturesTimeoutError:
                    results.append(
                        f"[async] agent {sub.id} still running at the {timeout:.0f}s "
                        "dispatch ceiling — it continues in the background. Poll "
                        f'agent_list / agent_get {{agent_id: "{sub.id}"}}, or '
                        "agent_send once it is idle to collect its report."
                    )
            pool.shutdown(wait=False, cancel_futures=False)

        sections = []
        for (sub, _task), result in zip(jobs, results, strict=True):
            sections.append(f"=== agent {sub.id} '{sub.name}' — {sub.status.value} ===\n{result}")
        footer = (
            "\n--- all dispatches complete ---\n"
            "Review the results above. Use agent_send to clarify with a specific "
            "agent, agent_dispatch to assign follow-up work, or synthesize and proceed."
        )
        return "\n\n".join(sections) + footer

    def _dispatch_background(self, jobs: list[tuple[SubAgent, str]], caller_id: str | None = None) -> str:
        """Start each job on a daemon thread and return handles immediately.

        The caller keeps working. Each worker posts an advisory when it lands,
        and ``advisory_digest`` is injected into the leader's prompt on every
        turn, so completion is announced without the caller polling. The report
        itself is collected with ``agent_collect`` (or read with ``agent_get``).
        """
        with self._lock:
            # Reserve before starting the thread, so a dispatch issued in the
            # same turn cannot grab an agent whose thread has not yet set
            # RUNNING. _run() then takes over the status transition.
            for sub, _task in jobs:
                sub.bg_pending = False
                self._bg_inflight.add(sub.id)

        te = getattr(self.agent, "tool_executor", None)
        try:
            session = te.current_session_id() if te is not None else ""
        except Exception:
            session = ""
        ids: list[str] = []
        for sub, task in jobs:
            ids.append(sub.id)
            self._start_thread(self._bg_run, sub, task, caller_id, session, name=f"ryu-bg-{sub.id}")

        handles = ", ".join(ids)
        return (
            f"Started {len(ids)} background dispatch(es): {handles}.\n"
            "They are running now — continue your own work. Each report is delivered to "
            "you automatically as an `[AGENT REPORT]` message when it finishes (and wakes "
            "you if you are idle). Do not poll, wait, or call agent_collect for them."
        )

    #: Cap on a pushed background report; the full text stays in agent_get.
    _REPORT_PUSH_CHARS = 6000

    def _bg_run(
        self, sub: SubAgent, task: str, caller_id: str | None = None, session: str = ""
    ) -> None:
        """Thread body for one background dispatch. Never raises.

        The report is PUSHED to the dispatcher on the executor's completion
        channel (owner = the dispatching agent, or None for the session leader),
        the same path background jobs use. It used to be announced only as an
        advisory line asking the caller to ``agent_collect``: a leader that had
        finished its turn never saw it, and a coordinator subagent that ended
        its loop lost its workers' results entirely.
        """
        try:
            self._run(sub, task)
        except Exception:  # noqa: BLE001 — a thread must not die silently
            log.exception("background dispatch for %s failed", sub.id)
        finally:
            body = (sub.result or sub.error or "(agent produced no report)").strip()
            if len(body) > self._REPORT_PUSH_CHARS:
                body = body[: self._REPORT_PUSH_CHARS].rstrip() + (
                    f'\n… [truncated; agent_get {{agent_id: "{sub.id}"}} for the rest]'
                )
            text = f"[AGENT REPORT] {sub.id} '{sub.name}' — {sub.status.value}, {sub.iterations} iters\n{body}"
            te = getattr(self.agent, "tool_executor", None)
            pushed = False
            push = getattr(te, "push_completion", None)
            # Owner lookup, push and in-flight clear are one step under the
            # lock: a dispatcher that gives up on this worker re-routes it under
            # the same lock, so the report goes either to the dispatcher before
            # its last drain or to the new owner, never to an agent that stopped.
            with self._lock:
                owner = self._report_to.pop(sub.id, caller_id)
                if push is not None:
                    try:
                        push(text, session=session, owner=owner, label=f"agent {sub.id}")
                        pushed = True
                    except Exception:  # noqa: BLE001 — fall back to collect
                        log.debug("background report push failed for %s", sub.id, exc_info=True)
                self._bg_inflight.discard(sub.id)
                sub.bg_pending = not pushed
            try:
                if not pushed:
                    self.advisories.post(
                        sub.id,
                        f"report ready ({sub.status.value}) — agent_collect {{agent_id: \"{sub.id}\"}}",
                    )
                self._notify("bg_done", sub)
            except Exception:  # noqa: BLE001 — the report must survive a bad post
                log.debug("background completion advisory failed", exc_info=True)

    def _children_inflight(self, parent_id: str) -> list[str]:
        """Background workers whose report is owed to *parent_id*, re-routed ones included."""
        with self._lock:
            return [
                a.id
                for a in self.agents.values()
                if a.id in self._bg_inflight and self._report_to.get(a.id, a.parent_id) == parent_id
            ]

    #: How long a coordinator holds its final answer for background workers.
    _AWAIT_CHILDREN_S = 900.0

    def _await_children(self, sub: SubAgent, timeout: float | None = None) -> tuple[str, list[str]]:
        """Block until this coordinator's background workers report, or timeout.

        A coordinator that background-dispatches and then ends its turn would
        otherwise return to its leader before its workers finish, and their
        reports would land on an agent nobody runs again. Returns the drained
        notices and the ids still running at the deadline; those are re-routed
        to this coordinator's own dispatcher, so their reports are delivered
        instead of queued for an owner that never drains again.
        """
        deadline = time.monotonic() + (self._AWAIT_CHILDREN_S if timeout is None else timeout)
        notices: list[str] = []
        stragglers: list[str] = []
        while True:
            notice = self._job_notice_for(sub)
            if notice:
                notices.append(notice)
            if not self._children_inflight(sub.id):
                break
            if time.monotonic() >= deadline:
                with self._lock:
                    for a in self.agents.values():
                        if a.id in self._bg_inflight and self._report_to.get(a.id, a.parent_id) == sub.id:
                            self._report_to[a.id] = sub.parent_id
                            stragglers.append(a.id)
                break
            time.sleep(0.2)
        notice = self._job_notice_for(sub)
        if notice:
            notices.append(notice)
        return "\n\n".join(notices), stragglers

    def _t_collect(self, inp: dict, caller_id: str | None) -> str:
        """Return (and clear) reports of finished background dispatches.

        Scoped to the caller's own children so a subagent cannot read — and
        clear — a sibling's report.
        """
        wanted = (inp.get("agent_id") or "").strip()
        with self._lock:
            if wanted:
                sub = self.agents.get(wanted)
                if sub is None:
                    return f"Error: Unknown agent '{wanted}'"
                if caller_id and sub.parent_id != caller_id:
                    return f"Error: agent {wanted} is not yours to collect"
                targets = [sub]
            else:
                targets = [
                    a for a in self.agents.values() if a.parent_id == caller_id
                ] if caller_id else list(self.agents.values())
            ready = [a for a in targets if a.bg_pending]
            running = [a for a in targets if a.id in self._bg_inflight]
            # Clear under the lock, before rendering: a concurrent collect must
            # not return the same report twice.
            for a in ready:
                a.bg_pending = False

        if not ready:
            if running:
                ids = ", ".join(a.id for a in running)
                return (
                    f"No reports ready yet. Still running: {ids}. Keep working — "
                    "you will see an advisory when each finishes."
                )
            if wanted:
                return f"No uncollected report for {wanted}. agent_get shows its transcript."
            return "No background reports pending."

        sections = []
        for a in ready:
            body = a.result or a.error or "(agent produced no report)"
            sections.append(f"=== agent {a.id} '{a.name}' — {a.status.value} ===\n{body}")
        still = f"\n\nStill running: {', '.join(a.id for a in running)}." if running else ""
        return "\n\n".join(sections) + still

    def _t_send(self, inp: dict, caller_id: str | None = None) -> str:
        """Send a message to another agent and return its reply.

        Works for the leader (caller_id=None) replying to a subagent AND for a
        subagent messaging a peer/sibling or its parent (caller_id=<its id>).
        The inbound message is attributed to its sender so the receiver knows
        who is talking and can address its reply back.
        """
        agent_id = (inp.get("agent_id") or "").strip()
        message = (inp.get("message") or "").strip()
        if not agent_id or not message:
            return "Error: agent_id and message are required"
        if caller_id and agent_id == caller_id:
            return "Error: an agent cannot message itself"
        with self._lock:
            sub = self.agents.get(agent_id)
        if sub is None:
            return f"Error: Unknown agent '{agent_id}'"
        if sub.status is AgentStatus.RUNNING:
            # Deliver it, do not refuse it. A busy agent is exactly who needs a
            # correction, and "try again when it finishes" makes the sender
            # poll a status it cannot see. The message rides the prompt tail on
            # this agent's next iteration (see ``_system_for``).
            sender = self._source_label(caller_id) if caller_id else "leader"
            with self._lock:
                sub.inbox.append({"from": sender, "text": message[:2000]})
            return (
                f"Queued for {agent_id}, which is mid-turn. It arrives in that agent's "
                "next prompt; no reply is returned here. Use `advisory` for a note "
                "that needs no response."
            )
        if caller_id:
            sender = self._source_label(caller_id)
            framed = (
                f"[Message from peer agent '{sender}' ({caller_id})]\n{message}\n\n"
                "Reply with your response; it will be returned to the sender."
            )
        else:
            framed = (
                f"[Message from your leader]\n{message}\n\nReply with your response; it will be returned to the leader."
            )
        return self._run(sub, framed)

    def _t_list(self) -> str:
        snap = self.snapshot()
        if not snap:
            return "No agents created yet. Use agent_create to define one."
        lines = ["ID    TIER     STATUS    NAME                  PARENT"]
        for a in snap:
            tier = "leader" if a.get("leader") else f"d{a['depth']}"
            lines.append(f"{a['id']:<5} {tier:<8} {a['status']:<9} {a['name'][:20]:<21} {a['parent_id'] or '-'}")
        return "\n".join(lines)

    def _t_advisory(self, inp: dict, caller_id: str | None) -> str:
        text = (inp.get("text") or "").strip()
        if not text:
            digest = self.advisories.digest(max_items=12, max_chars=1200)
            return digest or "Advisory board is empty."
        source = self._source_label(caller_id)
        self.advisories.post(source, text)
        self._notify("advisory", self.agents.get(caller_id) if caller_id else None)
        return f"Advisory posted as [{source}]. Peers and the leader will see it on their next turn."

    def _source_label(self, caller_id: str | None) -> str:
        if not caller_id:
            return "leader"
        with self._lock:
            sub = self.agents.get(caller_id)
        return sub.name[:24] if sub else caller_id

    def post_advisory(self, source: str, text: str) -> dict[str, str]:
        """Public entry: leader/user/TUI post an advisory directly."""
        item = self.advisories.post(source, text)
        self._notify("advisory", None)
        return item

    def advisory_digest(self, exclude: str | None = None, max_items: int = 6, max_chars: int = 600) -> str:
        return self.advisories.digest(max_items=max_items, max_chars=max_chars, exclude=exclude)

    def _t_get(self, inp: dict) -> str:
        agent_id = (inp.get("agent_id") or "").strip()
        if not agent_id:
            return "Error: No agent_id provided"
        with self._lock:
            sub = self.agents.get(agent_id)
        if sub is None:
            return f"Error: Unknown agent '{agent_id}'"
        return self.get_transcript(agent_id)[-6000:]

    def _t_drive_start(self, inp: dict, caller_id: str | None) -> str:
        goal = (inp.get("goal") or "").strip()
        if not goal:
            return "Error: No goal provided"
        try:
            max_rounds = max(1, int(inp.get("max_rounds", 40)))
        except (TypeError, ValueError):
            return "Error: max_rounds must be an integer"

        with self._lock:
            drive_id = f"d{self._next_drive_id}"
            self._next_drive_id += 1
            unit = DriveUnit(
                id=drive_id,
                goal=goal,
                max_rounds=max_rounds,
                owner_id=caller_id,
            )
            self.drives[drive_id] = unit

        def _runner() -> None:
            from .autodrive import run_auto_drive

            def _on_turn(turn) -> None:
                unit.rounds = max(unit.rounds, turn.round)
                if turn.speaker == "driver":
                    unit.last_driver = turn.text
                else:
                    unit.last_worker = turn.text
                unit.updated_at = _now()
                self._notify("drive", None)

            def _on_report(text: str) -> None:
                unit.outbox.append(f"[r{unit.rounds}] {text}")
                unit.updated_at = _now()
                self._notify("drive", None)

            try:
                transcript_path = self._project_root() / ".ryu" / "autodrive" / f"{drive_id}.md"
                result = run_auto_drive(
                    self.agent,
                    goal,
                    max_rounds=max_rounds,
                    use_tools=True,
                    on_turn=_on_turn,
                    on_report=_on_report,
                    transcript_path=transcript_path,
                )
                unit.status = result.status
                unit.rounds = result.rounds
                unit.last_driver = result.final_driver_message
                unit.last_worker = result.final_worker_message
            except Exception as e:  # noqa: BLE001 — never crash the host
                log.exception("drive unit %s failed", drive_id)
                unit.status = "failed"
                unit.error = str(e)
            finally:
                unit.updated_at = _now()
                try:
                    self.advisories.post(
                        f"drive:{unit.id}",
                        f"drive unit {unit.id} finished — {unit.status} after "
                        f"{unit.rounds} rounds; {len(unit.outbox)} report(s) pushed. "
                        f'Collect with drive_close {{drive_id: "{unit.id}"}}.',
                    )
                except Exception:
                    log.debug("advisory post for drive %s failed", unit.id, exc_info=True)
                self._notify("drive", None)

        t = self._start_thread(_runner, name=f"ryu-drive-{drive_id}")
        with self._lock:
            self._drive_threads[drive_id] = t
        self._notify("drive", None)
        return (
            f"Started drive unit {drive_id} (background, up to {max_rounds} rounds).\n"
            f"Goal: {goal[:200]}\n"
            "It runs a Driver directing a Worker autonomously. Poll with "
            f'drive_status {{drive_id: "{drive_id}"}} to see progress and any '
            "pushed reports; drive_close to terminate and collect the summary."
        )

    def _t_drive_status(self, inp: dict) -> str:
        drive_id = (inp.get("drive_id") or "").strip()
        if not drive_id:
            with self._lock:
                units = list(self.drives.values())
            if not units:
                return 'No drive units. Start one with drive_start {goal: "…"}.'
            lines = ["ID    STATUS       ROUNDS  REPORTS  GOAL"]
            for u in units:
                lines.append(f"{u.id:<5} {u.status:<12} {u.rounds:<7} {len(u.outbox):<8} {u.goal[:40]}")
            return "\n".join(lines)

        with self._lock:
            unit = self.drives.get(drive_id)
        if unit is None:
            return f"Error: Unknown drive unit '{drive_id}'"

        wait = inp.get("wait")
        if wait:
            try:
                timeout = float(wait) if wait is not True else 30.0
            except (TypeError, ValueError):
                timeout = 30.0
            with self._lock:
                t = self._drive_threads.get(drive_id)
            if t is not None:
                t.join(timeout=max(0.0, min(timeout, 60.0)))

        done = unit.status not in ("running",)
        reports = "\n".join(f"  • {r}" for r in unit.outbox) or "  (none yet)"
        lines = [
            f"drive {unit.id} — status: {unit.status} ({unit.rounds} rounds)",
            f"goal: {unit.goal}",
            f"reports pushed to leader:\n{reports}",
        ]
        if unit.error:
            lines.append(f"error: {unit.error}")
        if unit.last_driver:
            lines.append(f"latest driver: {unit.last_driver[:600]}")
        if not done:
            lines.append("(still running — call drive_status again, add wait:N to block, or drive_close to stop it)")
        return "\n".join(lines)

    def _t_drive_close(self, inp: dict) -> str:
        drive_id = (inp.get("drive_id") or "").strip()
        if not drive_id:
            return "Error: No drive_id provided"
        with self._lock:
            unit = self.drives.get(drive_id)
            t = self._drive_threads.get(drive_id)
        if unit is None:
            return f"Error: Unknown drive unit '{drive_id}'"

        if t is not None and t.is_alive():
            t.join(timeout=2.0)
        if unit.status == "running":
            unit.status = "closed"
            unit.updated_at = _now()
        reports = "\n".join(f"  • {r}" for r in unit.outbox) or "  (none)"
        return (
            f"Closed drive unit {unit.id} — final status: {unit.status} "
            f"({unit.rounds} rounds).\n"
            f"goal: {unit.goal}\n"
            f"reports pushed:\n{reports}\n"
            f"final driver message: {unit.last_driver[:800]}"
        )

    def _run(self, sub: SubAgent, user_text: str) -> str:
        with self._lock:
            if sub.status is AgentStatus.RUNNING:
                return f"Error: Agent {sub.id} is already running"
            sub.status = AgentStatus.RUNNING
            sub.error = ""
            sub.updated_at = _now()
        self._notify("start", sub)

        sub.messages.append({"role": "user", "content": [{"type": "text", "text": user_text}]})
        try:
            result = self._loop(sub)
            sub.status = AgentStatus.DONE
            sub.result = result
            return result
        except Exception as e:
            log.exception("subagent %s crashed", sub.id)
            sub.status = AgentStatus.ERROR
            sub.error = str(e)
            return f"Error: agent {sub.id} failed: {e}"
        finally:
            self._fleet(sub, "phase", "idle")
            self.file_claims.release(f"{sub.id}:{sub.name[:16]}")
            sub.updated_at = _now()
            self._persist(sub)
            self._notify("finish", sub)

    def _loop(self, sub: SubAgent) -> str:
        tools = self._tools_for(sub)
        executor = getattr(self.agent, "tool_executor", None)
        # Claim this thread as the agent's, so background jobs it spawns are
        # tagged and their completion notices come back to it. Workers run on a
        # ThreadPoolExecutor, so the previous owner must be restored — the same
        # thread serves another agent next.
        prev_owner = None
        if executor is not None and hasattr(executor, "set_job_owner"):
            prev_owner = executor.current_job_owner()
            executor.set_job_owner(sub.id)
        try:
            return self._loop_inner(sub, tools)
        except Exception as exc:
            # A crashed run has no return to funnel, but its workers are still
            # owed somewhere: hand them off now (no wait) and carry any report
            # that already landed in the error the dispatcher sees.
            settled = self._settle_exit(sub, "", [], timeout=0.0)
            if settled:
                raise RuntimeError(f"{exc}\n\n{settled}") from exc
            raise
        except BaseException:
            # sys.exit()/GeneratorExit inside a tool: hand the workers off so
            # their reports are not queued for this dead agent, then re-raise the
            # original object. Wrapping it would let _bg_run's ``except
            # Exception`` swallow a shutdown as an ordinary failed dispatch.
            try:
                self._settle_exit(sub, "", [], timeout=0.0)
            except Exception:  # noqa: BLE001 — never mask the original
                log.debug("settle on BaseException failed for %s", sub.id, exc_info=True)
            raise
        finally:
            if executor is not None and hasattr(executor, "set_job_owner"):
                executor.set_job_owner(prev_owner)

    def _loop_inner(self, sub: SubAgent, tools: list[dict[str, Any]]) -> str:
        last_text = ""
        rerouted: list[str] = []
        if sub.model or sub.backend:
            try:
                _, _, client = self._backend_for(
                    sub.backend or getattr(self.agent.config, "backend", "") or "", sub.model
                )
            except Exception as e:
                return f"Error: agent {sub.id} backend unavailable: {e}"
            send = client.send_message
            send_cfg = getattr(client, "config", None)
        else:
            send = getattr(self.agent, "_send_message", None) or self.agent.api.send_message
            send_cfg = getattr(self.agent, "config", None)
        try:
            tracer = getattr(self.agent, "tracer", None)
        except Exception:
            tracer = None
        for i in range(self.max_iterations):
            # Rebuilt per iteration, not hoisted: the tail carries the advisory
            # digest, which is how peer activity and "report ready" notices
            # reach the agent. Computing it once before the loop meant a
            # coordinator that background-dispatched still never learned its
            # own workers had finished — the leader refreshes every turn, so
            # only subagents were blind. The digest is length-capped, so the
            # cost is a few hundred tokens, and the stable prefix above it is
            # unchanged either way.
            with self._lock:
                rendered = len(sub.inbox)
            stable, volatile = self._system_parts(sub)
            self._auto_evict(sub)
            outgoing = sub.messages
            if volatile and outgoing:
                from .ir import STATUS_MESSAGE_KEY

                outgoing = [
                    *outgoing,
                    {"role": "user", "content": [{"type": "text", "text": volatile}], STATUS_MESSAGE_KEY: True},
                ]
            self._fleet(sub, "phase", "model")
            _t0 = time.monotonic()
            resp = traced_send(
                tracer,
                f"agent:{sub.id}",
                send,
                outgoing,
                system=stable,
                tools_override=tools,
                config=send_cfg,
            )
            self._fleet(sub, "call", resp, time.monotonic() - _t0)
            # The inbox was rendered into the system prompt this request carried,
            # so it is delivered once the call returns. Drained here rather than
            # at render time (a failed send would lose it), and only the messages
            # counted before rendering: one that arrived during the request was
            # not in it and must ride the next one.
            if rendered:
                with self._lock:
                    for _ in range(min(rendered, len(sub.inbox))):
                        sub.inbox.popleft()
            self._record_cost(resp)
            content = resp.get("content", [])
            sub.messages.append({"role": "assistant", "content": content})
            # Same contract as the leader loop: the turn that produced a big
            # result keeps it inline, then the next turn swaps in an id stub.
            self._apply_result_policy(sub)
            sub.iterations += 1
            sub.updated_at = _now()
            self._notify("turn", sub)

            texts = [b.get("text", "") for b in content if b.get("type") == "text"]
            tool_uses = [b for b in content if b.get("type") == "tool_use"]
            if texts:
                last_text = "\n".join(t for t in texts if t).strip() or last_text

            stop = resp.get("stop_reason")
            if stop in ("max_tokens", "refusal", "context_exceeded", "api_error"):
                # A subagent turn the provider cut short (or declined) must not
                # run its truncated tool calls, and must say so rather than
                # returning the partial text as a finished report.
                if tool_uses:
                    sub.messages[-1] = {
                        "role": "assistant",
                        "content": [b for b in content if b.get("type") != "tool_use"]
                        or [{"type": "text", "text": last_text or ""}],
                    }
                tag = {
                    "max_tokens": "output cap reached; report truncated",
                    "refusal": "model declined the request",
                    "context_exceeded": "context window exceeded",
                    "api_error": "provider returned an unrecognised stop reason",
                }[stop]
                cut = (last_text + f"\n\n[INCOMPLETE: {tag}]").strip() if last_text else f"[INCOMPLETE: {tag}]"
                return self._settle_exit(sub, cut, rerouted)
            if not tool_uses or stop in ("end_turn", "stop_sequence"):
                if tool_uses:
                    sub.messages[-1] = {
                        "role": "assistant",
                        "content": [b for b in content if b.get("type") != "tool_use"]
                        or [{"type": "text", "text": last_text or ""}],
                    }
                pending = self._children_inflight(sub.id)
                late, stragglers = self._await_children(sub) if pending else (self._job_notice_for(sub), [])
                rerouted.extend(stragglers)
                if late:
                    sub.messages.append(
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "text",
                                    "text": f"{late}\n\nYour workers have reported. Integrate their results "
                                    "and give your final report.",
                                }
                            ],
                        }
                    )
                    continue
                return self._settle_exit(sub, last_text or ("" if rerouted else "(agent produced no final report)"), rerouted)

            tool_results = []
            for tu in tool_uses:
                name = tu.get("name", "")
                tinp = tu.get("input", {}) or {}
                conflicts: list[str] = []
                self._fleet(sub, "phase", phase_for_tool(name), name)
                if name in AGENT_TOOL_NAMES:
                    out = self.handle_tool(name, tinp, caller_id=sub.id)
                else:
                    write_paths = _write_paths_of(name, tinp)
                    if write_paths:
                        conflicts = self.file_claims.claim(f"{sub.id}:{sub.name[:16]}", write_paths)
                    out = self.agent.tool_executor.exec_tool(tu)
                    if conflicts:
                        out = (
                            (out or "") + "\n\n[WRITE-CONFLICT WARNING] Files also claimed by a "
                            "concurrently running agent: "
                            + "; ".join(conflicts)
                            + ". Verify your change was not overwritten (re-read the "
                            "file) and coordinate via advisory or your leader."
                        )
                if isinstance(out, _control_result_cls()):
                    out = "(control signal suppressed — not available to subagents)"
                elif name not in AGENT_TOOL_NAMES and not conflicts:
                    # Bound the result before it enters history. exec_tool returns
                    # bash output whole by design (see _format_bash_output); the
                    # elision policy lives in prepare_result, and subagents used
                    # to skip it — one `grep -rn` over MB-scale JSON grew a
                    # worker's context to 2.9M tokens against a 1M limit, so
                    # every later request was rejected at the API layer.
                    #
                    # A result carrying a write-conflict warning is exempt: it is
                    # a safety notice the agent must still see next turn, and the
                    # stub would erase it along with the output.
                    out = self._bound_result(name, tinp, tu.get("id") or "", out)
                tool_results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": tu.get("id"),
                        "content": out if out else f"{name} completed successfully.",
                    }
                )
            # A background job this agent started is its result, not a poll
            # target — hand it back in the same message as the tool results.
            notice = self._job_notice_for(sub)
            if notice:
                tool_results.append({"type": "text", "text": notice})
            if self.max_iterations - i - 1 == 2:
                tool_results.append(
                    {"type": "text", "text": "[2 rounds left before your iteration cap: write your final report now.]"}
                )
            sub.messages.append({"role": "user", "content": tool_results})

        return self._settle_exit(sub, self._final_report_at_cap(sub, send, tools, last_text), rerouted)

    def _settle_exit(self, sub: SubAgent, text: str, rerouted: list[str], timeout: float | None = None) -> str:
        """The single exit funnel for a run: no background worker's report is left behind.

        Every return from ``_loop_inner`` goes through here. Workers still owed
        to *sub* are waited for (``_await_children``); those that report are
        appended to *text*, because this agent will not run again to integrate
        them, and those still running at the deadline are re-routed to *sub*'s
        dispatcher. *rerouted* holds ids an earlier wait in this run already
        handed off. Any hand-off adds the INCOMPLETE marker, so the dispatcher
        knows reports are still on their way. *text*, which may be a real final
        report, is always kept.
        """
        if self._children_inflight(sub.id):
            late, stragglers = self._await_children(sub, **({} if timeout is None else {"timeout": timeout}))
        else:
            late, stragglers = self._job_notice_for(sub), []
        ids = [*rerouted, *stragglers]
        parts = [p for p in (text, late) if p]
        if ids:
            to = f"agent {sub.parent_id}" if sub.parent_id else "the session leader"
            parts.append(
                f"[INCOMPLETE: {len(ids)} worker(s) still running ({', '.join(ids)}); "
                f"their reports will be delivered to {to} as [AGENT REPORT] messages]"
            )
        return "\n\n".join(parts)

    def _final_report_at_cap(self, sub: SubAgent, send: Any, tools: list[dict[str, Any]], last_text: str) -> str:
        """One last call asking for the report, so a capped agent's findings survive.

        Tools stay on the request (same cache prefix); any tool calls the model
        still makes are dropped unexecuted.
        """
        marker = "[agent halted: iteration cap reached]"
        ask = {
            "type": "text",
            "text": "[Iteration cap reached. Tools are disabled. Reply now with your final report: "
            "findings, what you changed, and what is unfinished.]",
        }
        if sub.messages and sub.messages[-1].get("role") == "user":
            last = sub.messages[-1]
            content = last.get("content")
            if isinstance(content, str):
                content = [{"type": "text", "text": content}]
            last["content"] = [*(content or []), ask]
        else:
            sub.messages.append({"role": "user", "content": [ask]})
        try:
            stable, _volatile = self._system_parts(sub)
            resp = send(sub.messages, system=stable, tools_override=tools)
            self._record_cost(resp)
        except Exception:
            log.debug("final report call failed for %s", sub.id, exc_info=True)
            return (last_text + "\n" + marker).strip()
        content = [b for b in resp.get("content", []) if b.get("type") != "tool_use"]
        text = "\n".join(b.get("text", "") for b in content if b.get("type") == "text").strip()
        sub.messages.append({"role": "assistant", "content": content or [{"type": "text", "text": text or ""}]})
        sub.iterations += 1
        sub.updated_at = _now()
        return ((text or last_text) + "\n" + marker).strip()

    def _job_notice_for(self, sub: SubAgent) -> str:
        """This agent's background-job completions, or "".

        Scoped by agent id so a subagent receives only the jobs it started —
        the queue is on the shared executor, and an unscoped drain would let
        whichever loop ran first steal another's result.
        """
        executor = getattr(self.agent, "tool_executor", None)
        drain = getattr(executor, "drain_job_completions", None)
        if drain is None:
            return ""
        try:
            done = drain(sub.id)
        except Exception:
            log.debug("job notice drain failed for agent %s", sub.id, exc_info=True)
            return ""
        if not done:
            return ""
        return "\n\n".join(item["text"] for item in done)

    def _bound_result(self, tool_name: str, inp: dict[str, Any], tool_use_id: str, out: str) -> str:
        """Route a subagent tool result through the executor's elision policy.

        Duck-typed leaders (and tests) may supply an executor with only
        ``exec_tool``; those keep the old pass-through behaviour rather than
        crashing the subagent loop.
        """
        te = getattr(self.agent, "tool_executor", None)
        prepare = getattr(te, "prepare_result", None)
        if prepare is None:
            return out
        try:
            return prepare(tool_name, inp, tool_use_id, out)
        except Exception:
            log.debug("prepare_result failed for %s in agent loop", tool_name, exc_info=True)
            return out

    def _auto_evict(self, sub: SubAgent) -> None:
        """The leader's budget-triggered compaction, applied to a subagent.

        History stays append-only until :meth:`ContextManager.should_compact`;
        then it is replaced once by a ``[COMPACTION CONTEXT]`` summary plus the
        in-flight user message (the deterministic digest stands in if the
        summary call fails). Each agent gets its own accountant so its turns
        are never scored against the leader's pins.
        """
        mgrs = self.__dict__.setdefault("_context_mgrs", {})
        cm = mgrs.get(sub.id)
        if cm is None:
            api = getattr(self.agent, "api", None)
            config = getattr(self.agent, "config", None)
            if api is None or config is None:
                return
            try:
                from .context import ContextManager

                cm = ContextManager(config, api)
            except Exception:
                log.debug("no context manager for agent %s", sub.id, exc_info=True)
                return
            mgrs[sub.id] = cm
        try:
            if not cm.should_compact(sub.messages):
                return
            summarize = getattr(self.agent, "_crashover_summary", None)
            summary = summarize("agent_compact", messages=sub.messages) if summarize else ""
            if not summary:
                digest = getattr(self.agent, "_build_crashover_context", None)
                summary = digest(sub.messages) if digest else ""
                log.warning("agent %s: compaction summary call returned nothing; using the digest", sub.id)
            tail = sub.messages[-1] if sub.messages and sub.messages[-1].get("role") == "user" else None
            carry = getattr(self.agent, "_carry_user_message", None)
            carried = carry(tail) if carry else None
            sub.messages = [
                {"role": "user", "content": [{"type": "text", "text": f"[COMPACTION CONTEXT]\n{summary}"}]},
                {"role": "assistant", "content": [{"type": "text", "text": "Understood. I have the compaction context."}]},
                carried or {"role": "user", "content": [{"type": "text", "text": "Compaction complete. Continue."}]},
            ]
            cm.reset_anchor()
            log.info("agent %s: auto-compacted", sub.id)
        except Exception:
            log.debug("auto-compact failed for agent %s", sub.id, exc_info=True)

    def _apply_result_policy(self, sub: SubAgent) -> None:
        """Swap results this agent has already read for id stubs.

        Mirrors the leader loop: called after the assistant turn is appended,
        so the result was billed once at full size and the next turn carries
        only the stub. Without this a subagent's history is append-only and a
        single oversized tool result rides along in every subsequent request.
        """
        te = getattr(self.agent, "tool_executor", None)
        if te is None:
            return
        try:
            te.apply_stubs(sub.messages)
        except Exception:
            log.debug("stub application failed for agent %s", sub.id, exc_info=True)

    def _tools_for(self, sub: SubAgent) -> list[dict[str, Any]]:
        allowed = set(SUBAGENT_BASE_TOOLS)
        allowed.add("advisory")
        if sub.leader:
            allowed |= LEADER_EXTRA_TOOLS
            if sub.depth < self.max_depth:
                allowed |= AGENT_TOOL_NAMES
        elif sub.depth < self.max_depth:
            allowed |= AGENT_TOOL_NAMES - DRIVE_TOOL_NAMES
        return [t for t in self.agent.config.tools if t.get("name") in allowed]

    def _resolve_override(self, inp: dict[str, Any]) -> tuple[str, str, str]:
        """Resolve optional ``model``/``backend`` overrides at create time.

        Returns ``(model, backend, error)``. Both empty means "inherit the
        leader", which is the pre-existing behaviour and keeps every agent
        created before this existed working unchanged.

        Validation here is deliberately *name-only*: it confirms the backend is
        one ryu knows and expands profile aliases to the id that will actually
        be billed. It does NOT construct the client, so creating twenty cheap
        workers cannot demand credentials or open connections before any work
        is dispatched. Construction happens once, lazily, in ``_backend_for``.
        """
        model = str(inp.get("model") or "").strip()
        backend = str(inp.get("backend") or "").strip().lower()
        if not model and not backend:
            return "", "", ""

        from .profiles import BACKEND_NAMES, get_endpoint, get_profile

        target = backend or getattr(self.agent.config, "backend", "") or ""
        profile = get_profile(target)
        if profile is None:
            if backend and get_endpoint(backend) is None:
                known = ", ".join(BACKEND_NAMES)
                return "", "", f"Error: unknown backend '{backend}'. Available: {known}"
            resolved = model or getattr(self.agent.config, "model", "")
        else:
            resolved = profile.resolve(model)
        return resolved, target, ""

    def _project_root(self) -> Path:
        """The *session's* project directory, never the ambient cwd.

        Agent work is done on behalf of a session, so it must land in that
        session's project. Reading ``Path.cwd()`` here would silently target
        whatever directory the process booted in — wrong for every project
        but the first.
        """
        root = getattr(self.agent, "project_root", None)
        return Path(root) if root else Path.cwd()

    def _start_thread(self, target: Any, *args: Any, name: str = "") -> threading.Thread:
        """Run *target* in a daemon thread that INHERITS this turn's context.

        A bare ``threading.Thread`` starts with an empty ``contextvars``
        context, so the turn binding (session + project bundle) is invisible
        inside it and every project-scoped read falls back to the active
        session. A subagent dispatched from a turn on project B would then act
        on whichever project the terminal is showing.
        """
        ctx = contextvars.copy_context()
        thread = threading.Thread(target=ctx.run, args=(target, *args), name=name, daemon=True)
        thread.start()
        return thread

    def _backend_for(self, backend: str, model: str) -> tuple[str, str, Any]:
        """Return ``(model, backend, client)`` for an override pair, cached.

        ``backend`` empty means the leader's. ``model`` empty means the target
        backend's default. Profile aliases are expanded here so the caller
        sees the id that will actually be billed, and the client is cached per
        pair so twenty cheap workers share one connection pool.

        Deliberately NOT routed through ``agent._send_message``: that path
        applies free-model failover, which would silently serve a request from
        a different model than the one the caller named.
        """
        from .profiles import get_profile

        # Codex creates a process for every send. Its config snapshot includes
        # project location and permissions, which can change between dispatches.
        if (backend or getattr(self.agent.config, "backend", "") or "").strip().lower() == "codex":
            cfg = copy.copy(self.agent.config)
            cfg.backend = "codex"
            cfg.model = model
            return model, "codex", create_backend(cfg)

        key = (backend, model)
        with self._backend_lock:
            hit = self._backends.get(key)
            if hit is not None:
                return hit

        cfg = copy.copy(self.agent.config)
        if backend:
            cfg.backend = backend
        effective_backend = getattr(cfg, "backend", "") or ""
        profile = get_profile(effective_backend)
        resolved = profile.resolve(model) if profile else (model or getattr(cfg, "model", ""))
        cfg.model = resolved
        client = create_backend(cfg)
        value = (resolved, effective_backend, client)
        with self._backend_lock:
            self._backends[key] = value
        return value

    def _system_for(self, sub: SubAgent) -> str:
        """The full subagent prompt as one string (stable body + volatile tail)."""
        stable, volatile = self._system_parts(sub)
        return f"{stable}\n\n{volatile}" if volatile else stable

    def _system_parts(self, sub: SubAgent) -> tuple[str, str]:
        """``(stable, volatile)`` for a subagent request.

        The advisory digest and inbox change between iterations. Kept inside
        ``system`` they invalidated the provider prompt cache for the tools
        block, the system body and every message on every subagent turn; the
        loop now sends them as a trailing status message instead, the same
        placement the leader uses (see ``Ryu.messages_with_status``).
        """
        can_recurse = sub.leader or sub.depth < self.max_depth
        recurse = (
            "You may delegate sub-work: agent_create defines a helper with its own "
            "system instructions (pass leader:true to make it a coordinator), "
            "agent_dispatch runs tasks on helpers (in parallel; with background:true their "
            "[AGENT REPORT]s are delivered to you automatically, and you are held until "
            "they arrive before your final report is returned)."
            if can_recurse
            else "You may NOT create further subagents — complete the work yourself."
        )
        role = (
            f"You are LEADER-TIER agent '{sub.name}' (id {sub.id}) — a coordinator "
            "that plans, delegates to workers, and synthesizes their results"
            if sub.leader
            else f"You are subagent '{sub.name}' (id {sub.id}, depth {sub.depth})"
        )
        advisory = (
            "You SHARE this tree with other agents and the human. Before large or "
            "destructive actions (rebuilds, cache clears, mass edits) post an `advisory`; "
            "check incoming ones below before assuming something is broken."
        )
        digest = self.advisory_digest(exclude=sub.name[:24])
        # Messages that arrived while this agent was working. Last, after the
        # operator instructions, because it is the most time-sensitive thing in
        # the prompt and the cheapest place to lose it is the middle.
        tail: list[str] = [digest] if digest else []
        with self._lock:
            pending = list(sub.inbox)
        if pending:
            lines = ["## Messages while you were working"]
            for item in pending:
                lines.append(f"- [{item.get('from') or 'peer'}] {item.get('text')}")
            tail.append("\n".join(lines))
        stable = (
            f"{role} working under a leader in `{self._project_root()}`.\n"
            "Act with tools rather than describing what could be done; batch independent "
            "calls in one turn and do not re-read what you already have.\n"
            "No human is available — never ask for user input; work autonomously.\n"
            "When the task is complete, reply with a final plain-text report and no tool "
            "calls; that text is returned verbatim to your leader. Report the outcome "
            "first, then only the evidence that proves it (`path:line`, command, key "
            "output). No narration of steps, no preamble, no restating the task.\n"
            f"{advisory}\n"
            f"{recurse}\n"
            "--- OPERATOR INSTRUCTIONS ---\n"
            f"{sub.system_prompt}"
        )
        return stable, "\n\n".join(tail)

    def _fleet(self, sub: SubAgent, what: str, *args: Any) -> None:
        """Mirror a subagent's call or phase into the leader's fleet stats."""
        stats = getattr(self.agent, "__dict__", {}).get("fleet_stats")
        if stats is None:
            return
        key, label = f"agent:{sub.id}", f"{sub.id} {sub.name}"
        try:
            if what == "call":
                resp, dur = args
                inp, read, write, cost = usage_numbers(resp or {})
                stats.record_call(
                    key, label=label, kind="agent", cost=cost, input_tokens=inp,
                    cache_read=read, cache_write=write, duration_s=dur,
                )
            else:
                stats.set_phase(key, args[0], args[1] if len(args) > 1 else "", label=label, kind="agent")
        except Exception:
            log.debug("fleet stats update failed for %s", sub.id, exc_info=True)

    def _record_cost(self, resp: dict[str, Any]) -> None:
        rc = getattr(self.agent, "_record_cost", None)
        if rc is None:
            return
        with self._cost_lock:
            try:
                rc(resp)
            except Exception:
                log.debug("cost recording failed for subagent turn", exc_info=True)

    def _persist(self, sub: SubAgent) -> None:
        """Best-effort observability: write agent spec/state to .ryu/agents/."""
        try:
            import yaml

            agents_dir = self._project_root() / ".ryu" / "agents"
            agents_dir.mkdir(parents=True, exist_ok=True)
            (agents_dir / f"{sub.id}.yaml").write_text(
                yaml.dump(
                    {
                        "id": sub.id,
                        "name": sub.name,
                        "parent_id": sub.parent_id,
                        "depth": sub.depth,
                        "leader": sub.leader,
                        "model": sub.model,
                        "backend": sub.backend,
                        "status": sub.status.value,
                        "iterations": sub.iterations,
                        "system_prompt": sub.system_prompt,
                        "result": sub.result[:2000],
                        "error": sub.error,
                        "created_at": sub.created_at,
                        "updated_at": sub.updated_at,
                    },
                    default_flow_style=False,
                    sort_keys=False,
                    allow_unicode=True,
                )
            )
        except Exception:
            log.debug("failed to persist agent %s", sub.id, exc_info=True)

    def _notify(self, event: str, sub: SubAgent | None) -> None:
        cb = self.on_event
        if cb is None:
            return
        try:
            cb(
                {
                    "event": event,
                    "agent_id": sub.id if sub else None,
                    "status": sub.status.value if sub else None,
                }
            )
        except Exception:
            log.debug("agent event callback failed", exc_info=True)
