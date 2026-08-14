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

Dispatch is blocking from the caller's perspective: the leader's
``agent_dispatch`` tool call returns the aggregated results of every subtask,
so the leader always gets a single response covering all subtasks and can
clarify / re-dispatch / synthesize in its next turn.

Thread model: each dispatch runs in a worker thread (ThreadPoolExecutor).
State mutations on the registry are guarded by an RLock; per-agent message
lists are only touched by the single thread running that agent.
``on_event`` is invoked (from worker threads) on every status transition so
a UI can refresh live — TUI bridges it with ``call_from_thread``.
"""

from __future__ import annotations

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

log = logging.getLogger("ryu")

# Tools a subagent may use directly (no context/session-mutating tools).
SUBAGENT_BASE_TOOLS = {
    "bash",
    "str_replace_based_edit_tool",
    "multi_file_read",
    "multi_file_edit",
    "file_overview",
    "search_files",
    "diff_files",
    "build",
    "run",
    "test",
}

# Orchestration tools — routed through AgentOrchestrator.handle_tool, never
# through the leader's ToolExecutor handlers (caller context matters).
AGENT_TOOL_NAMES = {
    "agent_create",
    "agent_templates",
    "agent_run_template",
    "agent_dispatch",
    "agent_send",
    "agent_list",
    "agent_get",
    "advisory",
    "drive_start",
    "drive_status",
    "drive_close",
}

# Supervised auto-drive unit tools — a coordinator privilege. The leader (and
# leader-tier subagents) may spawn a background Driver↔Worker unit, poll its
# progress, and close it out. Ordinary workers are denied these to keep the
# delegation tree legible and bounded.
DRIVE_TOOL_NAMES = {
    "drive_start",
    "drive_status",
    "drive_close",
}

# Tools a *leader-tier* subagent may use: the full base toolset plus the
# context/session-mutating tools that ordinary workers are denied.  Leaders
# are long-lived coordinators, so they get observability + orchestration
# regardless of depth.  They still cannot touch the human-only or
# process-restarting tools (get_user_input, upgrade, finish, set_system).
LEADER_EXTRA_TOOLS = {
    "task_create",
    "task_list",
    "task_get",
    "task_update",
    "task_complete",
    "task_next",
    "memory",
    "tool_help",
    "apply_patch",
    "checkpoint",
}


class AgentStatus(str, Enum):
    IDLE = "idle"
    RUNNING = "running"
    DONE = "done"
    ERROR = "error"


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
    status: str = "running"          # running|achieved|unreachable|max_rounds|failed|closed
    rounds: int = 0
    max_rounds: int = 40
    owner_id: str | None = None      # leader=None, or a leader-tier subagent id
    outbox: list[str] = field(default_factory=list)   # Driver→leader pushed reports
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
            # Collapse an immediate duplicate from the same source (idempotent
            # re-posts shouldn't grow the board).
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
        if tool_name == "str_replace_based_edit_tool":
            if (tool_input.get("command") or "") != "view":
                p = tool_input.get("path")
                return [p] if p else []
        elif tool_name == "multi_file_edit":
            return sorted({e.get("path") for e in tool_input.get("edits", []) if e.get("path")})
        elif tool_name == "apply_patch":
            import re as _re
            patch = tool_input.get("patch") or ""
            # Capture the raw target first so deletion hunks (+++ /dev/null)
            # can be filtered before prefix-stripping eats the leading slash.
            raw = _re.findall(r"^\+\+\+ (\S+)", patch, _re.MULTILINE)
            out = set()
            for f in raw:
                f = f.split("\t")[0]
                if f == "/dev/null":
                    continue
                out.add(_re.sub(r"^[ab]/", "", f))
            return sorted(out)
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
        self._claims: dict[str, str] = {}  # normalized path -> agent label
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
        # Shared cross-agent situational-awareness bulletin (see AdvisoryBoard).
        self.advisories = AdvisoryBoard()
        # Advisory write-claim tracking across concurrently running agents.
        self.file_claims = FileClaimRegistry()
        # Supervised background auto-drive units (see DriveUnit / drive_* tools).
        self.drives: dict[str, DriveUnit] = {}
        self._drive_threads: dict[str, threading.Thread] = {}
        self._next_drive_id = 1
        # UI hook: called with {"event": str, "agent_id": str} on transitions.
        # Invoked from worker threads — bridge appropriately (call_from_thread).
        self.on_event: Callable[[dict[str, Any]], None] | None = None

    # ── public observability ──────────────────────────────────────────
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
                    "updated_at": a.updated_at,
                }
                for a in self.agents.values()
            ]

    def get_transcript(self, agent_id: str) -> str:
        with self._lock:
            sub = self.agents.get(agent_id)
        if sub is None:
            return f"(unknown agent {agent_id})"
        header = (
            f"agent {sub.id} '{sub.name}' — {sub.status.value}"
            f" (depth {sub.depth}, {sub.iterations} iterations)\n"
            f"{'─' * 50}\n"
            f"[system] {sub.system_prompt[:300]}\n"
            f"{'─' * 50}\n"
        )
        return header + format_transcript(sub.messages)

    # ── tool entry point (leader AND subagents route here) ────────────
    def handle_tool(self, name: str, inp: dict[str, Any], caller_id: str | None = None) -> str:
        """Execute an agent_* tool on behalf of the leader (caller_id=None)
        or a subagent (caller_id=<its id>, enabling recursive delegation)."""
        try:
            if name == "agent_create":
                return self._t_create(inp, caller_id)
            if name == "agent_templates":
                return format_template_table()
            if name == "agent_run_template":
                return self._t_run_template(inp, caller_id)
            if name == "agent_dispatch":
                return self._t_dispatch(inp, caller_id)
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
        except Exception as e:  # never let orchestration kill the main loop
            log.exception("agent tool %s failed", name)
            return f"Error executing {name}: {e}"

    # ── tool implementations ──────────────────────────────────────────
    def _t_create(self, inp: dict, caller_id: str | None) -> str:
        name = (inp.get("name") or "").strip()
        system_prompt = (inp.get("system_prompt") or "").strip()
        leader = bool(inp.get("leader", False))
        # Templated agents: `template` seeds name/prompt/tier from a named,
        # battle-tested definition; explicit fields override template values.
        template_name = (inp.get("template") or "").strip()
        if template_name:
            tpl = get_template(template_name)
            if tpl is None:
                return (
                    f"Error: unknown template '{template_name}'.\n"
                    + format_template_table()
                )
            name = name or tpl.name
            system_prompt = system_prompt or tpl.system_prompt
            if "leader" not in inp:
                leader = tpl.leader
        if not name:
            return "Error: No name provided"
        if not system_prompt:
            return "Error: No system_prompt provided (or pass template: \"<name>\")"
        depth = 1
        if caller_id:
            with self._lock:
                parent = self.agents.get(caller_id)
            depth = (parent.depth + 1) if parent else 1
        if depth > self.max_depth:
            return f"Error: max agent depth ({self.max_depth}) exceeded — complete this work yourself"
        with self._lock:
            agent_id = f"a{self._next_id}"
            self._next_id += 1
            sub = SubAgent(
                id=agent_id, name=name, system_prompt=system_prompt,
                parent_id=caller_id, depth=depth, leader=leader,
            )
            self.agents[agent_id] = sub
        self._notify("create", sub)
        # Recursion is depth-bounded for everyone — leader tier grants a
        # broader toolset, not an unbounded delegation chain. A leader at the
        # depth cap must do its remaining coordination without new children.
        can_recurse = depth < self.max_depth
        recurse = " It may delegate further (agent_create/agent_dispatch)." if can_recurse else ""
        tier = "leader-tier coordinator" if leader else f"worker (depth {depth})"
        return (
            f"Created agent {agent_id} '{name}' — {tier}.{recurse}\n"
            f"Dispatch work with agent_dispatch: {{dispatches: [{{agent_id: \"{agent_id}\", task: \"...\"}}]}}"
        )

    def _t_dispatch(self, inp: dict, caller_id: str | None) -> str:
        dispatches = inp.get("dispatches") or []
        if not dispatches:
            return "Error: No dispatches provided"
        parallel = inp.get("parallel", True)

        # Validate everything up front — fail fast before any work starts.
        jobs: list[tuple[SubAgent, str]] = []
        for d in dispatches:
            agent_id = (d.get("agent_id") or "").strip()
            task = (d.get("task") or "").strip()
            if not agent_id or not task:
                return "Error: every dispatch needs agent_id and task"
            with self._lock:
                sub = self.agents.get(agent_id)
            if sub is None:
                return f"Error: Unknown agent '{agent_id}' — create it first with agent_create"
            if sub.status is AgentStatus.RUNNING:
                return f"Error: Agent {agent_id} is already running"
            if caller_id and agent_id == caller_id:
                return "Error: an agent cannot dispatch to itself"
            jobs.append((sub, task))

        # Per-batch wall-clock ceiling — deliberately short (default 60s) so
        # a dispatch never holds the leader's turn hostage. On timeout the
        # batch goes async: finished agents report, stragglers keep running
        # in background threads and are collected via agent_get/agent_send.
        timeout = float(getattr(self.agent.config, "agent_dispatch_timeout", 60.0) or 0) or None
        if len(jobs) == 1 or not parallel:
            results = [self._run(sub, task) for sub, task in jobs]
        else:
            workers = min(len(jobs), self.max_concurrency)
            pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="ryu-agent")
            futures = [pool.submit(self._run, sub, task) for sub, task in jobs]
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
                        f"agent_list / agent_get {{agent_id: \"{sub.id}\"}}, or "
                        "agent_send once it is idle to collect its report."
                    )
            pool.shutdown(wait=False, cancel_futures=False)

        # Aggregate: the leader receives ALL subtask outcomes in one response
        # so it can clarify, re-dispatch, or mark work complete.
        sections = []
        for (sub, _task), result in zip(jobs, results, strict=True):
            sections.append(
                f"=== agent {sub.id} '{sub.name}' — {sub.status.value} ===\n{result}"
            )
        footer = (
            "\n--- all dispatches complete ---\n"
            "Review the results above. Use agent_send to clarify with a specific "
            "agent, agent_dispatch to assign follow-up work, or synthesize and proceed."
        )
        return "\n\n".join(sections) + footer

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
            return (
                f"Error: Agent {agent_id} is busy (running). Try again after it "
                "finishes, or post an `advisory` to reach it asynchronously."
            )
        # Attribute peer/leader messages so the receiver knows the sender and
        # that a reply is expected back through the same channel.
        if caller_id:
            sender = self._source_label(caller_id)
            framed = (
                f"[Message from peer agent '{sender}' ({caller_id})]\n{message}\n\n"
                "Reply with your response; it will be returned to the sender."
            )
        else:
            framed = (
                f"[Message from your leader]\n{message}\n\n"
                "Reply with your response; it will be returned to the leader."
            )
        return self._run(sub, framed)

    def _t_run_template(self, inp: dict, caller_id: str | None) -> str:
        """One-shot: instantiate a template and immediately dispatch a task."""
        template_name = (inp.get("template") or "").strip()
        task = (inp.get("task") or "").strip()
        if not template_name or not task:
            return "Error: template and task are required"
        created = self._t_create({"template": template_name}, caller_id)
        if created.startswith("Error"):
            return created
        # Recover the id from the registry rather than parsing prose.
        with self._lock:
            agent_id = f"a{self._next_id - 1}"
        return self._t_dispatch(
            {"dispatches": [{"agent_id": agent_id, "task": task}]}, caller_id
        )

    def _t_list(self) -> str:
        snap = self.snapshot()
        if not snap:
            return "No agents created yet. Use agent_create to define one."
        lines = ["ID    TIER     STATUS    NAME                  PARENT"]
        for a in snap:
            tier = "leader" if a.get("leader") else f"d{a['depth']}"
            lines.append(
                f"{a['id']:<5} {tier:<8} {a['status']:<9} {a['name'][:20]:<21} {a['parent_id'] or '-'}"
            )
        return "\n".join(lines)

    # ── advisory board (cross-agent situational awareness) ────────────
    def _t_advisory(self, inp: dict, caller_id: str | None) -> str:
        text = (inp.get("text") or inp.get("message") or "").strip()
        if not text:
            # No text → treat as a read of the current board.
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

    # ── supervised auto-drive units ───────────────────────────────────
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
                id=drive_id, goal=goal, max_rounds=max_rounds, owner_id=caller_id,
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
                transcript_path = (
                    Path.cwd() / ".ryu" / "autodrive" / f"{drive_id}.md"
                )
                result = run_auto_drive(
                    self.agent, goal, max_rounds=max_rounds, use_tools=True,
                    on_turn=_on_turn, on_report=_on_report,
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
                # Surface terminal state on the shared advisory board so the
                # leader (and peers) learn of completion without polling.
                try:
                    self.advisories.post(
                        f"drive:{unit.id}",
                        f"drive unit {unit.id} finished — {unit.status} after "
                        f"{unit.rounds} rounds; {len(unit.outbox)} report(s) pushed. "
                        f"Collect with drive_close {{drive_id: \"{unit.id}\"}}.",
                    )
                except Exception:
                    log.debug("advisory post for drive %s failed", unit.id, exc_info=True)
                self._notify("drive", None)

        t = threading.Thread(target=_runner, name=f"ryu-drive-{drive_id}", daemon=True)
        with self._lock:
            self._drive_threads[drive_id] = t
        t.start()
        self._notify("drive", None)
        return (
            f"Started drive unit {drive_id} (background, up to {max_rounds} rounds).\n"
            f"Goal: {goal[:200]}\n"
            "It runs a Driver directing a Worker autonomously. Poll with "
            f"drive_status {{drive_id: \"{drive_id}\"}} to see progress and any "
            "pushed reports; drive_close to terminate and collect the summary."
        )

    def _t_drive_status(self, inp: dict) -> str:
        drive_id = (inp.get("drive_id") or "").strip()
        if not drive_id:
            # No id → summarize all units.
            with self._lock:
                units = list(self.drives.values())
            if not units:
                return "No drive units. Start one with drive_start {goal: \"…\"}."
            lines = ["ID    STATUS       ROUNDS  REPORTS  GOAL"]
            for u in units:
                lines.append(
                    f"{u.id:<5} {u.status:<12} {u.rounds:<7} {len(u.outbox):<8} {u.goal[:40]}"
                )
            return "\n".join(lines)

        with self._lock:
            unit = self.drives.get(drive_id)
        if unit is None:
            return f"Error: Unknown drive unit '{drive_id}'"

        # Optional bounded wait so the leader can block briefly for completion.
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
            lines.append(
                "(still running — call drive_status again, add wait:N to block, "
                "or drive_close to stop it)"
            )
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

        # Cooperative close: the loop runs in a daemon thread we cannot forcibly
        # kill, but marking it closed stops us reporting it as live and lets the
        # leader move on. Best-effort short join to collect a final state.
        if t is not None and t.is_alive():
            t.join(timeout=2.0)
        if unit.status == "running":
            # Thread still alive after the grace join: detach and mark closed.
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

    # ── subagent execution loop ───────────────────────────────────────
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
            self.file_claims.release(f"{sub.id}:{sub.name[:16]}")
            sub.updated_at = _now()
            self._persist(sub)
            self._notify("finish", sub)

    def _loop(self, sub: SubAgent) -> str:
        tools = self._tools_for(sub)
        system = self._system_for(sub)
        last_text = ""
        for _ in range(self.max_iterations):
            resp = self.agent.api.send_message(sub.messages, system=system, tools_override=tools)
            self._record_cost(resp)
            content = resp.get("content", [])
            sub.messages.append({"role": "assistant", "content": content})
            sub.iterations += 1
            sub.updated_at = _now()
            self._notify("turn", sub)

            texts = [b.get("text", "") for b in content if b.get("type") == "text"]
            tool_uses = [b for b in content if b.get("type") == "tool_use"]
            if texts:
                last_text = "\n".join(t for t in texts if t).strip() or last_text

            stop = resp.get("stop_reason")
            if not tool_uses or stop in ("end_turn", "stop_sequence"):
                if tool_uses:
                    # Model stopped mid-tool-call — strip orphans for validity.
                    sub.messages[-1] = {
                        "role": "assistant",
                        "content": [b for b in content if b.get("type") != "tool_use"]
                        or [{"type": "text", "text": last_text or ""}],
                    }
                return last_text or "(agent produced no final report)"

            tool_results = []
            for tu in tool_uses:
                name = tu.get("name", "")
                tinp = tu.get("input", {}) or {}
                if name in AGENT_TOOL_NAMES:
                    out = self.handle_tool(name, tinp, caller_id=sub.id)
                else:
                    # Claim write targets before executing so concurrent peers
                    # editing the same file get a loud, actionable warning
                    # instead of silent last-write-wins corruption.
                    write_paths = _write_paths_of(name, tinp)
                    conflicts = (
                        self.file_claims.claim(f"{sub.id}:{sub.name[:16]}", write_paths)
                        if write_paths else []
                    )
                    out = self.agent.tool_executor.exec_tool(tu)
                    if conflicts:
                        out = (
                            (out or "")
                            + "\n\n[WRITE-CONFLICT WARNING] Files also claimed by a "
                            "concurrently running agent: "
                            + "; ".join(conflicts)
                            + ". Verify your change was not overwritten (re-read the "
                            "file) and coordinate via advisory or your leader."
                        )
                # Control sentinels (__CLEAR_CONTEXT__ etc.) must never leak
                # into a subagent loop — the restricted toolset prevents this,
                # but guard defensively against composed tools.
                if isinstance(out, str) and out.startswith("__") and "__" in out[2:]:
                    out = "(control signal suppressed — not available to subagents)"
                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": tu.get("id"),
                    "content": out if out else f"{name} completed successfully.",
                })
            sub.messages.append({"role": "user", "content": tool_results})

        return (last_text + "\n[agent halted: iteration cap reached]").strip()

    # ── helpers ───────────────────────────────────────────────────────
    def _tools_for(self, sub: SubAgent) -> list[dict[str, Any]]:
        allowed = set(SUBAGENT_BASE_TOOLS)
        # Everyone can post advisories — it's the shared-awareness primitive.
        allowed.add("advisory")
        if sub.leader:
            # Leaders coordinate: planning/observability always; orchestration
            # (delegation + drives) only below the depth cap — leader tier is
            # a toolset grant, not an exemption from the recursion bound.
            allowed |= LEADER_EXTRA_TOOLS
            if sub.depth < self.max_depth:
                allowed |= AGENT_TOOL_NAMES
        elif sub.depth < self.max_depth:
            # Ordinary workers get peer messaging + recursive delegation, but
            # NOT the supervised drive-unit tools (a coordinator privilege).
            allowed |= AGENT_TOOL_NAMES - DRIVE_TOOL_NAMES
        return [t for t in self.agent.config.tools if t.get("name") in allowed]

    def _system_for(self, sub: SubAgent) -> str:
        can_recurse = sub.leader or sub.depth < self.max_depth
        recurse = (
            "You may delegate sub-work: agent_create defines a helper with its own "
            "system instructions (pass leader:true to make it a coordinator), "
            "agent_dispatch runs tasks on helpers (in parallel)."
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
            "You SHARE this source tree with other agents and the human. Before "
            "large/destructive actions (rebuilds, cache clears, mass edits) post an "
            "`advisory` so peers don't misread the churn; check incoming advisories "
            "below before assuming something is broken."
        )
        # Compact, token-bounded peer/user awareness digest (excludes self).
        digest = self.advisory_digest(exclude=sub.name[:24])
        digest_block = f"\n\n{digest}" if digest else ""
        return (
            f"{role} working under a leader in `{Path.cwd()}`.\n"
            "No human is available — never ask for user input; work autonomously.\n"
            "When your task is complete, reply with a final plain-text report and no "
            "tool calls; that text is returned verbatim to your leader.\n"
            f"{advisory}\n"
            f"{recurse}\n"
            "--- OPERATOR INSTRUCTIONS ---\n"
            f"{sub.system_prompt}"
            f"{digest_block}"
        )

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
            agents_dir = Path.cwd() / ".ryu" / "agents"
            agents_dir.mkdir(parents=True, exist_ok=True)
            (agents_dir / f"{sub.id}.yaml").write_text(yaml.dump({
                "id": sub.id,
                "name": sub.name,
                "parent_id": sub.parent_id,
                "depth": sub.depth,
                "leader": sub.leader,
                "status": sub.status.value,
                "iterations": sub.iterations,
                "system_prompt": sub.system_prompt,
                "result": sub.result[:2000],
                "error": sub.error,
                "created_at": sub.created_at,
                "updated_at": sub.updated_at,
            }, default_flow_style=False, sort_keys=False, allow_unicode=True))
        except Exception:
            log.debug("failed to persist agent %s", sub.id, exc_info=True)

    def _notify(self, event: str, sub: SubAgent | None) -> None:
        cb = self.on_event
        if cb is None:
            return
        try:
            cb({
                "event": event,
                "agent_id": sub.id if sub else None,
                "status": sub.status.value if sub else None,
            })
        except Exception:
            log.debug("agent event callback failed", exc_info=True)
