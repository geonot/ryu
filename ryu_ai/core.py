"""Ryu AI agent — slim orchestrator that delegates to extracted modules."""

from __future__ import annotations

import argparse
import contextvars
import json
import logging
import os
import shlex
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any

import httpx

from .agents import AgentOrchestrator
from .backends import create_backend
from .config import (
    BACKEND_NAMES,
    MODEL_ALIASES,
    PROJECT_TYPE_PRESETS,
    Config,
    Package,
)
from .context import ContextManager, ContextUsage
from .fleet_stats import FleetStats, phase_for_tool
from .ir import SystemPrompt
from .limits import ModelLimit, resolve_limit
from .limits import apply_limits as _apply_limits
from .limits import budget_report as _budget_report
from .memory import MemoryHub, MemoryStore
from .metadata import MetadataStore
from .sessions import SessionManager
from .tools import ToolExecutor, _run_group
from .trace import traced_send
from .workspace import ProjectContext, WorkspaceRegistry, global_root

log = logging.getLogger("ryu")
_SESSION_COST_LOCK = threading.Lock()


class ToolAction(Enum):
    NORMAL = "normal"
    CLEAR_CONTEXT = "clear"
    FOCUS_TASK = "focus"
    FINISH = "finish"
    TASK_DONE = "task_done"
    COMPACT = "compact"
    RELOAD = "reload"
    ROLLBACK = "rollback"


@dataclass
class ToolSignal:
    """Structured interpretation of a raw tool-result string."""

    action: ToolAction
    payload: str = ""
    raw: str = ""

    @property
    def is_normal(self) -> bool:
        return self.action is ToolAction.NORMAL


@dataclass
class ProjectWatch:
    """A project a `/start` put to work, which this terminal keeps tabs on.

    The check-in is deliberately a *transition* report, not a status line: a
    message every tick that repeats "still idle" is exactly the noise that
    makes people switch check-ins off. So the watch records the last seen
    message and task counts and only speaks when one of them moves, when the
    project goes quiet with work outstanding, or when the work is finished.
    """

    path: str
    name: str
    note: str = ""
    started: float = 0.0
    last_messages: int = 0
    last_tasks_done: int = 0
    quiet: int = 0
    reported_quiet: bool = False
    reported_done: bool = False


#: Poll interval for check-ins, in seconds. The TUI's timer uses this, and the
#: stall message derives its "no movement for ~Ns" from it — a second copy of
#: the number would drift the report away from the thing it describes.
WATCH_INTERVAL_S = 5.0

#: Consecutive quiet polls before a started project is reported as stalled.
#: At :data:`WATCH_INTERVAL_S` this is ~30s of no movement.
_WATCH_QUIET_TICKS = 6


class StopReason(str, Enum):
    """Why the agent's tool loop stopped. Maps 1:1 onto process exit codes.

    The distinction that matters for scripting is *finished vs. truncated*:
    ``END_TURN``/``FINISH`` mean the model decided it was done, whereas
    ``MAX_TURNS``/``MAX_TOOL_CALLS`` mean we cut it off with work possibly
    outstanding. A pipeline that cannot tell those apart will silently treat
    partial work as complete — see bench/README.md §4 for what that costs.

    ``MAX_TOKENS``/``CONTEXT_EXCEEDED`` are the same distinction one layer
    down: the *provider* cut the reply off. They used to decode as
    ``end_turn``, which is how a truncated answer reached a caller looking
    exactly like a complete one.
    """

    END_TURN = "end_turn"
    FINISH = "finish"
    CLEAR_CONTEXT = "clear_context"
    COMPACT = "compact"
    MAX_TURNS = "max_turns"
    MAX_TOOL_CALLS = "max_tool_calls"
    #: Output cap hit mid-reply. The provider said so explicitly
    #: (``stop_reason=max_tokens`` / ``finish_reason=length``); reporting this
    #: as ``end_turn`` made a cut-off answer indistinguishable from a complete
    #: one, and returning exit 0 told pipelines the work was finished.
    MAX_TOKENS = "max_tokens"
    #: The context window ran out before the model answered
    #: (Anthropic ``model_context_window_exceeded``). Truncation, not success.
    CONTEXT_EXCEEDED = "context_exceeded"
    #: The model declined the request (Anthropic ``refusal``). A finished turn
    #: that did not do the work, so it must not read as success.
    REFUSAL = "refusal"
    API_ERROR = "api_error"
    INTERRUPTED = "interrupted"
    #: Another turn already owns this conversation; the message was queued to
    #: its inbox instead of starting a second loop over the same history.
    BUSY = "busy"


EXIT_CODES: dict[StopReason, int] = {
    StopReason.END_TURN: 0,
    StopReason.FINISH: 0,
    StopReason.CLEAR_CONTEXT: 0,
    StopReason.COMPACT: 0,
    StopReason.MAX_TURNS: 3,
    StopReason.MAX_TOOL_CALLS: 3,
    StopReason.MAX_TOKENS: 3,
    StopReason.CONTEXT_EXCEEDED: 3,
    StopReason.REFUSAL: 4,
    StopReason.API_ERROR: 4,
    StopReason.INTERRUPTED: 130,
    StopReason.BUSY: 75,
}


#: How many times a ``pause_turn`` reply may be resumed before the turn is
#: reported as truncated. The API uses ``pause_turn`` for long-running work and
#: expects the caller to resend and continue; an unbounded resume loop would
#: hang the agent if a server paused every time.
_MAX_PAUSE_TURN_RESUMES = 8


@dataclass
class TurnResult:
    """Outcome of one :meth:`Ryu.send_user_message` call.

    Returned rather than printed so callers (``-x``, benchmarks, pipelines)
    can branch on the outcome. Interactive callers ignore it, which keeps
    this backward-compatible with the REPL and TUI.
    """

    stop_reason: StopReason = StopReason.END_TURN
    turns: int = 0
    tool_calls: int = 0
    tool_errors: int = 0
    text: str = ""
    error: str = ""
    cost_usd: float = 0.0
    duration_s: float = 0.0

    @property
    def ok(self) -> bool:
        return self.exit_code == 0

    @property
    def truncated(self) -> bool:
        """True when a cap stopped the loop, i.e. work may be unfinished.

        Covers both ryu's own caps and the provider's: a reply cut off by
        ``max_tokens`` or by the context window is exactly as incomplete as
        one stopped by ``--max-turns``.
        """
        return self.stop_reason in (
            StopReason.MAX_TURNS,
            StopReason.MAX_TOOL_CALLS,
            StopReason.MAX_TOKENS,
            StopReason.CONTEXT_EXCEEDED,
        )

    @property
    def exit_code(self) -> int:
        return EXIT_CODES.get(self.stop_reason, 1)

    def to_dict(self) -> dict[str, Any]:
        return {
            "stop_reason": self.stop_reason.value,
            "exit_code": self.exit_code,
            "ok": self.ok,
            "truncated": self.truncated,
            "turns": self.turns,
            "tool_calls": self.tool_calls,
            "tool_errors": self.tool_errors,
            "cost_usd": round(self.cost_usd, 6),
            "duration_s": round(self.duration_s, 2),
            "text": self.text,
            "error": self.error,
        }


_SIGNAL_PREFIXES: list[tuple[str, ToolAction]] = [
    ("__CLEAR_CONTEXT__", ToolAction.CLEAR_CONTEXT),
    ("__FOCUS_TASK__:", ToolAction.FOCUS_TASK),
    ("__FINISH__:", ToolAction.FINISH),
    ("__TASK_DONE__:", ToolAction.TASK_DONE),
    ("__COMPACT__:", ToolAction.COMPACT),
    ("__RELOAD__", ToolAction.RELOAD),
    ("__ROLLBACK__:", ToolAction.ROLLBACK),
]


class ControlResult(str):
    """A tool result that also carries a loop-control signal.

    Subclasses ``str`` so every existing consumer — the message builder, the
    audit log, subagents, ``sequence`` steps — keeps working unchanged and the
    model sees exactly the same text. The difference is that the *signal* now
    travels as a typed attribute set by the tool handler, instead of being
    re-derived by pattern-matching the text.

    WHY (verified, v297): sentinel prefixes were load-bearing control flow
    parsed out of arbitrary tool output. ``bash cat file`` on a file whose
    contents are ``__CLEAR_CONTEXT__`` made the agent wipe its own context —
    reproduced, not hypothetical. Any tool that echoes untrusted bytes (cat,
    grep, a test fixture, a downloaded file) could seize the loop.
    ``agents.py`` already carried a defensive hack against exactly this.

    Only ``ToolExecutor`` and ``Ryu`` construct these, so a signal cannot be
    forged by content. Plain ``str`` results are always ``NORMAL``.
    """

    __slots__ = ("action", "payload")
    action: ToolAction
    payload: str

    def __new__(cls, text: str, action: ToolAction, payload: str = "") -> ControlResult:
        obj = super().__new__(cls, text)
        obj.action = action
        obj.payload = payload
        return obj


def interpret_tool_result(result: str) -> ToolSignal:
    """Classify a tool result into a :class:`ToolSignal`.

    A :class:`ControlResult` carries its action directly — trusted, because
    only the executor can construct one. Everything else is ``NORMAL``.

    Legacy sentinel prefixes are still recognised, but ONLY on results that
    are not plain strings from a tool handler — see
    :func:`_legacy_signal_from_text`, which exists solely for third-party
    plugins written against the old contract.
    """
    if isinstance(result, ControlResult):
        return ToolSignal(result.action, payload=result.payload, raw=str(result))
    if not isinstance(result, str):
        return ToolSignal(ToolAction.NORMAL, raw=str(result))
    return ToolSignal(ToolAction.NORMAL, payload=result, raw=result)


_REPORT_CAP = 6000


def format_project_report(
    name: str, body: str, stop: str = "done", cost: float | None = None, next_step: str = ""
) -> str:
    """The ``[PROJECT REPORT]`` message a dispatcher receives when a peer's turn ends."""
    body = (body or "").strip() or "(no final report)"
    if len(body) > _REPORT_CAP:
        body = body[:_REPORT_CAP].rstrip() + "\n… [report truncated; projects(action='transcript') for the rest]"
    spend = f", ${cost:.4f}" if cost is not None else ""
    tail = f"\n\n{next_step}" if next_step else ""
    return f"[PROJECT REPORT] {name} — {stop}{spend}\n{body}{tail}"


def final_assistant_text(messages: list[dict[str, Any]]) -> str:
    """Text of the last assistant message, the turn's report."""
    for msg in reversed(messages or []):
        if msg.get("role") != "assistant":
            continue
        content = msg.get("content")
        if isinstance(content, str):
            return content.strip()
        parts = [b.get("text", "") for b in content or [] if isinstance(b, dict) and b.get("type") == "text"]
        text = "\n".join(p for p in parts if p).strip()
        if text:
            return text
    return ""


def _legacy_signal_from_text(result: str) -> ToolSignal | None:
    """Recognise a pre-v297 sentinel prefix, for plugin back-compat only.

    NOT used on the normal dispatch path: applying it to arbitrary tool output
    is the injection hole this release closed. ``ToolExecutor`` calls it only
    for results produced by *plugin* handlers, which may still be written
    against the old string-sentinel contract and cannot be updated here.
    """
    if not isinstance(result, str):
        return None
    for prefix, action in _SIGNAL_PREFIXES:
        if prefix.endswith(":"):
            if result.startswith(prefix):
                return ToolSignal(action, payload=result[len(prefix) :], raw=result)
        elif result == prefix:
            return ToolSignal(action, raw=result)
    return None


# --- /credits: live provider balance endpoints --------------------------------
#
# Both endpoints verified live 2026-10-09 with this machine's keys.
# Note on verification method: Venice's GET /api/v1/models is PUBLIC and
# 200s with a garbage key, so it proves nothing about auth; billing/balance
# 401s on a bogus key and returns the balance envelope on a real one — that
# asymmetry is what made the check a real auth check.
#   Venice      GET api.venice.ai/api/v1/billing/balance
#     -> {"canConsume": true, "consumptionCurrency": "BUNDLED_CREDITS",
#         "balances": {"usd": 5, "bundledCredits": 224.40755861, ...}}
#   OpenRouter  GET openrouter.ai/api/v1/credits
#     -> {"data": {"total_credits": 60.2, "total_usage": 54.911947849}}
# Keys are sent in the Authorization header only and never echoed into
# output, so results are safe to audit-log (the v324 leak class).


def _fmt_venice_credits(data: dict) -> str:
    """Format Venice's billing/balance envelope; omit null fields."""
    bal = data.get("balances") or {}
    lines = ["Venice AI"]
    if data.get("consumptionCurrency"):
        can = "yes" if data.get("canConsume") else "no"
        lines.append(f"  consumption      {data['consumptionCurrency']} (can consume: {can})")
    bc = bal.get("bundledCredits")
    if bc is not None:
        lines.append(f"  bundled credits  {float(bc):,.2f}")
    usd = bal.get("usd")
    if usd is not None:
        lines.append(f"  usd balance      ${float(usd):,.2f}")
    ec = bal.get("earnedCredits")
    if ec is not None:
        lines.append(f"  earned credits   {float(ec):,.2f}")
    return "\n".join(lines)


def _fmt_openrouter_credits(data: dict) -> str:
    """Format OpenRouter's /credits envelope as total/usage/remaining."""
    d = data.get("data") or {}
    total = float(d.get("total_credits") or 0.0)
    usage = float(d.get("total_usage") or 0.0)
    return "\n".join(
        [
            "OpenRouter",
            f"  total credits    ${total:,.2f}",
            f"  total usage      ${usage:,.2f}",
            f"  remaining        ${total - usage:,.2f}",
        ]
    )


_CREDIT_ENDPOINTS: dict[str, dict[str, Any]] = {
    "venice": {
        "url": "https://api.venice.ai/api/v1/billing/balance",
        "env": "VENICE_API_KEY",
        "label": "Venice AI",
        "fmt": _fmt_venice_credits,
    },
    "openrouter": {
        "url": "https://openrouter.ai/api/v1/credits",
        "env": "OPENROUTER_API_KEY",
        "label": "OpenRouter",
        "fmt": _fmt_openrouter_credits,
    },
}


class _TurnState:
    """Per-turn binding: which session and project one turn is working on.

    Deliberately *not* ``threading.local``. TUI turns are asyncio tasks, so two
    concurrent turns share one thread and a thread-local would hand both the
    same slot -- the exact collision this exists to prevent. ``contextvars`` is
    copied per task and, unlike a thread-local, also propagates into
    ``asyncio.to_thread``, so the offloaded tool execution still sees the
    turn's own project.

    ``owner`` is the ``Ryu`` instance the binding belongs to. One process can
    hold several (tests, fleet work), and a binding made for one must never be
    read by another.
    """

    __slots__ = ("owner", "session", "context", "ir_cache", "pause_resumes")

    def __init__(self, owner: Any) -> None:
        self.owner = owner
        self.session: Any | None = None
        self.context: Any | None = None
        self.ir_cache: Any | None = None
        self.pause_resumes: int = 0


_TURN_STATE: contextvars.ContextVar[_TurnState | None] = contextvars.ContextVar(
    "ryu_turn_state", default=None
)


class Ryu:
    def __init__(
        self,
        config_path: Path | None = None,
        allow_user_input: bool = True,
        config_mutator: Callable[[Config], None] | None = None,
        project_root: str | Path | None = None,
    ):
        self.allow_user_input = allow_user_input
        #: Suppresses project-config writes until construction finishes — see
        #: ``_persist_settings``. Cleared at the end of __init__.
        self._initializing = True
        #: One :class:`ProjectContext` per project root, built on demand.  A
        #: project is a *set of objects* (its own config, backend, .ryu, memory,
        #: conversations, trace) rather than just a directory, so switching to it
        #: means swapping those objects, not repointing one.
        self._workspaces = WorkspaceRegistry(
            mutator=config_mutator, allow_user_input=allow_user_input
        )
        self._boot_root = str(Path(project_root).expanduser().resolve()) if project_root else str(Path.cwd())
        #: Per-turn binding. ``.session`` is the session a turn works on and
        #: ``.context`` the project bundle it works in. Held in a ContextVar
        #: (see ``_TurnState``) rather than on the instance: two turns on
        #: different projects used to collide on one shared slot, which is why
        #: only one turn could ever run and everything else had to queue.
        self._global_memory: MemoryStore | None = None
        self._context = self._workspaces.open(self._boot_root, config_path=config_path)
        self._activate_context(self._context)
        self.sessions = SessionManager(
            ContextManager(self._context.config, self._context.api), project_root=self._boot_root
        )
        self._active_conversation_id: str | None = None
        #: Projects a `/start` (or a create) is keeping tabs on, keyed by root.
        #: Polled by the TUI on a timer — see :meth:`poll_watch`.
        self._watches: dict[str, ProjectWatch] = {}
        # Cumulative spend for this instance, incremented on every API call and
        # read by the status bar. Process-level, not per project: the operator
        # wants one running total for the session they are in.
        self.session_cost: float = 0.0
        #: Live per-session cost/cache/latency rows for the TUI fleet pane.
        self.fleet_stats = FleetStats()
        self.tool_executor = ToolExecutor(self)
        if allow_user_input:
            self.tool_executor.permissions.approver = self._terminal_approver
        self.orchestrator = AgentOrchestrator(self)
        self.tool_executor.validate_tool_registry()
        self.config.ensure_dirs()
        self.tracer.emit(
            "session_start",
            backend=self.api.backend_name,
            model=self.config.model,
            max_context=self.config.max_context_token_count,
        )
        self._system_prompt_cache: str | None = None
        self._system_prompt_mtime: float = 0.0
        # Every active-session change goes through SessionManager, so hooking it
        # there is the only way to guarantee the project bundle is swapped — a
        # wrapper in Ryu would be missable, and ``close()`` falling back is the
        # case it would forget.
        self.sessions.on_switch = self._on_session_switched
        self._build_system_prompt()

        self.active_package: str | None = None
        #: The operator's configured budget, before any per-model clamp. The
        #: effective budget is min(this, the model's ceiling) and is re-derived
        #: on every backend/model switch -- so moving from a 128k model to a 1M
        #: one gives the headroom back instead of keeping the smaller clamp.
        self._base_budget: dict[str, int] | None = None

        # ``default_package`` is a convenience default, not an override, and it
        # is resolved by ``Config.apply_default_package`` when the project
        # bundle is built — before any front-end mutator runs, so a user's
        # model pick is applied last and wins. Re-applying here would undo it.
        self.active_package = self.config.default_package_applied or None
        self._apply_model_limits()
        self._initializing = False

    # -- per-project objects ----------------------------------------------

    def _activate_context(self, ctx: ProjectContext) -> None:
        """Bind this instance's *default* project to *ctx*.

        This used to copy config/api/memory/conversations/tracer/metadata onto
        the instance. That is what made concurrent turns impossible: one shared
        slot meant a second turn's project silently became the first turn's
        project, mid-flight. Those six are now properties that resolve through
        the thread's bound turn (falling back to the project recorded here), so
        activating a context is just recording which project is the default —
        nothing is copied and two threads cannot see each other's choice.
        """
        self._context = ctx

    def _turn(self) -> _TurnState | None:
        """This task's turn binding, when it belongs to this instance.

        ``owner`` is checked because one process can hold several ``Ryu``
        objects (tests, fleet workers) and a binding made for one must never be
        read by another.
        """
        state = _TURN_STATE.get()
        return state if state is not None and state.owner is self else None

    def bind_turn(self, session: Any) -> None:
        """Scope the current task to *session* and its project.

        Called at the start of a turn, cleared in ``finally``. Everything
        project-scoped resolves through this binding, so a turn on project A
        keeps reading A's config/backend while a concurrent turn works on B.
        """
        state = _TurnState(self)
        state.session = session
        state.context = self._context_for_session(session) if session is not None else None
        _TURN_STATE.set(state)

    def unbind_turn(self) -> None:
        """Release the current task's turn binding."""
        _TURN_STATE.set(None)

    # Per-turn ephemerals. These were instance attributes, which is fine while
    # only one turn can run but is a data race the moment two do: each turn
    # built its own system prompt and resent it after every tool call, so a
    # concurrent turn would hand one project's prompt to the other's request.

    @property
    def _ir_cache(self) -> Any:
        state = self._turn()
        return state.ir_cache if state is not None else self.__dict__.get("_ir_cache_fallback")

    @_ir_cache.setter
    def _ir_cache(self, value: Any) -> None:
        state = self._turn()
        if state is not None:
            state.ir_cache = value
        else:
            self.__dict__["_ir_cache_fallback"] = value

    @property
    def _pause_turn_resumes(self) -> int:
        state = self._turn()
        return state.pause_resumes if state is not None else 0

    @_pause_turn_resumes.setter
    def _pause_turn_resumes(self, value: int) -> None:
        state = self._turn()
        if state is not None:
            state.pause_resumes = value

    def _persist_settings(self, **changes: Any) -> str:
        """Write changed settings into this project's ``.ryu/config.yml``.

        Those settings are per project now, so a ``/model`` that only mutated
        the in-memory Config would quietly revert on the next launch — the user
        would believe they had set a project's model and find it back on the
        global default. Returns a short suffix for the command's reply, and is
        silent on success: the command already said what changed.

        Disabled during ``__init__``. Construction calls ``_apply_package``,
        which routes through ``_cmd_backend``; persisting there meant that
        merely *starting ryu* in a directory rewrote that project's
        ``.ryu/config.yml`` with the resolved backend and model. Caught by a
        tracked config file being modified by a test run — startup must not
        write settings the user never chose.
        """
        if getattr(self, "_initializing", False):
            return ""
        from .workspace import persist_project_settings

        ok, detail = persist_project_settings(self.project_root, changes)
        if ok:
            return ""
        log.debug("could not persist project settings: %s", detail)
        return f"\n  (not saved to the project config: {detail})"

    def _on_session_switched(self, session: Any = None) -> None:
        """Swap the whole project bundle for the newly active session's project.

        This is no longer a cache reset — config, backend and ``.ryu`` are all
        per project now, so switching must rebind them.  What still needs
        explicit clearing is state derived from the *old* config: the built
        system prompt embeds ``{{ cwd }}`` and project identity, and the token
        budget is re-derived from the new config's limits.
        """
        self._system_prompt_cache = None
        self._system_prompt_mtime = 0.0
        self._ir_cache = None
        try:
            ctx = self._workspaces.open(self.project_root)
        except Exception:
            log.debug("could not open the session's project", exc_info=True)
            return
        if ctx is not self._context:
            self._activate_context(ctx)
        # The session's own context manager was built against the previous
        # project's config/backend; point it at this one so token counting and
        # budget logic agree with the model actually being called.
        try:
            cm = getattr(self.sessions.active, "context_mgr", None)
            if cm is not None:
                cm.config = ctx.config
                cm.backend = ctx.api
        except Exception:
            pass
        executor = getattr(self, "tool_executor", None)
        if executor is not None:
            # Task store, permission mode and the tool index are all captured
            # from config at construction and are all per project, so they
            # have to be re-derived here -- see ToolExecutor.bind_to_project.
            executor.bind_to_project()
        self._base_budget = None
        self._apply_model_limits()

    # -- per-model budget -------------------------------------------------

    def _model_limit(self) -> ModelLimit | None:
        """The active model's advertised ceiling, or ``None`` when unknown.

        Resolves through ``build_model_id()`` first: an alias-based backend
        (Anthropic) keeps ``config.model == "sonnet"`` and only maps it at send
        time, so looking up the raw config value would find nothing.
        """
        try:
            build = getattr(self.api, "build_model_id", None)
            model = build() if callable(build) else self.config.model
            return resolve_limit(
                self.api.backend_name,
                model or self.config.model,
                getattr(self.api, "registry", None),
            )
        except Exception:
            log.debug("could not resolve model limits", exc_info=True)
            return None

    def _apply_model_limits(self) -> list[str]:
        """Re-derive the token budget from the configured one and the model's
        ceiling. Returns the change notes (empty when nothing was clamped).

        Always restarts from ``_base_budget``, never from the previous clamp:
        switching 128k -> 1M must restore the headroom, and re-clamping an
        already-clamped value would ratchet the budget down forever.

        The context budget is set from the model's window (raised or lowered)
        unless an explicit, smaller operator value pins it; output is only
        ever lowered -- see :func:`ryu_ai.limits.apply_limits`.
        """
        cfg = self.config
        names = ("max_context_token_count", "max_response_token_count", "max_tokens")
        base = getattr(self, "_base_budget", None)
        if base is None:
            self._base_budget = {n: int(getattr(cfg, n, 0) or 0) for n in names}
        else:
            for n in names:
                setattr(cfg, n, base[n])

        limit = self._model_limit()
        self._limit = limit
        notes = _apply_limits(cfg, limit)
        for note in notes:
            log.info("token budget clamped: %s", note)
        return notes

    def _limit_notes(self) -> str:
        """Clamp notes as a trailing block for a `/model`-style reply."""
        notes = self._apply_model_limits()
        if not notes:
            return ""
        return "\n" + "\n".join(f"  budget: {n}" for n in notes)

    #: When a turn is in flight its session is pinned here, so navigating to
    #: another project mid-turn cannot misroute the reply, the tool calls or
    #: the context eviction into a different conversation. ``None`` outside a
    #: turn, where every accessor follows the live active session as before.
    #:
    #: THREAD-LOCAL, not an instance attribute. Two turns on different projects
    #: run concurrently (each on its own worker thread), and a single shared
    #: slot meant the second turn's pin silently re-pointed the first turn's
    #: state — the reason concurrent turns were impossible and everything had
    #: to be queued behind one exclusive worker.
    @property
    def _pinned_session(self) -> Any | None:
        state = self._turn()
        return state.session if state is not None else None

    @_pinned_session.setter
    def _pinned_session(self, value: Any) -> None:
        state = self._turn()
        if state is None:
            state = _TurnState(self)
            _TURN_STATE.set(state)
        state.session = value
        # Binding a session also scopes the *project* for this turn, so
        # ``config``/``api``/``memory`` resolve to that project's bundle for the
        # whole turn without the instance-wide rebinding that made concurrency
        # unsafe.
        state.context = self._context_for_session(value) if value is not None else None

    def _scoped_context(self) -> ProjectContext | None:
        """The project bundle this thread's work belongs to, if any.

        Resolution order: the turn bound to this thread, then the instance's
        active project. ``None`` only on partially constructed doubles (tests
        built with ``object.__new__``), which then use their directly-assigned
        attributes.
        """
        local = self._turn()
        if local is not None:
            ctx = local.context
            if ctx is not None:
                return ctx
        return getattr(self, "_context", None)

    def _context_for_session(self, sess: Any) -> ProjectContext | None:
        """The project bundle for *sess*, or ``None`` to inherit the active one.

        ``WorkspaceRegistry`` caches by root, so this is a dict hit for any
        project already open — it never rebuilds a backend mid-turn.
        """
        root = getattr(sess, "project_root", None)
        if not root:
            return None
        try:
            return self._workspaces.open(root)
        except Exception:
            log.debug("could not resolve project bundle for %s", root, exc_info=True)
            return None

    # -- project-scoped attributes ----------------------------------------
    #
    # These read the *turn's* project when one is bound to this thread, and the
    # instance's active project otherwise. Making them properties is what makes
    # concurrent turns safe: two threads serving two projects never read or
    # write the same config/backend/stores, so neither can re-point the other
    # mid-flight. Before this, ``_activate_context`` rebound them instance-wide
    # and a second turn silently corrupted the first -- which is why concurrent
    # turns were impossible and work had to be queued behind one worker.

    def _project_attr(self, name: str) -> Any:
        ctx = self._scoped_context()
        if ctx is not None:
            return getattr(ctx, name, None)
        return self.__dict__.get(f"_fallback_{name}")

    def _set_project_attr(self, name: str, value: Any) -> None:
        local = self._turn()
        ctx = local.context if local is not None else None
        if ctx is not None:
            setattr(ctx, name, value)
            return
        active = getattr(self, "_context", None)
        if active is not None:
            setattr(active, name, value)
            return
        # Partially constructed double (tests build these with object.__new__):
        # keep the value exactly where a plain attribute would have put it.
        self.__dict__[f"_fallback_{name}"] = value

    @property
    def config(self) -> Any:
        return self._project_attr("config")

    @config.setter
    def config(self, value: Any) -> None:
        self._set_project_attr("config", value)

    @property
    def api(self) -> Any:
        return self._project_attr("api")

    @api.setter
    def api(self, value: Any) -> None:
        self._set_project_attr("api", value)

    @property
    def conversations(self) -> Any:
        return self._project_attr("conversations")

    @conversations.setter
    def conversations(self, value: Any) -> None:
        self._set_project_attr("conversations", value)

    @property
    def tracer(self) -> Any:
        return self._project_attr("tracer")

    @tracer.setter
    def tracer(self, value: Any) -> None:
        self._set_project_attr("tracer", value)

    @property
    def metadata(self) -> Any:
        return self._project_attr("metadata")

    @metadata.setter
    def metadata(self, value: Any) -> None:
        self._set_project_attr("metadata", value)

    @property
    def memory(self) -> Any:
        """Two-tier memory for the scoped project (project tier over global).

        Built on demand and cached on the project bundle, so a thread serving
        one project never reads another's store -- and the global tier stays a
        single shared instance, which is the whole point of it.
        """
        ctx = self._scoped_context()
        if ctx is None:
            return self.__dict__.get("_fallback_memory")
        hub = getattr(ctx, "memory_hub", None)
        if hub is not None:
            return hub
        shares_global = Path(ctx.data_root).resolve() == global_root().resolve()
        if not shares_global and self._global_memory is None:
            self._global_memory = MemoryStore(global_root())
        hub = MemoryHub(ctx.memory, None if shares_global else self._global_memory)
        try:
            ctx.memory_hub = hub
        except Exception:
            log.debug("could not cache memory hub", exc_info=True)
        return hub

    @memory.setter
    def memory(self, value: Any) -> None:
        ctx = self._scoped_context()
        if ctx is not None:
            try:
                ctx.memory_hub = value
                return
            except Exception:
                pass
        self.__dict__["_fallback_memory"] = value

    @property
    def _state_session(self) -> Any:
        """The session this process's *state* belongs to right now.

        Normally the active session. During a turn it is the pinned one: the
        turn started on that conversation, so its messages, context manager,
        project root and undo history must keep pointing there even if the
        user has since switched to another project.
        """
        pinned = getattr(self, "_pinned_session", None)
        if pinned is not None:
            return pinned
        return self.sessions.active

    @property
    def messages(self) -> list[dict[str, Any]]:
        return self._state_session.messages

    @messages.setter
    def messages(self, value: list[dict[str, Any]]) -> None:
        self._state_session.messages = value

    @property
    def context_mgr(self) -> ContextManager:
        return self._state_session.context_mgr

    @context_mgr.setter
    def context_mgr(self, value: ContextManager) -> None:
        self._state_session.context_mgr = value

    @property
    def system_mode(self) -> str:
        return self._state_session.system_mode

    @system_mode.setter
    def system_mode(self, value: str) -> None:
        self._state_session.system_mode = value

    @property
    def _undo_history(self) -> dict[str, list[str]]:
        return self._state_session.undo_history

    @_undo_history.setter
    def _undo_history(self, value: dict[str, list[str]]) -> None:
        self._state_session.undo_history = value

    @property
    def project_root(self) -> Path:
        """Directory the *active session* works in.

        This is the one root that varies per session: tool execution, the
        sandbox write roots, project metadata and the ``{{ cwd }}`` prompt
        substitution all resolve against it.  ``data_root`` deliberately does
        not: memory, conversations, trace and audit stay process-global, so
        knowledge is shared across projects.

        A session with no explicit root inherits the manager's default, which
        is the cwd recorded at construction — recorded rather than read
        live, so an ambient ``chdir`` cannot silently move every session.

        Tolerates a partially constructed instance: tests (and any future
        deferred-init path) build a ``Ryu`` with ``object.__new__`` and call
        prompt-building helpers directly, and a property that raised there
        would make those doubles unusable for the one thing they test.
        """
        sessions = getattr(self, "sessions", None)
        root = None
        if sessions is not None:
            # The pinned session during a turn: an in-flight turn's tool calls
            # must act in the project that turn started in, not whichever
            # project the user has since navigated to.
            sess = self._state_session
            root = sess.project_root or sessions.default_root
        return Path(root) if root else Path.cwd()

    def new_session(self, name: str | None = None, project_root: str | None = None):
        """Spawn a new interactive top-level session with its own context.

        Does NOT switch to it — the caller (TUI) decides when to switch so it
        can snapshot the current scrollback first.
        """
        return self.sessions.create(
            ContextManager(self.config, self.api), name=name, project_root=project_root
        )

    # -- many projects, one process ---------------------------------------

    def _session_root(self, sess: Any) -> Path:
        """The directory *sess* works in, with ``None`` resolved to the boot root."""
        root = getattr(sess, "project_root", None) or self.sessions.default_root
        return Path(root).expanduser().resolve() if root else Path.cwd().resolve()

    def local_projects(self) -> list[dict[str, Any]]:
        """Every project open in *this* process, one entry per distinct root.

        The in-process half of the fleet. Per-session project roots (v411) let
        one ryu hold several projects at once, but nothing surfaced them: the
        projects pane listed sibling *terminals*, so a second project open here
        was invisible and the user kept spawning whole processes per folder.

        Sessions sharing a root collapse into one row — switching is a project
        act, not a session act; the active session's id is the one reported.
        """
        by_root: dict[str, dict[str, Any]] = {}
        for sess in self.sessions.ordered():
            root = str(self._session_root(sess))
            entry = by_root.get(root)
            if entry is None:
                by_root[root] = {
                    "path": root,
                    "name": Path(root).name or root,
                    "session": sess.id,
                    "active": sess.id == self.sessions.active_id,
                    "sessions": 1,
                    "messages": len(sess.messages),
                }
                continue
            entry["sessions"] += 1
            # The active session owns the row's identity: switching to an
            # already-active project must be a no-op, not a second session.
            if sess.id == self.sessions.active_id:
                entry["active"] = True
                entry["session"] = sess.id
                entry["messages"] = len(sess.messages)
        return list(by_root.values())

    def open_project(self, target: str) -> tuple[bool, str]:
        """Open *target* here, reusing a session already rooted at it.

        Opening is not switching: a session created but not switched stays
        reachable through ``/session`` and its conversation keeps its own
        scrollback. Callers that want the terminal to *be* that project use
        :meth:`switch_project`.
        """
        ok, value = self._validate_project_root(target)
        if not ok:
            return False, value
        root = Path(value)
        for sess in self.sessions.ordered():
            if self._session_root(sess) == root:
                return True, f"{root.name or root} is already open (session {sess.id})."
        # Build the session's context manager against the *target's* bundle, not
        # the active one: an unswitched session is never run through
        # _on_session_switched, so it would otherwise keep the wrong config and
        # backend for as long as it stayed in the background.
        try:
            ctx = self._workspaces.open(root)
        except Exception as exc:  # noqa: BLE001 - a bad project must not kill the process
            return False, f"Could not open {root}: {exc}"
        sess = self.sessions.create(
            ContextManager(ctx.config, ctx.api),
            name=root.name or str(root),
            project_root=str(root),
        )
        return True, f"Opened {root.name or root} as session {sess.id}."

    def resolve_project_path(self, target: str) -> str | None:
        """Turn a project name, path or unique prefix into an absolute path.

        Searches what is open here first, then ryu's known-projects index, so
        switching works for a folder you have used before without re-typing its
        path. A name matching two checkouts resolves to nothing rather than
        guessing — the same rule ``/projects dispatch`` uses.
        """
        raw = (target or "").strip()
        if not raw:
            return None
        try:
            candidate = Path(raw).expanduser()
            if candidate.is_dir():
                return str(candidate.resolve())
        except OSError:
            pass
        loose, ambiguous = self._name_candidates(raw)
        return None if ambiguous else loose

    def _name_candidates(self, raw: str) -> tuple[str | None, bool]:
        """Resolve *raw* as a name: ``(path, ambiguous)``.

        Ambiguity has to be reported separately from absence, because the two
        deserve different answers. ``resolve_project_path`` refuses both, but
        creation must only fill in a genuinely unknown name — treating "matches
        two checkouts" as "does not exist" would silently build a third folder
        called ``web`` beside the two the user meant.

        Each tier is matched *collectively*: an exact name shared by two open
        projects is ambiguous, not "the first one wins". Exact beats prefix
        across the whole tier for the same reason.
        """
        wanted = raw.lower()

        def _collect(entries: list[tuple[str, str]]) -> tuple[str | None, bool]:
            exact = [path for path, name in entries if path == raw or name.lower() == wanted]
            if len(exact) == 1:
                return exact[0], False
            if len(exact) > 1:
                return None, True
            prefixed = [path for path, name in entries if name.lower().startswith(wanted)]
            if len(prefixed) == 1:
                return prefixed[0], False
            return None, len(prefixed) > 1

        local = [(str(e["path"]), e["name"]) for e in self.local_projects()]
        path, ambiguous = _collect(local)
        if path is not None or ambiguous:
            return path, ambiguous

        from . import projects as proj

        try:
            known = proj.known_projects()
        except Exception:
            known = []
        entries = [
            (str(e.get("path") or ""), str(e.get("name") or Path(str(e.get("path") or "")).name))
            for e in known
        ]
        return _collect([(p, n) for p, n in entries if p])

    def switch_project(self, target: str) -> tuple[bool, str]:
        """Make *target* the project this terminal is on, opening it if needed.

        One verb for "go to this project": the alternative — open, then find
        the session id, then switch — is three steps for the thing users do
        most. The active session's bundle, task store and tool roots all move
        with the switch (see :meth:`_on_session_switched`).
        """
        path = self.resolve_project_path(target)
        if path is None:
            return False, f"No project matching {target!r}. `/projects local` lists what is open."
        current = self._session_root(self.sessions.active)
        if str(current) == str(Path(path)):
            return True, f"Already on {Path(path).name or path}."
        opened, detail = self.open_project(path)
        if not opened:
            return False, detail
        for sess in self.sessions.ordered():
            if self._session_root(sess) == Path(path):
                if not self.sessions.switch(sess.id):
                    return False, f"Could not switch to session {sess.id}."
                return True, f"Switched to {Path(path).name or path} (session {sess.id})."
        return False, f"Opened {path} but could not find its session."

    # -- open / goto / start ----------------------------------------------

    def workspace_root(self) -> Path:
        """The directory a new project is created in.

        Resolution order is deliberate: the project's own ``workspace_dir``,
        then ``$RYU_WORKSPACE`` (so a shell or a test can steer it), then
        ``~/projects``. One root for every creation path means ``/goto typo``
        and ``/start newthing`` cannot scatter folders in two places.
        """
        raw = (getattr(self.config, "workspace_dir", "") or "").strip()
        if not raw:
            raw = os.environ.get("RYU_WORKSPACE", "").strip()
        if not raw:
            raw = str(Path.home() / "projects")
        return Path(raw).expanduser().resolve()

    def ensure_project(self, target: str) -> tuple[str | None, str, bool]:
        """Resolve *target* to a project directory, creating it if unknown.

        Returns ``(path, message, created)``; ``path`` is ``None`` on failure
        and *message* is then the reason.  A bare name gets a home under
        :meth:`workspace_root`; an explicit path is created only where its
        parent already exists, because ``/goto ~/nowhere`` is a typo in a path
        the user believes is real — silently building ``nowhere`` there would
        hide the mistake rather than fix it.
        """
        raw = (target or "").strip()
        if not raw:
            return None, "A project needs a name.", False

        resolved = self.resolve_project_path(raw)
        if resolved is not None:
            return resolved, "", False

        # An ambiguous name is refused, never created: "matches two checkouts"
        # must not read as "does not exist" and build a third folder beside the
        # two the user was actually choosing between.
        if not (Path(raw).expanduser().is_absolute() or raw.startswith(".") or os.sep in raw):
            _loose, ambiguous = self._name_candidates(raw)
            if ambiguous:
                return (
                    None,
                    f"{raw!r} matches more than one project — name the full path, "
                    "or type more of the name.",
                    False,
                )

        candidate = Path(raw).expanduser()
        path_like = candidate.is_absolute() or raw.startswith(".") or os.sep in raw
        if path_like:
            path = candidate.resolve()
            if not path.parent.is_dir():
                return (
                    None,
                    f"No project matching {raw!r}, and {path.parent} does not exist to create it in.",
                    False,
                )
        else:
            path = (self.workspace_root() / raw).resolve()

        if path.exists() and not path.is_dir():
            return None, f"{path} exists and is not a directory.", False
        existed = path.exists()
        try:
            path.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            return None, f"Could not create {path}: {exc}", False
        self._scaffold_project(path)
        if existed:
            return str(path), f"Adopted existing folder {path} as a project.", True
        return str(path), f"Created new project at {path}.", True

    @staticmethod
    def _scaffold_project(path: Path) -> None:
        """Give a brand-new project directory the minimum ryu understands.

        Only a name: project *type* is a guess, and a wrong guess writes a
        ``python`` preset's test command into a rust repo.  ``/init`` fills the
        rest in from what is actually on disk.
        """
        from . import projects as proj

        cfg = path / ".ryu" / "config.yml"
        if not cfg.exists():
            try:
                cfg.parent.mkdir(parents=True, exist_ok=True)
                cfg.write_text(f"# Project-level config for {path.name}.\nproject_name: {path.name}\n")
            except OSError:
                pass
        try:
            proj.record_project(path, path.name)
        except Exception:  # noqa: BLE001 - the index is a convenience, not state
            pass

    def open_project_any(self, target: str) -> tuple[bool, str]:
        """Open *target* here without switching, creating it if unknown."""
        path, message, created = self.ensure_project(target)
        if path is None:
            return False, message
        ok, detail = self.open_project(path)
        if not ok:
            return False, detail
        return True, f"{message}\n{detail}" if created else detail

    def goto_project(self, target: str) -> tuple[bool, str]:
        """Switch this terminal to *target*, creating and opening as needed.

        The promise is single-step: whatever was typed — a known name, an
        unregistered sibling folder, a name that does not exist yet — this ends
        with the terminal *on* that project, or an explanation of why not.
        """
        path, message, created = self.ensure_project(target)
        if path is None:
            return False, message
        ok, detail = self.switch_project(path)
        if not ok:
            return False, detail
        return True, f"{message}\n{detail}" if created else detail

    def orchestration_space_root(self) -> Path:
        """The virtual project the orchestrator lives in.

        Deliberately *outside* every real checkout: coordinating projects is
        not work on one of them, and parking the orchestrator in whatever
        folder ryu was launched from meant its tasks, agents and ``.ryu`` were
        mixed into that project's.
        """
        from .fleet import orchestration_root

        return orchestration_root()

    def enter_orchestration_space(self) -> tuple[bool, str, Any | None]:
        """Create-if-needed and switch to the orchestration space.

        Returns ``(ok, message, session)``. Scaffolding happens once: a meta
        project carries its own persona prompt and marker, so later entries are
        a plain project switch. A space that already has a human-written
        ``system_prompt.txt`` is refused by ``scaffold`` rather than overwritten
        — losing a prompt somebody edited is not something a navigation verb
        may do.
        """
        from .fleet import ensure_orchestration_space

        ok, value, created = ensure_orchestration_space()
        if not ok:
            return False, value, None
        root = Path(value)
        ok, detail = self.switch_project(str(root))
        if not ok:
            return False, detail, None
        sess = self._session_for_root(root)
        head = (
            f"Orchestration space ready at {root} — a virtual project, separate from "
            "any checkout. Tasks, agents and memory here belong to the orchestrator.\n"
            f"{detail}"
            if created
            else detail
        )
        return True, head, sess

    def _session_for_root(self, root: str | Path) -> Any | None:
        """The session working in *root*, if one is open here."""
        want = Path(root)
        for sess in self.sessions.ordered():
            if self._session_root(sess) == want:
                return sess
        return None

    def orchestrator_session(self) -> Any | None:
        """The session rooted at a meta (orchestrator) project, if one is open.

        Check-ins about a project's progress are addressed to the orchestrator:
        it is the party responsible for deciding what happens next, and the
        project's own transcript is the wrong audience for "your work has
        stalled" — the peer cannot act on a note about itself.
        """
        from .fleet import is_meta_project

        for sess in self.sessions.ordered():
            try:
                if is_meta_project(self._session_root(sess)):
                    return sess
            except Exception:
                continue
        return None

    def close_project(self, target: str = "") -> tuple[bool, str]:
        """Close *target* (default: the project on screen) and return to the orchestrator.

        Every session rooted there is archived to the project's own
        conversation store, then dropped along with its watch and cached
        bundle. The orchestration space itself and a project mid-turn are
        refused: closing either would silently lose live work.
        """
        raw = (target or "").strip()
        if raw:
            path = self.resolve_project_path(raw)
            if path is None:
                return False, f"No open project matching {raw!r}. `/projects local` lists what is open."
            root = Path(path).resolve()
        else:
            root = self._session_root(self.sessions.active)
        name = root.name or str(root)
        if root == self.orchestration_space_root():
            return False, "The orchestrator cannot be closed; quit ryu instead."
        doomed = [s for s in self.sessions.ordered() if self._session_root(s) == root]
        if not doomed:
            return False, f"{name} is not open."
        busy = self.__dict__.setdefault("_busy_sessions", set())
        if any(str(s.id) in busy for s in doomed):
            return False, f"{name} is mid-turn; wait for its report, then close it."
        if any(s.id == self.sessions.MAIN_ID for s in doomed):
            return False, f"{name} is the project ryu booted in and cannot be closed."
        was_active = any(s.id == self.sessions.active_id for s in doomed)
        ctx = self._workspaces.get(root)
        for sess in doomed:
            if ctx is not None and sess.messages:
                try:
                    ctx.conversations.save(
                        messages=sess.messages,
                        scrollback=sess.scrollback if isinstance(sess.scrollback, list) else [],
                        conv_id=self._active_conversation_id if sess.id == self.sessions.active_id else None,
                        session_name=sess.name,
                    )
                except Exception:  # noqa: BLE001 - archiving is best-effort, closing is not
                    log.debug("could not archive %s before close", sess.id, exc_info=True)
        if was_active:
            self._active_conversation_id = None
            orch = self.orchestrator_session()
            if orch is None or orch in doomed:
                self.enter_orchestration_space()
            else:
                self.sessions.switch(orch.id)
        for sess in doomed:
            self.sessions.close(sess.id)
        self.__dict__.get("_watches", {}).pop(str(root), None)
        if ctx is not None and ctx is not self._context:
            self._workspaces.close(root)
        return True, f"Closed {name}."

    @staticmethod
    def _task_progress(root: str | Path) -> tuple[int, int]:
        """``(complete, total)`` task counts for a project, read from its store."""
        from .tasks import TaskManager

        try:
            tasks = TaskManager(Path(root)).get_all_tasks()
        except Exception:  # noqa: BLE001 - a broken task file must not stop a check-in
            return 0, 0
        return sum(1 for t in tasks if t.get("status") == "complete"), len(tasks)

    def _seed_watch_baseline(self, watch: ProjectWatch) -> None:
        """Record current counts so the first poll reports movement, not state."""
        sess = self._session_for_root(watch.path)
        watch.last_messages = len(sess.messages) if sess is not None else 0
        watch.last_tasks_done = self._task_progress(watch.path)[0]

    def start_project(self, target: str, goal: str = "") -> tuple[bool, str]:
        """Put *target* to work and keep tabs on it.

        This is ``/goto`` plus a job: switch there, write the goal down as a
        task (so progress is countable and survives a restart), and register a
        watch that reports movement, stalls and completion via
        :meth:`poll_watch`.  The caller runs the actual turn — the TUI owns the
        in-flight-turn machinery and core has no business driving it.
        """
        path, message, created = self.ensure_project(target)
        if path is None:
            return False, message
        ok, detail = self.switch_project(path)
        if not ok:
            return False, detail

        head = (goal or "").strip()
        task_note = ""
        if head:
            title = head if len(head) <= 80 else head[:77].rstrip() + "…"
            written, task_detail = self.give_task(path, title, head)
            task_note = f"\n{task_detail}" if written else f"\n(could not write a task: {task_detail})"

        lead = f"{message}\n" if created else ""
        # Arm a watch only when there is something to track. A fresh project with
        # no goal and no tasks has not been *started*, and a stall notice 30s
        # later would report that nothing happened — which is true, unhelpful,
        # and exactly the kind of check-in people learn to ignore.
        done, total = self._task_progress(path)
        if not head and not total and not self._has_content(path):
            return True, (
                f"{lead}{detail}{task_note}\n"
                "Nothing to run yet — send the goal as your next message."
            )

        watches = getattr(self, "_watches", None)
        if watches is None:
            watches = self._watches = {}
        root = str(path)
        watch = ProjectWatch(path=root, name=Path(path).name, note=head, started=time.time())
        watches[root] = watch
        self._seed_watch_baseline(watch)

        lines = [f"{lead}{detail}{task_note}"]
        lines.append("Watching it now — I will speak up when tasks tick over, stall, or finish.")
        return True, "\n".join(lines)

    def poll_watch(self) -> list[tuple[str, str]]:
        """One check-in pass over started projects.

        Returns ``(project_root, message)`` pairs and nothing else: silence is
        the default. A watch speaks when a task ticks over, when the work
        finishes, and when it stalls with work outstanding — never to repeat
        "still idle", which is how a check-in becomes noise people switch off
        within a minute. Callers decide where each note belongs, since a watch
        can report on a project the user is no longer looking at.
        """
        notes: list[tuple[str, str]] = []
        for root, watch in list(getattr(self, "_watches", {}).items()):
            sess = self._session_for_root(root)
            if sess is None:
                # The session was closed: nothing left to keep tabs on.
                self._watches.pop(root, None)
                continue

            moved = len(sess.messages) != watch.last_messages
            done, total = self._task_progress(root)
            watch.last_messages = len(sess.messages)

            # Finished first, and only once: checking the increment first made
            # the last task tick produce "1/1 complete" *and* "all complete"
            # in the same breath.
            # Finished is a state, not the end of the watch: the orchestrator
            # answers it with a review that writes new tasks, and that next
            # turn must still report back.
            if total and done >= total:
                if not watch.reported_done:
                    watch.reported_done = True
                    notes.append((root, f"{watch.name}: all {total} task(s) complete — looks finished."))
                watch.last_tasks_done = done
                continue
            watch.reported_done = False

            if done != watch.last_tasks_done:
                watch.last_tasks_done = done
                watch.quiet = 0
                watch.reported_quiet = False
                notes.append((root, f"{watch.name}: {done}/{total} task(s) complete."))
            elif moved:
                watch.quiet = 0
                watch.reported_quiet = False
            else:
                watch.quiet += 1

            if watch.quiet >= _WATCH_QUIET_TICKS and not watch.reported_quiet:
                watch.reported_quiet = True
                outstanding = f"{total - done} task(s) left" if total else "no task recorded"
                notes.append(
                    (
                        root,
                        f"{watch.name}: no movement for ~{int(_WATCH_QUIET_TICKS * WATCH_INTERVAL_S)}s "
                        f"({outstanding}) — worth a look.",
                    )
                )
        return notes

    def session_busy(self, sess: Any) -> bool:
        return str(getattr(sess, "id", "")) in self.__dict__.setdefault("_busy_sessions", set())

    def dispatch_local(self, target: str, prompt: str, *, open_if_missing: bool = False) -> dict[str, Any] | None:
        """Hand *prompt* to a project open in THIS process; None if it is not here.

        Projects opened with ``open_project``/``/goto`` are sessions of this
        process, not sibling terminals, so the socket dispatch could never reach
        them and every orchestrator hand-off to them failed with "no running
        instance". A busy peer gets the prompt in its inbox (drained at its next
        tool round); an idle one runs it as a turn on a worker thread. The
        peer's final report is queued as a completion for the dispatching
        session, so the orchestrator is woken with it instead of polling.
        """
        path = self.resolve_project_path(target)
        if path is None:
            return None
        sess = self._session_for_root(path)
        if sess is None:
            if not open_if_missing:
                return None
            ok, detail = self.open_project(path)
            sess = self._session_for_root(path) if ok else None
            if sess is None:
                return {"project": Path(path).name, "path": path, "ok": False, "error": detail}
        name = Path(path).name or path
        caller = self._state_session
        if sess is caller or (caller is None and sess is self.sessions.active):
            return {
                "project": name,
                "path": path,
                "ok": False,
                "skipped": True,
                "error": "this is the current session — act locally instead of dispatching to self",
            }
        caller_name = Path(str(self._session_root(caller))).name if caller is not None else "orchestrator"
        caller_id = str(getattr(caller, "id", "") or "")
        executor = self.tool_executor

        def reply(body: str, stop: str = "done", cost: float | None = None) -> None:
            executor.push_completion(
                format_project_report(name, body, stop, cost, self.next_step_hint(path)),
                session=caller_id,
                label=f"dispatch {name}",
            )

        framed = (
            f"[Dispatched by {caller_name}]\n{prompt}\n\n"
            "Work autonomously to completion; no human is watching this turn. Your final message is "
            f"returned verbatim to {caller_name}: outcome first, then the evidence (`path:line`, command, key output)."
        )
        busy = self.__dict__.setdefault("_busy_sessions", set())
        sid = str(getattr(sess, "id", "") or "")
        # Check-and-claim under one lock: two dispatchers racing for an idle
        # peer must not both start a turn on the same conversation.
        with self._inbox_guard():
            if sid in busy:
                sess.__dict__.setdefault("inbox", []).append(f"[message from {caller_name}]\n{prompt}")
                sess.__dict__.setdefault("queued_replies", []).append(reply)
                return {"project": name, "path": path, "ok": True, "busy": True, "local": True}
            busy.add(sid)
        host = getattr(self, "turn_host", None)
        try:
            if host is not None:
                host(sess, framed, reply)
            else:
                ctx = contextvars.copy_context()
                threading.Thread(
                    target=ctx.run,
                    args=(self._run_dispatched_turn, sess, framed, name, reply),
                    name=f"ryu-dispatch-{name}",
                    daemon=True,
                ).start()
        except Exception as exc:  # noqa: BLE001 - an unstartable turn must not leave the peer marked busy
            busy.discard(sid)
            return {"project": name, "path": path, "ok": False, "local": True, "error": f"could not start: {exc}"}
        return {"project": name, "path": path, "ok": True, "busy": False, "local": True}

    def _inbox_guard(self) -> threading.Lock:
        return self.__dict__.setdefault("_inbox_lock", threading.Lock())

    def claim_session(self, sess: Any, text: str = "") -> bool:
        """Claim *sess* for a new turn; if a turn already owns it, queue *text* to its inbox.

        Check-and-claim in the critical section dispatch_local and
        take_inbox_followup use. Two loops over one conversation share its
        history and worktree: duplicated tool calls, racing commits.
        """
        sid = str(getattr(sess, "id", "") or "")
        busy = self.__dict__.setdefault("_busy_sessions", set())
        with self._inbox_guard():
            if sid in busy:
                if text:
                    sess.__dict__.setdefault("inbox", []).append(text)
                return False
            busy.add(sid)
            return True

    def _run_dispatched_turn(self, sess: Any, prompt: str, name: str, reply: Callable[..., None]) -> None:
        """Headless thread body: run one dispatched turn and report it back."""
        self.bind_turn(sess)
        sess.__dict__["_dispatched_turn"] = True
        # Registered as a pending reply so send_user_message settles it with
        # THIS turn's result, before any follow-up turn for queued messages.
        self.expect_reply(sess, reply)
        sid = str(getattr(sess, "id", "") or "")
        try:
            # dispatch_local claimed the session for this thread; we hold it.
            result = self.send_user_message(prompt, quiet=True, claimed=True)
            # No-op when send_user_message already settled it (the normal path).
            self._settle_pending(sess, result)
            # Release atomically with the inbox check, so a message queued
            # after the last follow-up is run here instead of stranded.
            while follow := self.take_inbox_followup(sess, release_sid=sid):
                self.send_user_message(follow, quiet=True, claimed=True)
        except Exception as exc:  # noqa: BLE001 - a dispatched turn must report, never vanish
            log.exception("dispatched turn for %s failed", name)
            self._settle_pending(sess, None, error=f"Error: {exc}")
        finally:
            sess.__dict__.pop("_dispatched_turn", None)
            self.unbind_turn()
            self.__dict__.setdefault("_busy_sessions", set()).discard(sid)

    def _settle_pending(self, sess: Any, result: Any, error: str | None = None) -> int:
        """Flush *sess*'s pending replies with *result* (or *error*); 0 if none wait."""
        with self._inbox_guard():
            if not sess.__dict__.get("pending_replies"):
                return 0
        if error is not None:
            return self.flush_replies(sess, stop="error", body=error, cost=0.0)
        return self.flush_replies(
            sess,
            stop=getattr(getattr(result, "stop_reason", None), "value", None)
            or str(getattr(result, "stop_reason", "done")),
            body=(getattr(result, "text", "") or "").strip(),
            cost=float(getattr(result, "cost_usd", 0.0) or 0.0),
        )

    def expect_reply(self, sess: Any, reply: Callable[..., None]) -> None:
        """Report *sess*'s current (or next) turn result through *reply*."""
        with self._inbox_guard():
            sess.__dict__.setdefault("pending_replies", []).append(reply)

    def flush_replies(
        self, sess: Any, *, stop: str = "done", body: str | None = None, cost: float | None = None
    ) -> int:
        """Send *sess*'s finished-turn result to everyone who dispatched into it.

        Only replies whose message this turn actually saw are settled: a
        dispatch still sitting in the inbox stays in ``queued_replies`` until
        a turn consumes it (see :meth:`take_inbox_followup`). Returns how many
        were sent.
        """
        with self._inbox_guard():
            box = sess.__dict__.get("pending_replies") if hasattr(sess, "__dict__") else None
            replies = list(box) if box else []
            if box:
                box[:] = []
        if not replies:
            self._report_watched_turn(sess, stop)
            return 0
        text = final_assistant_text(getattr(sess, "messages", [])) if body is None else body
        for fn in replies:
            try:
                if cost is None:
                    fn(text, stop)
                else:
                    fn(text, stop, cost)
            except Exception:
                log.debug("project reply failed", exc_info=True)
        return len(replies)

    def _report_watched_turn(self, sess: Any, stop: str = "done") -> bool:
        """Wake the orchestrator when a project it started finishes a turn.

        A `/start`ed turn has no dispatcher waiting on it, so without this the
        orchestrator only ever saw a passive "no movement" check-in and the
        project sat idle. Dispatched turns report through their own reply.
        """
        if getattr(sess, "__dict__", {}).get("_dispatched_turn"):
            return False
        try:
            root = Path(self._session_root(sess))
        except Exception:
            return False
        watches = self.__dict__.get("_watches") or {}
        watch = watches.get(str(root)) or watches.get(str(root.resolve()))
        if watch is None:
            return False
        orch = self.orchestrator_session()
        if orch is None or orch is sess:
            return False
        text = final_assistant_text(getattr(sess, "messages", []))
        self.tool_executor.push_completion(
            format_project_report(watch.name, text, stop, None, self.next_step_hint(root)),
            session=str(getattr(orch, "id", "") or ""),
            label=f"turn {watch.name}",
        )
        watch.last_messages = len(getattr(sess, "messages", []))
        watch.quiet = 0
        watch.reported_quiet = True
        return True

    @staticmethod
    def next_task_prompt(root: str | Path) -> str:
        """The next unblocked atomic task in *root* as a work prompt, or ''."""
        from .tasks import TaskManager

        try:
            task = TaskManager(Path(root)).find_next_atomic_task()
        except Exception:  # noqa: BLE001 - a broken task file must not stop a report
            return ""
        if not task:
            return ""
        body = (task.get("description") or "").strip()
        head = f"Work on task {task['id']}: {task.get('title', '')}".strip()
        return f"{head}\n\n{body}" if body else head

    @staticmethod
    def _has_content(root: str | Path) -> bool:
        """True when *root* holds anything besides ryu's own state — something to review."""
        try:
            return any(p.name not in (".ryu", ".git") for p in Path(root).iterdir())
        except OSError:
            return False

    def _review_spent(self, root: str | Path) -> bool:
        """True when the standing review already ran and the task store has not moved since."""
        seen = self.__dict__.get("_reviewed", {}).get(str(Path(root).resolve()))
        return seen is not None and seen == self._task_progress(root)

    def _mark_reviewed(self, root: str | Path) -> None:
        self.__dict__.setdefault("_reviewed", {})[str(Path(root).resolve())] = self._task_progress(root)

    def next_step_hint(self, root: str | Path) -> str:
        """Task state appended to a project report, naming the orchestrator's next move."""
        done, total = self._task_progress(root)
        name = Path(root).name
        nxt = self.next_task_prompt(root)
        call = f"projects(action='next', project='{name}')"
        if nxt:
            return f"Tasks: {done}/{total} complete. Next open — {nxt.splitlines()[0]}. Call {call} now to dispatch it."
        state = (
            f"Tasks: {done}/{total} complete; every open task is blocked."
            if total > done
            else f"Tasks: {done}/{total} complete, none open."
        )
        if self._review_spent(root):
            return f"{state} The standing review already ran and added no tasks — settle this project."
        return f"{state} Call {call} now to dispatch the standing review."

    def next_dispatch_prompt(self, target: str, *, review: bool = False) -> tuple[str | None, str]:
        """``(path, prompt)`` for *target*'s next unit: its next open task, else the review.

        The fallback review runs once per task-store state: a review that adds
        no tasks returns ``(path, '')`` on the next call instead of looping.
        ``review=True`` always forces one.
        """
        from .fleet import review_prompt

        path = self.resolve_project_path(target)
        if path is None:
            return None, ""
        prompt = "" if review else self.next_task_prompt(path)
        if prompt:
            return path, prompt
        if not review and self._review_spent(path):
            return path, ""
        self._mark_reviewed(path)
        return path, review_prompt()

    def kickoff_prompt(self, root: str | Path, goal: str = "") -> str:
        """What `/start` runs: the goal, else the next open task, else the standing review.

        An empty, freshly created project gets '' — there is nothing to review.
        """
        from .fleet import review_prompt

        if goal.strip():
            return goal.strip()
        nxt = self.next_task_prompt(root)
        if nxt:
            return nxt
        if not self._task_progress(root)[1] and not self._has_content(root):
            return ""
        self._mark_reviewed(root)
        return review_prompt()

    def local_transcript(self, target: str, limit: int = 40) -> str | None:
        """Recent turns of a project open in this process, or None if it is not."""
        path = self.resolve_project_path(target)
        if not path:
            return None
        sess = self._session_for_root(path)
        if sess is None:
            return None
        from .agents import format_transcript

        messages = list(sess.messages)
        body = format_transcript(messages[-limit:]) or "(no messages yet)"
        if len(messages) > limit:
            body = f"… showing the last {limit} of {len(messages)} messages\n\n" + body
        state = "working" if self.session_busy(sess) else "idle"
        return f"{Path(path).name} (in-process, {state})\n{body}"

    def _drain_inbox(self) -> str:
        """Messages other projects sent this session while it was mid-turn."""
        sess = self._state_session
        if not getattr(sess, "__dict__", {}).get("inbox"):
            return ""
        with self._inbox_guard():
            return self._consume_inbox(sess)

    @staticmethod
    def _consume_inbox(sess: Any) -> str:
        """Empty *sess*'s inbox; its senders now await this turn. Hold the inbox guard."""
        d = sess.__dict__
        box = d.get("inbox") or []
        items, box[:] = list(box), []
        queued = d.get("queued_replies") or []
        if queued:
            d.setdefault("pending_replies", []).extend(queued)
            queued[:] = []
        return "\n\n".join(items)

    def take_inbox_followup(self, sess: Any, release_sid: str | None = None) -> str:
        """Messages queued for *sess* that no turn has seen yet, as a prompt.

        Called when a turn ends. Non-empty means the caller must run a
        follow-up turn with it (the session stays busy). Empty releases
        *release_sid* from the busy set in the same critical section a
        dispatcher checks, so a message can never land in an inbox no turn
        will drain.
        """
        if not hasattr(sess, "__dict__"):
            return ""
        with self._inbox_guard():
            if sess.__dict__.get("inbox"):
                return self._consume_inbox(sess)
            if release_sid is not None:
                self.__dict__.setdefault("_busy_sessions", set()).discard(release_sid)
            return ""

    def give_task(self, target: str, title: str, description: str = "") -> tuple[bool, str]:
        """Write a task into *target*'s task store without switching to it.

        A task is a file under ``<project>/.ryu/tasks``, so this needs no live
        turn in the peer and works for a project that is closed, offline, or on
        the other side of a switch. That is what makes "hand this project a
        piece of work" a single step instead of open-then-write.
        """
        # Validate the cheap, caller-supplied input first. Resolving the project
        # is the expensive, ambiguous step, and a blank title should be reported
        # as a blank title rather than as "no such project".
        head = (title or "").strip()
        if not head:
            return False, "A task needs a title."
        path = self.resolve_project_path(target)
        if path is None:
            return False, f"No project matching {target!r}."
        try:
            from .tasks import TaskManager

            tm = TaskManager(Path(path))
            task_id, _ = tm.create_task(head, (description or "").strip())
        except Exception as exc:  # noqa: BLE001 - report, never raise into a turn
            return False, f"Could not write task: {exc}"
        name = Path(path).name or path
        return True, f"Task {task_id} added to {name}: {head}"

    @staticmethod
    def _validate_project_root(raw: str) -> tuple[bool, str]:
        """Check that *raw* names a directory a session could work in."""
        try:
            path = Path(raw).expanduser().resolve()
        except (OSError, ValueError) as exc:
            return False, f"Error: {raw!r} is not a usable path ({exc})"
        if not path.is_dir():
            return False, f"Error: {path} is not a directory."
        return True, str(path)

    def _set_session_root(self, rest: str, session_id: str | None = None) -> str:
        """``/session root [<id>] <path>`` — point a session at a project.

        This is the whole point of the per-session dimension: the process still
        boots in one directory, but a session can work in another.  Everything
        the project owns moves with it: ``.ryu`` (memory, conversations, trace,
        audit), the task store, the sandbox write roots, bash cwd, metadata,
        ``{{ cwd }}``, the project system prompt, the tool set and the
        permission mode.  Memory is the exception that is two-tier rather than
        per project: the project store moves, the global store under ``~/.ryu``
        stays reachable from every project.
        """
        rest = rest.strip()
        if not rest:
            return "Usage: /session root [<id>] <path>"
        # Only treat the first token as a session id when it is *only* digits
        # AND something follows. Splitting on whitespace unconditionally would
        # mangle a path containing a space ("/tmp/my project" -> "project").
        head, _, tail = rest.partition(" ")
        if head.isdigit() and tail.strip():
            target, raw = head, tail.strip()
        else:
            target, raw = self.sessions.active_id, rest
        sess = self.sessions.get(target)
        if sess is None:
            return f"No such session '{target}'."
        if raw in ("-", "reset", "default"):
            sess.project_root = self.sessions.default_root
            if target == self.sessions.active_id:
                self._on_session_switched(sess)
            return f"Session '{target}' back to the process root ({sess.project_root})."
        ok, value = self._validate_project_root(raw)
        if not ok:
            return value
        sess.project_root = value
        if target == self.sessions.active_id:
            self._on_session_switched(sess)
        note = " — it is the active session, so tool state moved with it" if target == self.sessions.active_id else ""
        return f"Session '{target}' now works in {value}{note}."

    def _cmd_session(self, arg: str) -> str:
        """`/session` — list / new / switch / close / rename interactive sessions.

        Note: in the TUI the actual focus-switch + scrollback swap is handled by
        the front-end (it intercepts /session). This core handler is the
        headless/REPL fallback and the source of truth for list/new/close.
        """
        parts = arg.split(None, 1)
        sub = parts[0].lower() if parts else "list"
        rest = parts[1].strip() if len(parts) > 1 else ""
        if sub in ("", "list", "ls"):
            lines = ["Sessions:"]
            for s in self.sessions.snapshot(self.api.count_tokens_estimate):
                mark = "*" if s["active"] else " "
                tag = " (main)" if s["main"] else ""
                root = s.get("project_root") or ""
                where = f"  [{root}]" if root and Path(root) != Path.cwd() else ""
                lines.append(
                    f"  {mark} {s['id']}: {s['name']}{tag} — {s['messages']} msgs, ~{s['tokens']:,} tok{where}"
                )
            return "\n".join(lines)
        if sub in ("new", "spawn"):
            # ``new [name] [path]`` — a second word is a project to root it at.
            bits = rest.split(None, 1)
            name = bits[0] if bits else None
            target = bits[1].strip() if len(bits) > 1 else None
            if target:
                ok, why = self._validate_project_root(target)
                if not ok:
                    return why
            sess = self.new_session(name=name, project_root=target)
            self.sessions.switch(sess.id)
            where = f" rooted at {target}" if target else ""
            return f"Created and switched to session '{sess.id}' ({sess.name}){where}."
        if sub in ("root", "cwd", "project"):
            return self._set_session_root(rest)
        if sub in ("switch", "go", "sw"):
            if not self.sessions.switch(rest):
                return f"No such session '{rest}'."
            return f"Switched to session '{rest}' ({self.sessions.active.name})."
        if sub in ("close", "rm", "kill"):
            ok, msg = self.sessions.close(rest)
            return msg
        if sub in ("rename", "mv"):
            rn = rest.split(None, 1)
            if len(rn) < 2:
                return "Usage: /session rename <id> <new name>"
            if not self.sessions.rename(rn[0], rn[1]):
                return f"No such session '{rn[0]}'."
            return f"Renamed session '{rn[0]}' to '{rn[1]}'."
        from . import commands as cmdreg

        return cmdreg.help_text("session")

    def save_conversation(self, name: str = "", scrollback: list | None = None) -> str | None:
        """Archive the active session, updating its existing entry if any."""
        return self.conversation_saver(name, scrollback)()

    def conversation_saver(self, name: str = "", scrollback: list | None = None) -> Callable[[], str | None]:
        """Snapshot the active session now; the returned callable does the slow part.

        Token counting and JSON-encoding a long history cost ~180ms at 4k
        messages, so the TUI autosave runs the callable off the event loop.
        Only the list copies happen here, on the caller's thread.
        """
        sess = self.sessions.active
        records = scrollback if scrollback is not None else sess.scrollback
        messages = list(self.messages)
        records = list(records) if isinstance(records, list) else []
        store, api, prior = self.conversations, self.api, self._active_conversation_id

        def save() -> str | None:
            try:
                tokens = api.count_tokens_estimate(messages)
            except Exception:
                tokens = 0
            conv_id = store.save(
                messages=messages,
                scrollback=records,
                conv_id=prior,
                name=name,
                session_name=sess.name,
                tokens=tokens,
            )
            if conv_id and self.sessions.active is sess and self._active_conversation_id == prior:
                self._active_conversation_id = conv_id
            return conv_id

        return save

    def restore_conversation(self, ref: str) -> tuple[bool, str]:
        """Load an archived conversation into the ACTIVE session.

        Restores both halves of the state: ``messages`` (so the model actually
        remembers the conversation) and ``scrollback`` (so the front-end can
        repaint it). The caller is responsible for the repaint.
        """
        conv = self.conversations.load(ref)
        if conv is None:
            return False, f"No conversation '{ref}'. Try /conversations list."
        if self.messages:
            self.save_conversation()
        sess = self.sessions.active
        self.messages = list(conv.messages)
        sess.scrollback = list(conv.scrollback)
        self._active_conversation_id = conv.meta.id
        try:
            self.context_mgr = ContextManager(self.config, self.api)
        except Exception:
            pass
        return True, (f"Restored conversation {conv.meta.id} ({conv.meta.label()}) — {len(conv.messages)} messages.")

    def _cmd_conversation(self, arg: str) -> str:
        """`/conversations` — list / restore / save / rename / delete / export / import / share."""
        parts = arg.split(None, 1)
        sub = parts[0].lower() if parts else "list"
        rest = parts[1].strip() if len(parts) > 1 else ""
        if sub.isdigit():
            sub, rest = "restore", sub

        if sub in ("", "list", "ls"):
            entries = self.conversations.list()
            if not entries:
                return "No saved conversations yet."
            lines = ["Conversations:", ""]
            for m in entries:
                mark = "*" if m.id == self._active_conversation_id else " "
                lines.append(
                    f" {mark} {m.id:>3}  {m.when()}  ({m.age():>3} ago)  {m.message_count:>3} msgs  ~{m.tokens:,} tok"
                )
                lines.append(f"        {m.label()}")
            lines.append("")
            lines.append("Restore with: /conversations restore <id>")
            return "\n".join(lines)

        if sub in ("restore", "load", "open", "go"):
            if not rest:
                return "Usage: /conversations restore <id>"
            ok, msg = self.restore_conversation(rest)
            return msg

        if sub in ("save", "new"):
            conv_id = self.save_conversation(name=rest)
            if conv_id is None:
                return "Nothing to save — this conversation is empty."
            return f"Saved conversation {conv_id}." + (f" ({rest})" if rest else "")

        if sub in ("rename", "mv"):
            bits = rest.split(None, 1)
            if len(bits) < 2:
                return "Usage: /conversations rename <id> <name>"
            if not self.conversations.rename(bits[0], bits[1]):
                return f"No conversation '{bits[0]}'."
            return f"Renamed conversation {bits[0]} to '{bits[1]}'."

        if sub in ("delete", "rm", "del"):
            if not rest:
                return "Usage: /conversations delete <id>"
            if not self.conversations.delete(rest):
                return f"No conversation '{rest}'."
            if rest == self._active_conversation_id:
                self._active_conversation_id = None
            return f"Deleted conversation {rest}."

        if sub in ("export", "dump"):
            if not rest:
                return "Usage: /conversations export <id> [path]"
            ref, _, target = rest.partition(" ")
            _ok, msg = self.conversations.export_archive(ref, target.strip() or None)
            return msg

        if sub in ("import", "load-file", "file"):
            if not rest:
                return "Usage: /conversations import <path>"
            new_id, msg = self.conversations.import_archive_file(rest)
            if new_id is None:
                return msg
            return msg + f" Restore it with: /conversations restore {new_id}"

        if sub in ("share", "md", "markdown"):
            if not rest:
                return "Usage: /conversations share <id> [path]"
            ref, _, target = rest.partition(" ")
            _ok, msg = self.conversations.share_markdown(ref, target.strip() or None)
            return msg

        from . import commands as cmdreg

        return cmdreg.help_text("conversations")

    def _tracer_or_none(self) -> Any:
        """The session tracer, or ``None`` on a partially constructed instance."""
        try:
            return getattr(self, "tracer", None)
        except Exception:
            return None

    def _emit_trace(self, kind: str, **fields: Any) -> None:
        """Defensive trace emit — tolerates partially constructed instances
        (tests, crashover) where the tracer is not yet attached."""
        tracer = self._tracer_or_none()
        if tracer is not None:
            tracer.emit(kind, **fields)

    def _trace_api(
        self, resp: dict[str, Any], duration_s: float, fp: dict[str, Any] | None = None
    ) -> None:
        """Emit one api_call trace event from a backend response.

        With ``fp`` (a :func:`cache_attrib.fingerprint` of the request) the
        event also names the cause of a cache miss against the previous call.
        """
        try:
            from .fleet_stats import usage_numbers
            from .trace import api_call_fields

            input_tokens, cache_read, cache_write, total_cost = usage_numbers(resp)
            self._fleet_record(input_tokens, cache_read, cache_write, total_cost, duration_s)
            extra: dict[str, Any] = {}
            if fp is not None:
                from . import cache_attrib

                now = time.monotonic()
                prev = self.__dict__.get("_last_cache_fp")
                prev_ts = self.__dict__.get("_last_cache_ts")
                gap = (now - duration_s - prev_ts) if prev_ts is not None else None
                prompt = input_tokens + cache_read + cache_write
                cause = cache_attrib.classify(prev, fp, gap, cache_read, prompt)
                extra = {"sys_hash": fp["sys_hash"], "tools_hash": fp["tools_hash"]}
                if gap is not None:
                    extra["gap_s"] = round(gap, 1)
                if prev is not None:
                    div = cache_attrib.first_divergence(prev["msg_hashes"], fp["msg_hashes"])
                    if div is not None:
                        extra["first_divergent_msg"] = div
                if cause:
                    extra["miss_cause"] = cause
                self.__dict__["_last_cache_fp"] = fp
                self.__dict__["_last_cache_ts"] = now
            self._emit_trace("api_call", **api_call_fields(resp, duration_s), **extra)
        except Exception:
            log.debug("trace api emit failed", exc_info=True)

    def _fleet_row(self) -> tuple[str, str] | None:
        """``(key, label)`` of the session this turn belongs to, for :mod:`fleet_stats`."""
        try:
            sess = self._state_session
        except Exception:
            return None
        if sess is None:
            return None
        sid = str(getattr(sess, "id", "") or "")
        root = getattr(sess, "project_root", None) or getattr(self.sessions, "default_root", None) or ""
        name = Path(root).name if root else (getattr(sess, "name", "") or sid)
        return sid, (name if sid in ("", "0") else f"{name}#{sid}")

    def _fleet_record(
        self, input_tokens: int, cache_read: int, cache_write: int, cost: float, duration_s: float
    ) -> None:
        stats = self.__dict__.get("fleet_stats")
        if stats is not None and (row := self._fleet_row()) is not None:
            stats.record_call(
                row[0],
                label=row[1],
                cost=cost,
                input_tokens=input_tokens,
                cache_read=cache_read,
                cache_write=cache_write,
                duration_s=duration_s,
            )

    def fleet_phase(self, phase: str, detail: str = "") -> None:
        """Tell the fleet pane what this turn is waiting on (model/tool/agent/idle)."""
        stats = self.__dict__.get("fleet_stats")
        if stats is not None and (row := self._fleet_row()) is not None:
            stats.set_phase(row[0], phase, detail, label=row[1])

    def _cache_fingerprint(self, system: Any, messages: list[dict[str, Any]]) -> dict[str, Any] | None:
        try:
            from .cache_attrib import fingerprint

            return fingerprint(self.config.model, system, self.config.tools or [], messages)
        except Exception:
            log.debug("cache fingerprint failed", exc_info=True)
            return None

    def _trace_api_error(self, label: str, exc: BaseException, duration_s: float) -> None:
        """Emit one api_error event for a request the turn gave up on.

        Emitted only at the turn's outermost send (``_send_next``), after every
        inner recovery layer has run, so one failed request is one record.
        The inner layers trace under their own kinds (``api_retry``,
        ``free_model_cooldown``, ``free_failover``), so no kind counts the same
        event twice.
        """
        try:
            from .trace import api_error_fields

            cfg = self.config
            fields = api_error_fields(
                label, exc, duration_s, backend=getattr(cfg, "backend", ""), model=getattr(cfg, "model", "")
            )
            self._emit_trace("api_error", **fields)
        except Exception:
            log.debug("trace api_error emit failed", exc_info=True)

    def _trace_retry(self, *, label: str, attempt: int, wait_s: float, exc: BaseException) -> None:
        """RetryPolicy observer: one api_retry event per backoff sleep."""
        fields: dict[str, Any] = {
            "label": label,
            "attempt": attempt,
            "wait_s": wait_s,
            "error_type": type(exc).__name__,
            "error": str(exc)[:500],
        }
        status = getattr(exc, "status_code", None)
        if status is not None:
            fields["status_code"] = status
        self._emit_trace("api_retry", **fields)

    def _record_cost(self, resp: dict[str, Any]) -> None:
        cost = resp.get("cost", {})
        if cost:
            self._add_session_cost(cost.get("total_cost", 0.0))
            return
        usage = resp.get("usage", {})
        if usage:
            input_tokens = usage.get("input_tokens", 0)
            output_tokens = usage.get("output_tokens", 0)
            if input_tokens or output_tokens:
                estimated_cost = (input_tokens * 0.5 + output_tokens * 1.5) / 1_000_000
                self._add_session_cost(estimated_cost)

    def _observe_prompt(self, resp: dict[str, Any], outgoing: list[dict[str, Any]]) -> None:
        """Hand the provider's billed prompt size to the accountant (ground truth)."""
        try:
            from .fleet_stats import usage_numbers

            fresh, read, write, _cost = usage_numbers(resp)
            if fresh + read + write > 0:
                self.context_mgr.observe_usage(fresh + read + write, self.messages, cache_read=read, sent=outgoing)
        except Exception:
            log.debug("provider usage not observed", exc_info=True)

    def _add_session_cost(self, amount: float) -> None:
        # Dispatched-turn threads and the TUI worker both record spend; a bare
        # `+=` from two threads is a lost update.
        with _SESSION_COST_LOCK:
            self.session_cost = getattr(self, "session_cost", 0.0) + (amount or 0.0)

    # -- send path --------------------------------------------------------

    @staticmethod
    def _is_transient_error(exc: BaseException) -> bool:
        """Heuristic: is *exc* the kind of failure model rotation can fix?

        Deliberately duck-typed rather than SDK-typed: this runs on whatever
        the active backend raised, and free-model failover must not import (or
        depend on) a specific provider SDK's exception hierarchy. A 429/5xx,
        a timeout, a dropped connection, or an exhausted retry ladder are all
        things a different upstream model can plausibly serve.
        """
        status = getattr(exc, "status_code", None)
        if status in (429, 500, 502, 503, 504, 529):
            return True
        name = type(exc).__name__
        if name in (
            "RateLimitError",
            "APIConnectionError",
            "APITimeoutError",
            "ConnectError",
            "ConnectTimeout",
            "ReadTimeout",
            "TimeoutException",
            "TimeoutError",
            "ConnectionError",
            "ConnectionResetError",
            "ConnectionAbortedError",
            "BrokenPipeError",
            "RemoteProtocolError",
            "RetryExhausted",
            "TransientError",
        ):
            return True
        msg = str(exc).lower()
        return any(
            s in msg
            for s in (
                "429",
                "rate limit",
                "rate-limit",
                "timed out",
                "timeout",
                "connection",
                "502",
                "503",
                "504",
                "500",
                "temporarily unavailable",
                "overloaded",
            )
        )

    @staticmethod
    def _is_empty_response(resp: dict[str, Any]) -> bool:
        """True when a response carries neither text nor a tool call.

        A 200 that says nothing is the third transient shape the failover
        contract promises to absorb (the other two being raised errors and
        rate limits), and it is the one that most often slips past retry
        logic: nothing threw, so nothing was retried.
        """
        for block in (resp or {}).get("content") or []:
            if block.get("type") == "tool_use":
                return False
            if block.get("type") == "text" and (block.get("text") or "").strip():
                return False
        return True

    def _openrouter_key(self) -> str:
        import os

        return (getattr(self.config, "openrouter_api_key", "") or "") or os.environ.get(
            "OPENROUTER_API_KEY", ""
        )

    def _freebie_store(self):
        """Canonical, session-persistent ranked-model store.

        ONE instance per Ryu, shared by the failover send path and every
        ``/free`` subcommand. That sharing is load-bearing: the session
        blacklist (models that 429'd) is in-memory state on this object, so a
        slash command that builds its *own* store reports an empty blacklist
        and a ``/free reset`` that clears the throwaway leaves the live one
        untouched — the user is told the blacklist was cleared and nothing
        was. Cached so the blacklist accumulates across turns instead of
        resetting every call, which would otherwise let a drive rediscover the
        same throttled model every single round.
        """
        store = getattr(self, "_freebie_store_cache", None)
        if store is None:
            from .freebie import FreeModelStore

            store = FreeModelStore()
            store.load()
            self._freebie_store_cache = store
        return store

    def _free_failover_available(self) -> bool:
        """True when the ranked free-model waterfall can actually serve a call.

        Three independent conditions, all required: the flag is on, an
        OpenRouter key exists, and the ranked store is non-empty. The PRIMARY
        backend is deliberately not a condition: FreebieClient talks to
        OpenRouter over its own HTTP client with its own key, so a Venice or
        Anthropic primary can fail over just as well. Requiring an OpenRouter
        primary made failover dead for the default (Venice) configuration --
        the same "flag on, nothing runs" defect, one layer down.
        """
        if not bool(getattr(self.config, "free_auto_failover", False)):
            return False
        if not self._openrouter_key():
            return False
        try:
            return not self._freebie_store().is_empty()
        except Exception:
            return False

    def _send_message(
        self,
        messages: list[dict[str, Any]],
        system: Any = None,
        tools_override: list[dict[str, Any]] | None = None,
        on_fallback: Callable[[str], None] | None = None,
    ) -> dict[str, Any]:
        """Send one request, honouring ``free_auto_failover``.

        The single choke point for the agent loop. The primary backend is
        always tried first and its behaviour is unchanged when failover is
        off. When it is on and the backend is OpenRouter, a transient failure
        (429/5xx/timeout/connection) or an empty completion walks down the
        ranked free models via :class:`FreebieClient` instead of failing the
        turn -- the difference between a free-tier overnight drive finishing
        and dying at 3am.
        """
        from .policy import retry_observer

        token = retry_observer.set(self._trace_retry)
        try:
            resp = self.api.send_message(messages, system=system, tools_override=tools_override)
        except Exception as exc:
            if not (self._free_failover_available() and self._is_transient_error(exc)):
                raise
            note = f"primary backend failed ({type(exc).__name__}: {exc}); failing over to ranked free models"
            log.warning("free failover: %s", note)
            if on_fallback:
                on_fallback(note)
            return self._traced_free_failover(
                "primary_error", messages, system, tools_override, primary_error=exc
            )
        finally:
            retry_observer.reset(token)

        if self._free_failover_available() and self._is_empty_response(resp):
            note = "primary backend returned an empty completion; failing over to ranked free models"
            log.warning("free failover: %s", note)
            if on_fallback:
                on_fallback(note)
            return self._traced_free_failover("empty_completion", messages, system, tools_override)
        return resp

    def _traced_free_failover(
        self,
        reason: str,
        messages: list[dict[str, Any]],
        system: Any,
        tools_override: list[dict[str, Any]] | None,
        primary_error: BaseException | None = None,
    ) -> dict[str, Any]:
        """Run the waterfall and emit one free_failover event for the transition.

        Emitted once the outcome is known, so the record names the model
        switched to (``served``), or says nothing could serve (``exhausted``).
        Per-model rotation inside the waterfall is ``free_model_cooldown``.
        """
        fields: dict[str, Any] = {
            "reason": reason,
            "primary_backend": getattr(self.config, "backend", ""),
            "primary_model": getattr(self.config, "model", ""),
        }
        if primary_error is not None:
            fields["primary_error_type"] = type(primary_error).__name__
            status = getattr(primary_error, "status_code", None)
            if status is not None:
                fields["primary_status_code"] = status
        try:
            resp = self._free_failover(messages, system, tools_override, primary_error=primary_error)
        except Exception as exc:
            self._emit_trace("free_failover", outcome="exhausted", final_error_type=type(exc).__name__, **fields)
            raise
        meta = resp.get("_freebie") or {}
        self._emit_trace(
            "free_failover",
            outcome="served",
            model_used=meta.get("model_used") or resp.get("model") or "?",
            tried=list(meta.get("tried") or []),
            **fields,
        )
        return resp

    def send_message(
        self,
        messages: list[dict[str, Any]],
        system: Any = None,
        tools_override: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Backend-compatible alias for :meth:`_send_message`.

        Lets a Ryu instance stand in for its own backend wherever a
        backend-shaped object is expected (auto-drive Driver turns), so
        free-model failover covers those paths too rather than stopping at the
        interactive loop.
        """
        return self._send_message(messages, system=system, tools_override=tools_override)

    def _free_failover(
        self,
        messages: list[dict[str, Any]],
        system: Any,
        tools_override: list[dict[str, Any]] | None,
        primary_error: BaseException | None = None,
    ) -> dict[str, Any]:
        """Serve the request from the ranked free-model waterfall."""
        import time as _time

        from .freebie import FreebieClient, FreebieExhaustedError, to_ryu_response

        tools = tools_override if tools_override is not None else (self.config.tools or [])
        def _on_model_failure(model_id: str, exc: BaseException, cooldown_s: float | None) -> None:
            fields: dict[str, Any] = {
                "model": model_id,
                "error_type": type(exc).__name__,
                "error": str(exc)[:500],
                "cooldown_s": cooldown_s,
            }
            status = getattr(exc, "status_code", None)
            if status is not None:
                fields["status_code"] = status
            self._emit_trace("free_model_cooldown", **fields)

        client = FreebieClient(
            self._openrouter_key(),
            store=self._freebie_store(),
            tools_required=bool(tools),
            on_model_failure=_on_model_failure,
        )
        budget = float(getattr(self.config, "free_max_wait", 0) or 0)
        deadline = _time.monotonic() + budget
        try:
            while True:
                try:
                    result = client.complete(
                        messages,
                        system=SystemPrompt.coerce(system).to_text() or None,
                        max_tokens=int(getattr(self.config, "max_tokens", 2048) or 2048),
                        tools=tools or None,
                    )
                    break
                except FreebieExhaustedError as exc:
                    # Everything is cooling down. Wait for the soonest model
                    # if that fits the budget, rather than failing the turn.
                    wait = exc.retry_in
                    remaining = deadline - _time.monotonic()
                    if wait is None or wait > remaining:
                        self._emit_trace(
                            "free_exhausted",
                            action="stop",
                            tried=list(exc.tried),
                            retry_in_s=wait,
                            budget_left_s=round(max(0.0, remaining), 1),
                        )
                        raise
                    self._emit_trace("free_exhausted", action="wait", tried=list(exc.tried), retry_in_s=wait)
                    log.warning("free failover: all models cooling; waiting %.0fs", wait)
                    _time.sleep(wait + 0.5)
        except FreebieExhaustedError as exc:
            local = self._free_failover_local(messages, system, tools_override)
            if local is not None:
                return local
            if primary_error is not None:
                raise primary_error from exc
            raise exc
        resp = to_ryu_response(result)
        used = (resp.get("_freebie") or {}).get("model_used", "?")
        log.info("free failover served by %s", used)
        return resp

    def _free_failover_local(
        self,
        messages: list[dict[str, Any]],
        system: Any,
        tools_override: list[dict[str, Any]] | None,
    ) -> dict[str, Any] | None:
        """Terminal fallback to a local OpenAI-compatible server.

        Opt-in (``free_fallback_local: true``). A local server has no rate
        limit and no cost, so it is the always-available floor once every
        cloud free model has throttled. Returns ``None`` when disabled or when
        no local server answers, so the caller surfaces the original error.
        """
        if not bool(getattr(self.config, "free_fallback_local", False)):
            return None
        import copy as _copy

        cfg = _copy.copy(self.config)
        cfg.backend = "ollama"
        cfg.model = getattr(self.config, "free_local_model", "") or ""
        try:
            backend = create_backend(cfg)
            # No api_call here: the response returns through _send_message, whose
            # callers trace it (_trace_api); wrapping it would count the call twice.
            resp = backend.send_message(messages, system=system, tools_override=tools_override)
            log.info("free failover: served by local fallback")
            return resp
        except Exception as exc:
            log.warning("free failover: local fallback unavailable: %s", exc)
            return None

    def get_system_mode(self) -> str:
        return self.system_mode

    def get_system_mode_display(self) -> str:
        mode_path = self.project_root / ".ryu" / "system_mode.txt"
        if mode_path.exists():
            content = mode_path.read_text().strip()
            for prefix in ("custom:", "project:"):
                if content.startswith(prefix) and (self.system_mode == "custom" or prefix == "project:"):
                    return f"{prefix}{content[len(prefix):][:12]}"
        return self.system_mode

    def handle_slash_command(self, text: str, progress_callback=None) -> str | None:
        """Process a ``/command``. Returns a status string, or ``None`` if the
        text is not a slash line at all.

        Dispatch is table-driven from :mod:`ryu_ai.commands`: the registry
        resolves aliases, folds plurals onto their singular namespace, applies
        cross-namespace normalisation (``/models free`` → ``/free list``), and
        names the handler method. An unknown command returns a "did you mean"
        repair instead of falling through to the model as chat text.
        """
        from . import commands as cmdreg

        if not cmdreg.is_command(text):
            return None

        res = cmdreg.resolve(text)
        if not res.ok:
            hint = ""
            if res.suggestions:
                hint = "  Did you mean: " + ", ".join(res.suggestions)
            return (f"Unknown command '/{res.token}'.\n{hint}\nUse /help for the grouped command list.").replace(
                "\n\n", "\n"
            )

        cmd = res.command
        assert cmd is not None  # res.ok
        handler = getattr(self, cmd.handler, None)
        if handler is None:
            return f"Command /{cmd.name} is registered but its handler '{cmd.handler}' is missing — this is a ryu bug."
        if cmd.wants_progress:
            return handler(res.arg, progress_callback=progress_callback)
        return handler(res.arg)

    def slash_completions(self, prefix: str) -> list[tuple[str, str]]:
        """Completion candidates for a partial slash line (used by the TUI)."""
        from . import commands as cmdreg

        return cmdreg.completions(prefix)

    def _cmd_advisory(self, arg: str) -> str:
        """Post or inspect a cross-agent advisory.

        Usage:
          /advisory <text>   post an advisory from the user to all active agents
          /advisory          show the current advisory board
          /advisory clear    clear the board
        """
        orch = getattr(self, "orchestrator", None)
        if orch is None:
            return "Advisory board unavailable."
        arg = arg.strip()
        if not arg:
            digest = orch.advisory_digest(max_items=12, max_chars=1200)
            return digest or "Advisory board is empty. Use /advisory <text> to post one."
        if arg.lower() == "clear":
            n = orch.advisories.clear()
            return f"Cleared {n} advisory(ies)."
        orch.post_advisory("user", arg)
        return (
            "Advisory posted as [user] — all active agents (and the leader) will see "
            "it on their next turn. Use it to steer everyone while you rebuild, clear "
            "caches, or edit shared files."
        )

    def _cmd_drive(self, arg: str, progress_callback=None) -> str:
        """Auto-driver mode: a Driver agent directs a Worker agent toward a goal.

        Usage: ``/drive [--rounds N] <goal>``
        """
        from .autodrive import run_auto_drive

        max_rounds = 1000
        tokens = arg.split()
        goal_tokens: list[str] = []
        i = 0
        while i < len(tokens):
            tok = tokens[i]
            if tok == "--rounds" and i + 1 < len(tokens):
                try:
                    max_rounds = max(1, int(tokens[i + 1]))
                except ValueError:
                    return "Error: --rounds requires an integer"
                i += 2
                continue
            goal_tokens.append(tok)
            i += 1
        goal = " ".join(goal_tokens).strip()
        if not goal:
            return "Usage: /drive [--rounds N] <goal>"

        def _on_turn(turn):
            label = "DRIVER" if turn.speaker == "driver" else "WORKER"
            preview = turn.text if len(turn.text) <= 1500 else turn.text[:1500] + "…"
            msg = f"[{label} r{turn.round}] {preview}"
            if progress_callback:
                progress_callback(msg)
            else:
                print(msg)

        transcript_path = self.config.data_root / "autodrive" / (datetime.now().strftime("%Y%m%d-%H%M%S") + ".md")
        result = run_auto_drive(
            self,
            goal,
            max_rounds=max_rounds,
            use_tools=True,
            on_turn=_on_turn,
            transcript_path=transcript_path,
        )
        return (
            f"\nAuto-drive {result.status} after {result.rounds} round(s).\n"
            f"Transcript: {transcript_path}\n"
            f"Final: {result.final_driver_message[:400]}"
        )

    def _cmd_model(self, arg: str) -> str:
        """``/model`` — show, set, list, search, or rank models.

        Bare invocation reports; a bare argument sets. Everything catalogue-
        shaped is a verb subcommand so `/model list`, `/model search qwen` and
        `/model top context` read consistently with every other namespace.
        Free/cheap subcommands are normalised to `/free` by the registry.
        """
        from . import commands as cmdreg

        cmd = cmdreg.require("model")
        sub, rest = cmdreg.resolve_sub(cmd, arg)

        if sub == "list":
            return self._cmd_models(rest)
        if sub == "search":
            if not rest:
                return "Usage: /model search <query>"
            return self._cmd_models(rest)
        if sub == "refresh":
            return self._cmd_models("refresh")
        if sub == "top":
            return self._cmd_models(f"top {rest}".strip())
        if sub == "cheap":
            return self._cmd_free(f"cheap {rest}".strip())
        if sub == "info":
            if not rest:
                return "Usage: /model info <id>"
            return self._cmd_model_info(rest)
        if sub == "rank":
            return self._cmd_model_rank(rest)

        if not arg:
            profile = getattr(self.api, "profile", None)
            if profile is not None:
                detail = f"Backend: {profile.name} ({profile.label})  endpoint {profile.base_url}"
                auth = getattr(self.api, "auth", "")
                if auth:
                    detail += f"  auth {auth}"
                return f"Current model: {self.config.model}\n{detail}"
            return f"Current model: {self.config.model} (backend: {self.api.backend_name})"
        arg = arg.strip()
        backend_key = self.api.backend_name
        aliases = MODEL_ALIASES.get(backend_key, {})

        if arg not in aliases:
            redirect = self._model_arg_redirect(arg)
            if redirect is not None:
                return redirect

        if arg in aliases:
            resolved = aliases[arg]
            self.config.model = resolved
            note = self._persist_settings(model=resolved)
            return (
                f"Model set to {resolved} (alias '{arg}', backend: {backend_key})"
                + note
                + self._limit_notes()
            )
        elsewhere = self._alias_elsewhere(arg, backend_key)
        if elsewhere:
            return elsewhere
        self.config.model = arg
        note = self._persist_settings(model=arg)
        return f"Model set to {arg} (raw, backend: {backend_key})" + note + self._limit_notes()

    @staticmethod
    def _alias_elsewhere(arg: str, backend_key: str) -> str | None:
        """Refuse a bare alias that belongs to a *different* backend.

        ``opus`` means nothing to Venice or OpenRouter's model list, but it is a
        real alias on both Anthropic tables -- so ``/model opus`` used to be
        written verbatim and 404 several seconds later on the next send. The
        user's intent is unambiguous here: they meant a model, not a raw id.
        Raw ids are still allowed (they are not aliases anywhere), which keeps
        ``/model anthropic/claude-opus-4.6`` working.
        """
        key = (arg or "").strip().lower()
        if not key or "/" in key or ":" in key or "." in key:
            return None
        owners = {
            name: table[key]
            for name, table in MODEL_ALIASES.items()
            if name != backend_key and key in (table or {})
        }
        if not owners:
            return None
        owner_list = ", ".join(f"{n} → {m}" for n, m in sorted(owners.items()))
        return (
            f"'{arg}' is an alias, not a model id — it is not defined for "
            f"'{backend_key}'.\n  Defined as: {owner_list}\n"
            f"Switch backend first (/backend <name>), or pass the full model id."
        )
    def _cmd_models(self, arg: str = "") -> str:
        backend_key = self.api.backend_name

        # The live catalogue is a capability, not a class: ``create_backend``
        # returns ``OpenAIBackend`` for the openrouter profile, so an
        # ``isinstance(..., OpenRouterBackend)`` check is *always* False.
        if getattr(self.api, "registry", None) is not None:
            reg = self.api.registry
            parts = arg.split(None, 1) if arg else []
            subcmd = parts[0].lower() if parts else ""
            subarg = parts[1].strip() if len(parts) > 1 else ""

            if subcmd == "refresh":
                return reg.refresh()

            if subcmd == "free":
                free = reg.free_models()
                if not free:
                    return "No free models found."
                lines = [f"Free models ({len(free)}):"]
                for m in free[:30]:
                    lines.append("  " + reg.format_model_line(m.id, m.id == self.config.model))
                if len(free) > 30:
                    lines.append(f"  ... and {len(free) - 30} more")
                return "\n".join(lines)

            if subcmd in ("cheap", "price", "cheapest"):
                cheap = reg.by_price(30)
                if not cheap:
                    return "No paid models found."
                lines = ["Cheapest models (by input price, $/M tokens):"]
                for m in cheap:
                    lines.append("  " + reg.format_model_line(m.id, m.id == self.config.model))
                return "\n".join(lines)

            if subcmd == "top":
                cat = subarg or "context"
                valid_cats = ["context", "output", "tools", "cheap", "new"]
                if cat not in valid_cats:
                    return f"Unknown category '{cat}'. Options: {', '.join(valid_cats)}"
                results = reg.top_by(cat, 15)
                if not results:
                    return f"No models found for category '{cat}'."
                lines = [f"Top models by '{cat}':"]
                for m in results:
                    lines.append("  " + reg.format_model_line(m.id, m.id == self.config.model))
                return "\n".join(lines)

            if subcmd and subcmd not in ("refresh", "free", "cheap", "cheapest", "price", "top"):
                results = reg.search(arg)
                if not results:
                    return f"No models matching '{arg}'."
                lines = [f"Models matching '{arg}' ({len(results)}):"]
                for m in results[:25]:
                    lines.append("  " + reg.format_model_line(m.id, m.id == self.config.model))
                if len(results) > 25:
                    lines.append(f"  ... and {len(results) - 25} more")
                return "\n".join(lines)

            aliases = MODEL_ALIASES.get(backend_key, {})
            if not aliases:
                return f"No model aliases defined for backend '{backend_key}'."
            lines = [f"Models for '{backend_key}' ({len(reg.models)} available):"]
            for short, full in aliases.items():
                is_active = full == self.config.model
                detail = reg.format_model_line(full, is_active)
                lines.append(f"  {short:12s} → {detail}")
            lines.append("")
            lines.append("  /models <query>    search all models")
            lines.append("  /models free       list free models")
            lines.append("  /models refresh    refresh model list from API")
            return "\n".join(lines)

        aliases = MODEL_ALIASES.get(backend_key, {})
        if not aliases:
            return f"No model aliases defined for backend '{backend_key}'."
        lines = [f"Available models for '{backend_key}':"]
        for short, full in aliases.items():
            marker = " ← active" if full == self.config.model else ""
            lines.append(f"  {short:12s} → {full}{marker}")
        return "\n".join(lines)

    def _model_arg_redirect(self, arg: str) -> str | None:
        """Repair ``/model <backend-or-package>`` mistakes.

        Backends, packages, and models are three namespaces whose members are
        easy to confuse — ``claude-code`` is a backend *and* a package but
        never a model; ``kimi`` is a package, a provider alias, *and* a model
        alias depending on backend. The old handler accepted any string,
        wrote it to ``config.model``, and let the provider produce a cryptic
        404 several seconds later.

        Returns ``None`` when ``arg`` is not a known non-model identifier, so
        genuinely raw model IDs still pass through untouched.
        """
        from .profiles import get_endpoint

        key = arg.strip().lower()

        backend_tokens = {
            "openrouter": "openrouter",
            "or": "openrouter",
            "google": "google",
            "gemini": "google",
            "bedrock": "bedrock",
            "aws": "bedrock",
            "anthropic-aws": "anthropic-aws",
            "anthropic_aws": "anthropic-aws",
            "claude-code": "claude-code",
            "claude_code": "claude-code",
            "cc": "claude-code",
            "compat": "compat",
            "openai-compat": "compat",
        }
        if key in backend_tokens:
            target = backend_tokens[key]
            if target == self.api.backend_name:
                return (
                    f"'{arg}' is the backend you are already on, not a model.\n"
                    f"Current model: {self.config.model}\n"
                    "Use /model <alias> (fable, opus, sonnet, haiku) or /model list."
                )
            result = self._cmd_backend(target)
            return (
                f"'{arg}' is a backend, not a model — switching backend instead.\n\n"
                f"{result}\n\n"
                "Set the tier separately with /model <alias>."
            )

        # Packages outrank endpoint names, deliberately: several names are both
        # (``venice``, ``openai``, ``google``), and ``/model venice`` has always
        # meant "the venice bundle", not "show me the venice endpoint".
        if key in self.config.packages:
            result = self._cmd_package(key)
            return f"'{arg}' is a package, not a model — activating it instead.\n\n{result}"

        if key in BACKEND_NAMES:
            if key == self.api.backend_name:
                return (
                    f"'{arg}' is the backend you are already on, not a model.\n"
                    f"Current model: {self.config.model}\n"
                    "Use /model <alias> (fable, opus, sonnet, haiku) or /model list."
                )
            return (
                f"'{arg}' is a backend, not a model — switching backend instead.\n\n"
                f"{self._cmd_backend(key)}"
            )

        endpoint = get_endpoint(key)
        if endpoint is not None and endpoint.name not in BACKEND_NAMES:
            # A legacy endpoint is still an endpoint, so the repair is one step
            # now that the endpoint *is* the backend: /backend <name>. The old
            # two-step ("/backend compat then /provider kimi") existed only
            # because provider and backend were separate namespaces.
            return (
                f"'{arg}' is an endpoint ({endpoint.label or endpoint.name}), not a model.\n"
                f"  /backend {endpoint.name}     switch to it\n"
                f"  or, in one step:       /package {key} (if defined)\n"
                f"Its default model is {endpoint.default_model}."
            )

        return None

    def _cmd_model_rank(self, arg: str = "") -> str:
        """``/model rank`` — measured price/perf/speed ranking, paid included.

        Reads the cached ranking by default. ``refresh`` re-probes, which is
        real API traffic against real money (~$0.03 for the default 12-model
        set). Sort keys: ``value``, ``speed``, ``price``; default capability.
        """
        import os

        from . import modelrank

        arg = (arg or "").strip().lower()
        parts = arg.split()
        verb = parts[0] if parts else ""

        if verb in ("refresh", "bench", "probe"):
            api_key = getattr(self.config, "openrouter_api_key", "") or os.environ.get(
                "OPENROUTER_API_KEY", ""
            )
            if not api_key:
                return "No OpenRouter API key. Set OPENROUTER_API_KEY or config openrouter_api_key."
            candidates = list(modelrank.DEFAULT_CANDIDATES)
            n_calls = len(candidates) * 8
            lines: list[str] = []
            models, summary = modelrank.rank_models(
                api_key, candidates, progress=lines.append
            )
            return (
                f"Probed {len(candidates)} models / {n_calls} calls.\n"
                + "\n".join(lines)
                + f"\n\n{summary}\n\n"
                + modelrank.format_table(models)
            )

        sort = verb if verb in ("value", "speed", "price", "capability") else "capability"
        models = modelrank.load()
        if not models:
            return (
                "No ranking cached yet. Run `/model rank refresh` to probe "
                f"{len(modelrank.DEFAULT_CANDIDATES)} models (~$0.03, real API calls)."
            )
        return modelrank.format_table(models, sort)

    def _cmd_model_info(self, model_id: str) -> str:
        """Full card for one model: pricing, context, modality, tool support."""
        model_id = model_id.strip()
        aliases = MODEL_ALIASES.get(self.api.backend_name, {})
        resolved = aliases.get(model_id, model_id)
        lines = [f"{resolved}"]
        if resolved != model_id:
            lines[0] += f"   (alias '{model_id}')"

        if getattr(self.api, "registry", None) is not None:
            reg = self.api.registry
            m = next((x for x in reg.models if x.id == resolved), None)
            if m is None:
                matches = reg.search(model_id)[:5]
                if matches:
                    return f"No exact model '{resolved}'. Closest:\n  " + "\n  ".join(x.id for x in matches)
                return f"No model matching '{model_id}'."
            lines.append(
                f"  context     {getattr(m, 'context_length', '?'):,}"
                if isinstance(getattr(m, "context_length", None), int)
                else "  context     ?"
            )
            out_cap = getattr(m, "max_completion_tokens", 0)
            if out_cap:
                lines.append(f"  max output  {out_cap:,}")
            price_in = getattr(m, "prompt_price", None)
            price_out = getattr(m, "completion_price", None)
            if price_in is not None:
                lines.append(f"  price       ${price_in * 1e6:.3f} in / ${(price_out or 0) * 1e6:.3f} out per Mtok")
            lines.append(f"  active      {'yes' if resolved == self.config.model else 'no'}")
            return "\n".join(lines)

        from .config import ANTHROPIC_AWS_PRICING

        pricing = ANTHROPIC_AWS_PRICING.get(resolved)
        if pricing:
            lines.append(f"  price       ${pricing['input']:g} in / ${pricing['output']:g} out per Mtok")
            lines.append(f"  cache       ${pricing['cache_read']:g} read / ${pricing['cache_write']:g} write per Mtok")
        lines.append(f"  backend     {self.api.backend_name}")
        lines.append(f"  active      {'yes' if resolved == self.config.model else 'no'}")
        return "\n".join(lines)

    def _cmd_backend(self, arg: str) -> str:
        arg = arg.strip()
        if arg.lower() in ("list", "ls"):
            return self._cmd_backends()
        if not arg:
            return f"Current backend: {self.api.backend_name}"

        # Legacy spellings, mapped once so old muscle memory keeps working.
        aliases = {
            "anthropic-aws": "anthropic",
            "claude-code": "anthropic",
            "claude": "anthropic",
            "cc": "anthropic",
            "compat": "venice",
            "bedrock": None,
        }
        if arg.lower() in aliases:
            target = aliases[arg.lower()]
            if target is None:
                return (
                    "The 'bedrock' backend has been removed.\n"
                    f"Available: {', '.join(BACKEND_NAMES)}"
                )
            if arg.lower() in ("anthropic-aws", "claude-code", "claude", "cc"):
                self.config.auth = "subscription" if arg.lower() in ("claude-code", "cc", "claude") else "api_key"
            arg = target

        old_backend = self.api.backend_name
        old_model = self.config.model
        old_aliases = MODEL_ALIASES.get(old_backend, {})
        current_alias = next((a for a, m in old_aliases.items() if m == old_model), None)
        old_api = self.api
        old_ctx = self.context_mgr
        self.config.backend = arg
        try:
            self.api = create_backend(self.config)
            self.context_mgr = ContextManager(self.config, self.api)
        except (ValueError, ImportError) as e:
            self.config.backend = old_backend
            self.config.model = old_model
            self.api = old_api
            self.context_mgr = old_ctx
            return f"Failed to switch backend: {e}"
        new_backend_key = self.api.backend_name
        new_aliases = MODEL_ALIASES.get(new_backend_key, {})
        if current_alias and current_alias in new_aliases:
            self.config.model = new_aliases[current_alias]
        elif new_aliases:
            _default_alias = (
                "sonnet"
                if new_backend_key in ("bedrock", "aws")
                else "elephant"
                if new_backend_key == "openrouter"
                else "sonnet"
            )
            self.config.model = new_aliases.get(_default_alias) or next(iter(new_aliases.values()))
        note = self._persist_settings(backend=self.config.backend, model=self.config.model)
        return (
            f"Backend switched to {new_backend_key}\nModel: {self.config.model}"
            + note
            + self._limit_notes()
        )

    def _cmd_backends(self, arg: str = "") -> str:
        """Backend list annotated with credential status.

        The answer to "why did that fail" should be visible before the call,
        not after it.
        """
        import os

        from .profiles import PROFILES

        lines = ["Backends:", ""]
        for name in BACKEND_NAMES:
            profile = PROFILES.get(name)
            if profile is None:
                continue
            marker = "→" if name == self.api.backend_name else " "
            if profile.env_var:
                keyed = bool(
                    (getattr(self.config, "compat_api_keys", None) or {}).get(name)
                    or os.environ.get(profile.env_var)
                    or getattr(self.config, f"{name}_api_key", "")
                )
                state = "✓" if keyed else "✗"
                cred = profile.env_var
            else:
                state = "✓"
                cred = "no key"
            lines.append(f"{marker} {state} {name:<12} {profile.label:<26} {cred}")
        lines.append("")
        lines.append("✓ credential found   ✗ not configured   → active")
        auth = getattr(self.api, "auth", "")
        if auth:
            lines.append(f"Credential mode: {auth}  (change with /auth)")
        lines.append("Switch with /backend <name>.")
        return "\n".join(lines)

    def _cmd_provider(self, arg: str) -> str:
        """``/provider`` — deprecated. One meaning: which backend endpoint.

        Historically three things: a Bedrock model-ID vendor prefix, a compat
        endpoint selector, and an Anthropic credential mode. Those are now a
        backend choice plus ``auth``, so the command forwards to ``/backend``.
        """
        arg = arg.strip()
        if not arg:
            return (
                f"Backends carry their own endpoint now; the active one is "
                f"'{self.api.backend_name}'.\n"
                f"  /backend list        all backends\n"
                f"  /backend <name>      switch\n"
                f"  /auth                credential mode (anthropic only)"
            )
        return self._cmd_backend(arg)

    def _cmd_route(self, arg: str) -> str:
        """``/route`` — deprecated; routing is a Bedrock concept.

        Geo/region rotation existed to spread Bedrock quota across AWS
        regions. With Bedrock gone there is no region axis to route over, and
        an aggregator's per-request routing preferences are a different
        feature entirely (``routing:`` on the openrouter profile).
        """
        return (
            "Routing/geo/region were Bedrock-specific and are gone with it.\n"
            "  /backend            switch endpoints\n"
            "  /auth               credential mode (anthropic: api_key | subscription)"
        )

    def _cmd_auth(self, arg: str) -> str:
        """``/auth`` — credential mode for the anthropic backend.

        ``api_key`` bills per token; ``subscription`` bills against a Claude
        Pro/Max usage window. Same wire format, same class, one field.
        """
        from .backends import AnthropicBackend

        modes = ("api_key", "subscription")
        if not isinstance(self.api, AnthropicBackend):
            return (
                f"Auth mode applies to the anthropic backend only; active backend is "
                f"'{self.api.backend_name}'.\n  /backend anthropic"
            )
        if not arg:
            return (
                f"Current auth: {self.api.auth}\n"
                f"Available: {', '.join(modes)}\n"
                f"  /auth api_key        metered, per-token\n"
                f"  /auth subscription   Claude Pro/Max usage window"
            )
        mode = arg.strip().lower()
        if mode not in modes:
            return f"Unknown auth mode '{arg}'. Available: {', '.join(modes)}"
        if mode == self.api.auth:
            return f"Already using auth mode '{mode}'."
        self.config.auth = mode
        try:
            self.api = create_backend(self.config)
            self.context_mgr = ContextManager(self.config, self.api)
        except (ValueError, ImportError) as e:
            self.config.auth = self.api.auth
            return f"Failed to switch auth mode: {e}"
        return f"Auth mode set to {mode}.\nModel: {self.config.model}"

    def _apply_package(self, pkg: Package) -> str:
        """Apply a Package's settings to the live config + backend.

        Packages used to disambiguate a three-field mess (backend + provider +
        geo/region). With one endpoint per backend they are a plain
        backend+model+tool_set bundle again.
        """
        lines: list[str] = [f"Package '{pkg.name}' applied:"]
        if pkg.backend and pkg.backend != self.api.backend_name:
            result = self._cmd_backend(pkg.backend)
            lines.append(f"  {result.splitlines()[0]}")
        if pkg.model:
            self.config.model = pkg.model
            lines.append(f"  model    → {pkg.model}")
        if pkg.tool_set:
            self.config.tool_set = pkg.tool_set
            self.config.apply_tool_set()
            lines.append(f"  tool_set → {pkg.tool_set}")
        if pkg.max_tokens:
            self.config.max_tokens = pkg.max_tokens
            # A package's explicit max_tokens is an operator choice, so it
            # becomes the new base rather than being clamped back to the old one.
            if (base := getattr(self, "_base_budget", None)) is not None:
                base["max_tokens"] = pkg.max_tokens
            lines.append(f"  max_tokens → {pkg.max_tokens}")
        self.active_package = pkg.name
        notes = self._apply_model_limits()
        lines.extend(f"  budget: {n}" for n in notes)
        return "\n".join(lines)

    def _cmd_package(self, arg: str) -> str:
        """Switch to a named package, list them, or show the active one."""
        arg = arg.strip()
        low = arg.lower()
        if low in ("list", "ls"):
            return self._cmd_packages()
        if low.startswith("show"):
            name = arg[4:].strip()
            if not name:
                return "Usage: /package show <name>"
            pkg = self.config.packages.get(name)
            if pkg is None:
                return f"Package '{name}' not found. Available: {', '.join(self.config.packages) or '(none)'}"
            return f"{name}: {pkg.summary()}"
        if not arg:
            if self.active_package:
                pkg = self.config.packages.get(self.active_package)
                summary = pkg.summary() if pkg else "(definition not found)"
                return f"Active package: {self.active_package} — {summary}"
            return "No package active.\nUse /package <name> to activate one.\nUse /packages to list available packages."

        name = arg.strip()
        pkg = self.config.packages.get(name)
        if pkg is None:
            available = ", ".join(self.config.packages) or "(none)"
            return f"Package '{name}' not found. Available: {available}"

        return self._apply_package(pkg)

    def _cmd_packages(self, arg: str = "") -> str:
        """List all defined packages."""
        pkgs = self.config.packages
        if not pkgs:
            return (
                "No packages defined.\n\n"
                "Add a 'packages:' section to ~/.ryu/config.yml or .ryu/config.yml:\n\n"
                "  packages:\n"
                "    prime:\n"
                "      backend: bedrock\n"
                "      model: opus\n"
                "      provider: anthropic\n"
                "      geo: us\n\n"
                "  default_package: prime"
            )
        lines = ["Packages:"]
        for name, pkg in pkgs.items():
            active = " ← active" if name == self.active_package else ""
            default = " [default]" if name == self.config.default_package else ""
            lines.append(f"  {name}{active}{default}")
            lines.append(f"    {pkg.summary()}")
        return "\n".join(lines)

    def _parse_project_tool_arg(self, tool_name: str, arg: str) -> dict[str, Any]:
        """Parse slash command args for /build, /test, /run, /lint into tool input."""
        raw = (arg or "").strip()
        if not raw:
            return {}
        try:
            tokens = shlex.split(raw)
        except ValueError:
            tokens = raw.split()

        inp: dict[str, Any] = {}
        rest: list[str] = []
        target = ""
        i = 0
        while i < len(tokens):
            tok = tokens[i]
            if tok in ("-t", "--target") and i + 1 < len(tokens) and not target:
                target = tokens[i + 1]
                i += 2
                continue
            if tok.startswith("--target=") and not target:
                target = tok.split("=", 1)[1]
                i += 1
                continue
            if tool_name == "lint" and tok == "--fix":
                inp["fix"] = True
                i += 1
                continue
            if tool_name == "test" and tok == "--raw":
                inp["verbose"] = True
                i += 1
                continue
            rest.append(tok)
            i += 1

        if not target and rest:
            get_subs = getattr(self.config, "get_subprojects", None)
            subs = get_subs(self.project_root) if callable(get_subs) else {}
            if subs:
                first_low = rest[0].lower().rstrip("/")
                for name, sub in subs.items():
                    if name.lower() == first_low or sub.path.lower().rstrip("/") == first_low:
                        target = name
                        rest = rest[1:]
                        break

        if target:
            inp["target"] = target
        if rest:
            joined = " ".join(shlex.quote(t) if " " in t else t for t in rest)
            if tool_name == "lint":
                inp["paths"] = joined
            else:
                inp["args"] = joined
        return inp

    def _run_project_slash(self, tool_name: str, arg: str) -> str:
        te = getattr(self, "tool_executor", None)
        if te is None:
            return f"Error: tool executor unavailable for /{tool_name}."
        inp = self._parse_project_tool_arg(tool_name, arg)
        if tool_name == "test":
            return te._exec_test(inp)
        if tool_name == "lint":
            return te._exec_lint(inp)
        return te._exec_project_cmd(tool_name, inp)

    def _cmd_build(self, arg: str = "") -> str:
        return self._run_project_slash("build", arg)

    def _cmd_test(self, arg: str = "") -> str:
        return self._run_project_slash("test", arg)

    def _cmd_run(self, arg: str = "") -> str:
        return self._run_project_slash("run", arg)

    def _cmd_lint(self, arg: str = "") -> str:
        return self._run_project_slash("lint", arg)

    def _cmd_project(self, arg: str = "") -> str:
        arg = arg.strip()
        root = self.project_root
        if arg.lower().startswith("type"):
            new_type = arg[4:].strip()
            from .config import PROJECT_TYPE_PRESETS

            if not new_type:
                return f"Project type: {self.config.project_type or '(not set)'}\nOptions: {', '.join(PROJECT_TYPE_PRESETS)}"
            if new_type not in PROJECT_TYPE_PRESETS:
                return f"Unknown type '{new_type}'. Options: {', '.join(PROJECT_TYPE_PRESETS)}"
            self.config.project_type = new_type
            if hasattr(self.config, "explicit"):
                self.config.explicit.add("project_type")
            cmds = self._effective_project_commands(root)
            return (
                f"Project type set to '{new_type}'.\n"
                f"  build {cmds['build']}\n  test  {cmds['test']}\n  run   {cmds['run']}\n  lint  {cmds['lint']}"
            )
        cfg = self.config
        cmds = self._effective_project_commands(root)
        explicit_set: set[str] = getattr(cfg, "explicit", set()) or set()
        type_src = ""
        if cfg.project_type:
            type_src = " [config]" if "project_type" in explicit_set else " [auto]"
        lines = ["Project config (.ryu/config.yml):"]
        lines.append(f"  name:  {cfg.project_name or '(not set)'}")
        lines.append(f"  type:  {(cfg.project_type or '(not set)')}{type_src}")
        lines.append("")
        lines.append("Commands (effective):")
        for cmd_name in ("build", "run", "test", "lint"):
            val = cmds.get(cmd_name, "")
            source = ""
            explicit = getattr(cfg, f"{cmd_name}_command", "")
            if explicit:
                source = " [config]"
            elif cfg.project_type and val:
                tag = "auto" if "project_type" not in explicit_set else "preset"
                source = f" [{tag}:{cfg.project_type}]"
            lines.append(f"  {cmd_name:<6} {val or '(not set)'}{source}")

        get_subs = getattr(cfg, "get_subprojects", None)
        subs = get_subs(root) if callable(get_subs) else {}
        if subs:
            lines.append("")
            lines.append("Subprojects (pass target=<name> or /test <name>):")
            for name, sub in sorted(subs.items()):
                stype = sub.effective_type(root) or "unknown"
                scmds = sub.get_effective_commands(root)
                active = ", ".join(f"{k}={v}" for k, v in scmds.items() if k != "lint_fix" and v)
                src = "auto" if sub.auto_detected else "config"
                lines.append(f"  {name:<14} {sub.path}/  ({stype}, {src})" + (f"  {active}" if active else ""))

        lines.append("")
        lines.append("Available project types:")
        from .config import PROJECT_TYPE_PRESETS

        for pt in PROJECT_TYPE_PRESETS:
            lines.append(f"  {pt}")
        lines.append("")
        lines.append("Set in .ryu/config.yml:  project_type, project_name, subprojects,")
        lines.append("  build_command, run_command, test_command, lint_command")
        return "\n".join(lines)

    def _toolstats(self, sub: str, rest: str) -> str:
        """Tool-selection telemetry over the audit log.

        Defaults to a 7-day window. All-time is reachable but must be asked
        for by name: the log spans a harness that changed underneath it, and
        a lifetime average once justified re-fixing an already-solved problem.
        """
        from .toolstats import toolstats_report

        days: int | None = 7
        origin: str | None = None
        if sub == "all":
            days = None
        elif sub in ("live", "test"):
            origin = sub
        elif sub == "days":
            try:
                days = int((rest or "7").strip())
            except ValueError:
                return f"Not a number: {rest!r}. Usage: /stats tools days <n>"
            if days <= 0:
                return "Window must be at least 1 day (or use /stats tools all)."
        elif sub:
            return (
                f"Unknown window {sub!r}.\n"
                "Usage: /stats tools [days N | all | live | test]"
            )

        log_path = self.config.data_root / "audit.log"
        try:
            return toolstats_report(log_path, days=days, origin=origin)
        except Exception as exc:
            return f"Could not read tool stats: {exc}"

    def _effectiveness(self, rest: str = "") -> str:
        """``/stats effectiveness [days N | all]`` — score the harness itself.

        The companion to ``/stats tools``. That instrument asks what the model
        chose; this one asks whether the choice was cheap and whether the work
        landed, as a single number that can be diffed against a baseline.

        Windows here too. ``live`` is the default origin, for the same reason
        toolstats reports it separately: the audit log commingles real sessions
        with test fixtures, and a rate that includes fixtures is not a
        measurement of the model.
        """
        from .effectiveness import collect, render

        token = (rest or "").strip().lower()
        days: int | None = 7
        if token in ("all", "all-time"):
            days = None
        elif token.startswith("days"):
            raw = token.removeprefix("days").strip()
            if not raw:
                return "Usage: /stats effectiveness [days N | all]"
            try:
                days = int(raw)
            except ValueError:
                return f"Not a number: {raw!r}. Usage: /stats effectiveness days <n>"
            if days <= 0:
                return "Window must be at least 1 day (or use /stats effectiveness all)."
        elif token:
            return f"Unknown window {token!r}.\nUsage: /stats effectiveness [days N | all]"
        try:
            return render(
                collect(
                    audit_path=self.config.data_root / "audit.log",
                    trace_dir=self.config.data_root / "trace",
                    days=days,
                )
            )
        except Exception as exc:  # noqa: BLE001 - a report must not break a turn
            return f"Could not measure effectiveness: {exc}"

    def _context_usage(self) -> ContextUsage:
        """Canonical context-usage snapshot for every reporting surface.

        Routes through the ContextManager so the counter and the denominator
        are identical to the ones eviction budgets against. No caller recomputes
        ``used`` or ``avail`` locally -- that is exactly what let the status tail
        and ``/status`` disagree about the same conversation.
        """
        try:
            return self.context_mgr.context_usage(self.messages)
        except Exception:
            # Partial/headless construction (or a stub with no ContextManager):
            # fall back to a locally-counted snapshot. Same denominator via
            # ContextUsage.from_config, so the figure stays consistent with the
            # canonical path; only the counter degrades, and it is labelled.
            log.debug("context_mgr unavailable; estimating usage locally", exc_info=True)
            used = self.api.count_tokens_estimate(self.messages)
            return ContextUsage.from_config(self.config, used, "est")

    def _cmd_status(self, arg: str = "") -> str:
        usage = self._context_usage()
        self.context_mgr.index_turns(self.messages)
        n_turns = len(self.context_mgr.turns)
        n_evicted = sum(1 for t in self.context_mgr.turns if t.evicted)
        lines = [
            f"backend: {self.api.backend_name}",
            f"model:   {self.config.model}",
        ]
        profile = getattr(self.api, "profile", None)
        if profile is not None:
            lines.append(f"endpoint: {profile.base_url}")
        auth = getattr(self.api, "auth", "")
        if auth:
            lines.append(f"auth:    {auth}")
        lines.extend(
            [
                f"context: {usage.short()}",
                f"turns:   {n_turns} ({n_evicted} evicted)",
                f"cost:    ${self.session_cost:.4f}",
                f"mode:    {self.get_system_mode_display()}",
            ]
        )
        limit = getattr(self, "_limit", None)
        if limit is not None:
            lines.extend(_budget_report(self.config, limit))
        if self.active_package:
            lines.append(f"package: {self.active_package}")
        te = self.tool_executor
        total = te._session_tool_total
        errors = te._session_tool_errors
        if total > 0:
            error_rate = errors / total * 100
            lines.append(f"tools:   {total} calls, {errors} errors ({error_rate:.1f}% error rate)")
            top_tools = sorted(te._session_tool_counts.items(), key=lambda x: x[1], reverse=True)[:3]
            if top_tools:
                top_str = ", ".join(f"{n}({c})" for n, c in top_tools)
                lines.append(f"top3:    {top_str}")
        return "\n".join(lines)

    def _cmd_free(self, arg: str, progress_callback=None) -> str:
        """``/free`` — the single namespace for zero/near-zero-cost access.

        Absorbs what used to be three overlapping surfaces: ``/free`` (ranked
        table), ``/freebie`` (session/blacklist status) and ``/models
        free|cheap`` (catalogue filters). One namespace, verb subcommands.
        """
        from . import commands as cmdreg

        cmd = cmdreg.require("free")
        sub, rest = cmdreg.resolve_sub(cmd, arg)

        if sub == "refresh":
            return self._cmd_free_refresh(rest, progress_callback=progress_callback)
        if sub == "status":
            return self._cmd_freebie("")
        if sub == "reset":
            return self._cmd_freebie("reset")
        if sub == "use":
            return self._cmd_free_use(rest)
        if sub == "cheap":
            return self._cmd_free_cheap(rest)
        if sub == "auto":
            return self._cmd_free_auto(rest)

        arg_stripped = (rest or arg).strip()
        try:
            store = self._freebie_store()
        except ImportError as exc:
            return f"freebie package unavailable: {exc}"
        if store.is_empty():
            return (
                "No free model rankings found.\n"
                "Run /free refresh to fetch and benchmark free models.\n"
                "(/free cheap works without a refresh — it reads live catalogue pricing.)"
            )
        active = getattr(self.config, "model", "")
        limit = int(arg_stripped) if arg_stripped.isdigit() else 30
        table = store.format_table(limit=limit, active_model=active)
        return table + "\n\n  /free use <rank|id>   switch to one    /free auto on   enable failover"

    def _cmd_free_use(self, arg: str) -> str:
        """Switch to a ranked free model by rank number or exact id."""
        arg = arg.strip()
        if not arg:
            return "Usage: /free use <rank|model-id>   (see /free for the table)"
        try:
            store = self._freebie_store()
        except ImportError as exc:
            return f"freebie package unavailable: {exc}"
        ranked = store.get_ranked()
        if not ranked:
            return "No ranked free models. Run /free refresh first."

        target = None
        if arg.isdigit():
            idx = int(arg) - 1
            if not 0 <= idx < len(ranked):
                return f"Rank {arg} out of range (1..{len(ranked)})."
            target = ranked[idx]
        else:
            target = next((m for m in ranked if m.id == arg), None)
            if target is None:
                partial = [m for m in ranked if arg.lower() in m.id.lower()]
                if len(partial) == 1:
                    target = partial[0]
                elif partial:
                    return "Ambiguous — matches:\n  " + "\n  ".join(m.id for m in partial[:8])
                else:
                    return f"No ranked free model matching '{arg}'."

        if self.api.backend_name != "openrouter":
            return (
                f"Free models are served via OpenRouter, but the active backend is "
                f"{self.api.backend_name}.\nRun /backend openrouter first."
            )
        self.config.model = target.id
        return (
            f"Model set to {target.id}"
            + self._limit_notes()
            + "\n"
            f"  composite {target.composite_score:.1f}  "
            f"(quality {target.quality_score:.1f} / throughput {target.throughput_score:.1f} / "
            f"availability {target.availability_score:.1f})\n"
            "  cost: $0.00 per Mtok"
        )

    def _cmd_free_cheap(self, arg: str) -> str:
        """Near-free *paid* models, ranked by input price.

        The honest framing free-tier tables miss: a model at $0.03/Mtok with
        real availability beats a $0 model that 429s every third call. This
        lists that band so the tradeoff is visible in one place.
        """
        if getattr(self.api, "registry", None) is None:
            # No live catalogue on this backend, so fall back to the MEASURED
            # ranking rather than a hand-maintained price table. The old path
            # printed 16 vendor rows at prices nobody re-verified; the numbers
            # here at least come from a real probe and carry an age.
            from . import modelrank

            cheap = modelrank.cheapest(15)
            if not cheap:
                return (
                    "No cheap-model data yet — the live catalogue lives behind "
                    "the openrouter backend.\n"
                    "  /backend openrouter    then  /free cheap\n"
                    "  /model rank refresh    measure the default set (real API spend)"
                )
            rows = ["Cheapest tool-capable models ($/Mtok in/out, measured):", ""]
            for m in cheap:
                rows.append(f"  {m.id:<40} {m.price_in:g}/{m.price_out:g}")
            rows.append("")
            rows.append("Switch with /backend openrouter, then /model <id>.")
            return "\n".join(rows)

        limit = int(arg.strip()) if arg.strip().isdigit() else 30
        reg = self.api.registry
        cheap = reg.by_price(limit)
        if not cheap:
            return "No paid models found in the catalogue. Try /model refresh."
        lines = [f"Cheapest {len(cheap)} models by input price ($/Mtok):"]
        for m in cheap:
            lines.append("  " + reg.format_model_line(m.id, m.id == self.config.model))
        lines.append("")
        lines.append("  /free list   truly-free ranked models    /free auto on   failover")
        return "\n".join(lines)

    def _cmd_free_auto(self, arg: str) -> str:
        """Toggle FreebieClient failover across the ranked free models.

        With failover on, a 429 / 5xx / empty completion walks down the
        ranking instead of failing the turn. That is the difference between a
        free-tier overnight drive finishing and dying at 3am.

        This is wired into the send path (``Ryu._send_message``): the flag is
        read on every request, not merely stored.
        """
        arg = arg.strip().lower()
        current = bool(getattr(self.config, "free_auto_failover", False))
        if not arg:
            state = "on" if current else "off"
            active = self._free_failover_available()
            lines = [
                f"Free-model auto-failover: {state}",
                "  on  — 429/5xx/empty responses walk down the /free ranking",
                "  off — errors surface immediately",
                "Set with /free auto on|off",
            ]
            if current and not active:
                lines.append("")
                lines.append("  ⚠ ON but INACTIVE — failover will not run until:")
                for reason in self._free_failover_blockers():
                    lines.append(f"      - {reason}")
            elif active:
                lines.append("  ✓ active — the send path will fail over on transient errors")
                if self._freebie_store().is_stale():
                    lines.append("  ⚠ rankings are stale — /free refresh (retired models are skipped, but slowly)")
            return "\n".join(lines)
        if arg in ("on", "true", "yes", "enable"):
            self.config.free_auto_failover = True
            out = (
                "Free-model auto-failover enabled. Failed models are "
                "session-blacklisted; /free reset clears the blacklist."
            )
            blockers = self._free_failover_blockers()
            if blockers:
                out += "\n\n  ⚠ Inactive until:" + "".join(f"\n      - {r}" for r in blockers)
            return out
        if arg in ("off", "false", "no", "disable"):
            self.config.free_auto_failover = False
            return "Free-model auto-failover disabled."
        return "Usage: /free auto [on|off]"

    def _free_failover_blockers(self) -> list[str]:
        """Human-readable reasons the failover cannot run right now.

        Turns a silent dead flag into an actionable list -- the failure mode
        this whole path exists to eliminate.
        """
        blockers: list[str] = []
        if not self._openrouter_key():
            blockers.append("no OpenRouter API key (set openrouter_api_key or $OPENROUTER_API_KEY)")
        try:
            if self._freebie_store().is_empty():
                blockers.append("no ranked free models (run /free refresh)")
        except Exception as exc:  # noqa: BLE001
            blockers.append(f"free-model store unavailable: {exc}")
        return blockers

    def _cmd_free_refresh(self, arg: str, progress_callback=None) -> str:
        """Fetch + benchmark + rank all free OpenRouter models.

        Usage:
            /free refresh        Full benchmark run (cache valid models, skip blacklisted)
            /free refresh force  Clear blacklist and re-probe all models

        Args:
            arg: Sub-argument after 'refresh' (e.g. 'force')
            progress_callback: Optional callback fn(msg: str) for live progress updates
        """
        try:
            from .freebie import refresh_free_models
        except ImportError as exc:
            return f"freebie package unavailable: {exc}"

        # Identity is the profile name, not the class. ``OpenRouterBackend`` is
        # a deprecated alias that ``create_backend`` never constructs — the old
        # ``isinstance`` guard reported "wrong backend" *after* a successful
        # ``/backend openrouter``, dead-ending the command it told you to run.
        if self.api.backend_name != "openrouter":
            return "freebie requires the openrouter backend (switch with /backend openrouter)."

        api_key = self.config.openrouter_api_key
        if not api_key:
            import os

            api_key = os.environ.get("OPENROUTER_API_KEY", "")
        if not api_key:
            return "No OpenRouter API key found. Set openrouter_api_key in ~/.ryu/config.yml."

        arg_lower = arg.strip().lower()
        force_reprobe_all = arg_lower in ("force", "all", "reprobe")
        messages: list[str] = []

        def _progress(msg: str) -> None:
            messages.append(msg)
            if progress_callback:
                progress_callback(msg)
            else:
                print(f"[freebie] {msg}")

        store = self._freebie_store()
        ranked, summary = refresh_free_models(
            api_key,
            store=store,
            progress=_progress,
            skip_probe=False,
            force_reprobe_all=force_reprobe_all,
        )
        if not ranked:
            return f"Refresh failed: {summary}"
        return f"{summary}\n" + store.format_table(limit=20, active_model=getattr(self.config, "model", ""))

    def _cmd_freebie(self, arg: str) -> str:
        """Show FreebieClient session status (and clear its blacklist).

        Reads and mutates the SAME store the failover send path uses, so
        ``/free reset`` actually clears the blacklist the waterfall obeys and
        ``/free status`` reports the blacklist it has accumulated — rather
        than a fresh store that has never seen a failure.
        """
        try:
            store = self._freebie_store()
        except ImportError as exc:
            return f"freebie package unavailable: {exc}"

        sub = arg.strip().lower()

        if sub == "reset":
            store.clear_session_failures()
            return "Session blacklist cleared."

        ranked = store.get_ranked()
        failed = store.session_failures
        lines = [
            f"freebie status: {len(ranked)} models available, "
            f"{len(store.get_all_ranked()) - len(ranked)} session-blacklisted",
        ]
        flag = bool(getattr(self.config, "free_auto_failover", False))
        active = self._free_failover_available()
        lines.append(f"  failover: {'ON' if flag else 'off'} ({'active' if active else 'inactive'})")
        if flag and not active:
            for reason in self._free_failover_blockers():
                lines.append(f"      - {reason}")
        if failed:
            lines.append("  Blacklisted this session: " + ", ".join(sorted(failed)))
        if ranked:
            top = ranked[0]
            lines.append(
                f"  Best available: {top.id}  "
                f"(score {top.composite_score:.1f}: "
                f"qual={top.quality_score:.1f} tput={top.throughput_score:.1f} "
                f"avail={top.availability_score:.1f})"
            )
        if store.is_stale():
            lines.append("  ⚠ Rankings are stale — run /free refresh to update.")
        lines.append("  /free reset    clear session blacklist")
        return "\n".join(lines)

    @staticmethod
    def _cmd_help(arg: str = "") -> str:
        """``/help`` — grouped overview; ``/help <command>`` for full detail.

        Rendered from the command registry, so it can no longer drift out of
        sync with what actually dispatches (the previous hand-written string
        documented ``/free-refresh``, which was never routed).
        """
        from . import commands as cmdreg

        return cmdreg.help_text(arg)

    def _cmd_context(self, arg: str) -> str:
        """``/context`` — one namespace for everything that shapes the window.

        Previously ``/context`` reported, ``/clear`` wiped, and compaction /
        eviction were reachable only as *tools* the model could call but the
        user could not. Same operations, one surface, both callers.
        """
        from . import commands as cmdreg

        cmd = cmdreg.require("context")
        sub, rest = cmdreg.resolve_sub(cmd, arg)

        if sub == "clear":
            return self._cmd_clear()
        if sub == "budget":
            return self._cmd_context_budget()
        if sub == "evict":
            strategy = (rest or "auto").strip().lower()
            valid = ("auto", "aggressive", "ultra")
            if strategy not in valid:
                return f"Unknown strategy '{strategy}'. Valid: {', '.join(valid)}"
            targets = {"auto": 0.40, "aggressive": 0.30, "ultra": 0.20}
            before = self._context_usage()
            self.messages, freed = self.context_mgr.evict_auto_target(self.messages, target_pct=targets[strategy])
            after = self._context_usage()
            return (
                f"Evicted with strategy '{strategy}': {before.used:,} → {after.used:,} tokens "
                f"(freed ~{freed:,}). Context now {after.short()}."
            )
        if sub == "compact":
            before = self._context_usage()
            summary = self._crashover_summary("manual_compact")
            if not summary:
                return "Compaction failed: the summary call returned nothing. History unchanged."
            self._apply_compaction_snapshot(summary)
            return f"Compacted: {before.used:,} -> {self._context_usage().used:,} tokens."
        return self.context_mgr.get_context_report(self.messages)

    def _cmd_context_budget(self) -> str:
        """Token budget and cache posture — the numbers that decide cost."""
        cfg = self.config
        usage = self._context_usage()
        pct = usage.pct
        bar_width = 32
        filled = int(bar_width * min(pct, 100) / 100)
        bar = "█" * filled + "░" * (bar_width - filled)
        counter_label = "exact" if usage.counter == "exact" else "est."
        lines = [
            "Context budget",
            f"  [{bar}] {pct:.1f}%",
            f"  used              {usage.used:,} ({counter_label})",
            f"  usable window     {usage.usable:,}",
            f"  reserved output   {usage.reserved:,}",
            f"  hard limit        {usage.window:,}",
            f"  compaction budget {usage.compaction:,}",
            *_budget_report(cfg, getattr(self, "_limit", None)),
            "",
            "Prompt cache",
            f"  enabled           {'yes' if cfg.prompt_cache else 'no'}",
        ]
        if cfg.prompt_cache:
            lines.append("  breakpoints       system prefix, tool schema, moving tail")
            lines.append("  effect            repeat prefixes bill at ~10% of input rate")
        else:
            lines.append("  warning           caching off — every turn rebills the full prefix")
        headroom = usage.usable - usage.used
        if headroom > 0:
            lines.append("")
            trigger = int(usage.usable * self.context_mgr.pressure_at)
            lines.append(f"Headroom: ~{headroom:,} tokens; auto-compaction fires at ~{trigger:,} used.")
        else:
            lines.append("")
            lines.append("OVER BUDGET — run /context evict aggressive.")
        return "\n".join(lines)

    def _cmd_think(self, arg: str) -> str:
        """``/think`` — reasoning effort, normalised across providers.

        Every vendor spells this differently (Anthropic extended-thinking
        ``budget_tokens``, OpenAI-style ``reasoning_effort`` enums, Google
        thinking budgets). Exposing five vendor knobs to the user would be a
        leak; one ordinal scale with a documented mapping is not.
        """
        from .config import THINK_BUDGETS, THINK_LEVELS

        arg = arg.strip().lower()
        current = self.config.reasoning_effort or "(provider default)"

        if not arg:
            lines = [
                f"Reasoning effort: {current}",
                "",
                "Levels (approx. thinking-token budget):",
            ]
            for lvl in THINK_LEVELS:
                mark = "→" if lvl == self.config.reasoning_effort else " "
                budget = THINK_BUDGETS[lvl]
                desc = "disabled" if budget == 0 else f"~{budget:,} tokens"
                lines.append(f" {mark} {lvl:<8} {desc}")
            lines.append("")
            lines.append(f"Mapping for backend '{self.api.backend_name}':")
            # ``backend_name`` is "anthropic" for BOTH credential modes; the
            # old ("anthropic-aws", "claude-code") test never matched, so the
            # most important backend reported "not supported". Ask the backend
            # whether it implements the knob instead of guessing from a name.
            supports = getattr(self.api, "supports_thinking", None)
            if callable(supports) and supports():
                lines.append("  → extended thinking `budget_tokens` (applied on send)")
            elif self.api.backend_name in ("openrouter", "compat"):
                lines.append("  → `reasoning_effort` enum")
            elif self.api.backend_name == "google":
                lines.append("  → thinking budget")
            else:
                lines.append("  → not supported; setting is recorded but inert")
            lines.append("")
            lines.append("Set with /think <level>, or /think <n> for an explicit budget.")
            return "\n".join(lines)

        if arg.isdigit():
            budget = int(arg)
            level = min(THINK_LEVELS, key=lambda lv: abs(THINK_BUDGETS[lv] - budget))
            self.config.reasoning_effort = level
            self.config.thinking_budget_tokens = budget
            return f"Thinking budget set to {budget:,} tokens (nearest level '{level}' for enum-only providers)."

        if arg not in THINK_LEVELS:
            return f"Unknown level '{arg}'. Valid: {', '.join(THINK_LEVELS)}, or a token count."
        self.config.reasoning_effort = arg
        self.config.thinking_budget_tokens = THINK_BUDGETS[arg]
        if arg == "off":
            return "Reasoning disabled — responses will not use extended thinking."
        return (
            f"Reasoning effort set to '{arg}' "
            f"(~{THINK_BUDGETS[arg]:,} thinking tokens).\n"
            "Higher effort costs output tokens and latency; it is rarely worth "
            "it for mechanical edits, usually worth it for planning turns."
        )

    def _cmd_cost(self, arg: str) -> str:
        """``/cost`` — spend accounting, burn rate, and the cheaper alternative.

        ``/status`` showed one aggregate dollar figure with no denominator.
        This breaks it into per-turn burn and names what switching would save,
        because "is this worth Opus" is the question people actually have.
        """
        arg = arg.strip().lower()

        if arg == "reset":
            old = self.session_cost
            self.session_cost = 0.0
            return f"Cost counter reset (was ${old:.4f})."

        turns = sum(1 for m in self.messages if m.get("role") == "assistant")
        usage = self._context_usage()
        tokens = usage.used

        if arg == "rate":
            return self._cmd_cost_rate(tokens)

        lines = [
            "Session cost",
            f"  total          ${self.session_cost:.4f}",
            f"  assistant turns {turns}",
        ]
        if turns:
            lines.append(f"  per turn       ${self.session_cost / turns:.4f}")
        lines.append(f"  context now    {tokens:,} tokens ({usage.pct:.1f}% of {usage.usable:,} usable)")
        lines.append(f"  model          {self.config.model} ({self.api.backend_name})")
        lines.append("")
        lines.append(self._cmd_cost_rate(tokens))
        return "\n".join(lines)

    def _cmd_cost_rate(self, tokens: int) -> str:
        """Marginal cost of the current model vs. cheaper tool-capable options."""
        from . import modelrank
        from .config import ANTHROPIC_AWS_PRICING

        pricing = ANTHROPIC_AWS_PRICING.get(self.config.model)
        lines = ["Rate comparison (input $/Mtok, tool-capable only):"]
        if pricing:
            cur_in = pricing["input"]
            lines.append(f"  current  {self.config.model:<36} {cur_in:>8.2f}")
            # Measured prices, not a curated table: ``cheapest`` drops models
            # with no price rather than reporting them as free.
            cheaper = [m for m in modelrank.cheapest(20) if m.price_in < cur_in][:4]
            for m in cheaper:
                saving = f"{cur_in / m.price_in:.0f}x"
                lines.append(f"  {m.id:<36} {m.price_in:>8.2f}   {saving} cheaper")
            if cheaper:
                lines.append("")
                lines.append(
                    "  A cheaper model is not a free lunch: weaker models emit more "
                    "malformed tool calls, which costs retries. Measure with "
                    "/status (tool error rate) before committing."
                )
            elif not modelrank.load():
                lines.append("")
                lines.append("  No measured prices yet — /model rank refresh to probe.")
        else:
            # 4 of 5 backends have no entry in ANTHROPIC_AWS_PRICING, so this
            # branch is the COMMON path, not the edge case: the shipped default
            # (venice) landed here and printed "No pricing table for ." because
            # config.model is resolved from the profile at backend construction.
            # modelrank measures the same figure, so ask it rather than
            # maintaining a second price table.
            # ``profile`` lives on the concrete backends, not on the Backend
            # ABC, so a third-party or test backend may not have one.
            profile = getattr(self.api, "profile", None)
            model_id = self.config.model or getattr(profile, "default_model", "")
            measured = modelrank.price_index().get(model_id)
            if measured is not None and measured.price_in > 0:
                cur_in = measured.price_in
                lines.append(f"  current  {model_id:<36} {cur_in:>8.2f}")
                cheaper = [m for m in modelrank.cheapest(20) if m.price_in < cur_in][:4]
                for m in cheaper:
                    lines.append(f"  {m.id:<36} {m.price_in:>8.2f}   {cur_in / m.price_in:.0f}x cheaper")
            else:
                lines.append(f"  No measured price for {model_id or '(unknown model)'}.")
                lines.append("  Prices come from a real probe: /model rank refresh.")
                lines.append("  /free cheap ranks the live catalogue by price (openrouter).")
        return "\n".join(lines)

    def _cmd_credits(self, arg: str) -> str:
        """``/credits`` — remaining balance on providers you hold keys for.

        Bare ``/credits`` queries every provider with a known endpoint;
        ``/credits <name>`` queries just that one (``all`` = bare).
        Key lookup follows the backend order (compat_api_keys map → provider
        env var), and missing keys / auth failures / network errors are
        reported as text rather than raised, so the command stays safe to
        run (and test) offline.
        """
        arg = arg.strip().lower()
        if arg == "all":
            arg = ""
        if arg and arg not in _CREDIT_ENDPOINTS:
            known = ", ".join(sorted(_CREDIT_ENDPOINTS))
            return f"No credits endpoint for '{arg}'. Known: {known}."
        names = [arg] if arg else sorted(_CREDIT_ENDPOINTS)
        blocks: list[str] = []
        for name in names:
            spec = _CREDIT_ENDPOINTS[name]
            key = self._credits_key(name)
            if not key:
                blocks.append(
                    f"{spec['label']}\n  no key found — set ${spec['env']} "
                    "or compat_api_keys in ~/.ryu/config.yml"
                )
                continue
            try:
                resp = httpx.get(
                    spec["url"],
                    headers={"Authorization": f"Bearer {key}"},
                    timeout=10.0,
                )
                if resp.status_code == 401:
                    blocks.append(f"{spec['label']}\n  authentication failed — key rejected (401)")
                    continue
                resp.raise_for_status()
                blocks.append(spec["fmt"](resp.json()))
            except Exception as exc:  # network/shape errors are reported, not raised
                blocks.append(f"{spec['label']}\n  query failed: {exc.__class__.__name__}")
        return "\n\n".join(blocks)

    def _credits_key(self, name: str) -> str:
        """Resolve a provider key with the backend lookup order: config map → env.

        Mirrors :meth:`CompatBackend._find_key` — the per-provider config
        map is checked under both the provider name and its env-var name,
        then the dedicated config field, then the environment.
        """
        import os

        spec = _CREDIT_ENDPOINTS[name]
        keys = getattr(self.config, "compat_api_keys", None) or {}
        if isinstance(keys, dict):
            for candidate in (name, spec.get("env", "")):
                val = keys.get(candidate)
                if val:
                    return str(val)
        if name == "openrouter":
            direct = getattr(self.config, "openrouter_api_key", "")
            if direct:
                return str(direct)
        env = spec.get("env", "")
        return os.environ.get(env, "") if env else ""

    def _cmd_trace(self, arg: str) -> str:
        """``/trace`` — see exactly what went over the wire.

        A self-modifying harness that edits its own prompt assembly needs a
        way to prove what changed on the wire, or every regression becomes a
        vibes argument. This records request envelopes into a bounded ring
        buffer: model, system-prompt hash, cache-breakpoint positions, tool
        schema size, token usage, and latency.
        """
        parts = arg.strip().split(None, 1)
        sub = parts[0].lower() if parts else ""
        rest = parts[1].strip() if len(parts) > 1 else ""

        buf = getattr(self, "_trace_buffer", None)
        if buf is None:
            from collections import deque

            buf = self._trace_buffer = deque[Any](maxlen=64)
        enabled = bool(getattr(self, "_trace_enabled", False))

        if sub in ("on", "enable"):
            self._trace_enabled = True
            self._install_trace_hook()
            return (
                "Tracing enabled — recording the last 64 backend calls.\n"
                "  /trace last [n]     print recent envelopes\n"
                "  /trace dump <path>  write JSONL for offline diffing\n"
                "  /trace off          stop recording"
            )
        if sub in ("off", "disable"):
            self._trace_enabled = False
            return f"Tracing disabled ({len(buf)} record(s) retained; /trace last to read)."
        if sub == "dump":
            if not rest:
                return "Usage: /trace dump <path>"
            path = Path(rest).expanduser()
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("w") as fh:
                    for rec in buf:
                        fh.write(json.dumps(rec) + "\n")
            except OSError as e:
                return f"Failed to write {path}: {e}"
            return f"Wrote {len(buf)} trace record(s) to {path}"
        if sub == "events":
            n = int(rest) if rest.isdigit() else 30
            tracer = getattr(self, "tracer", None)
            if tracer is None:
                return "Session tracer unavailable."
            return tracer.format_trace(limit=max(1, min(n, 500)))
        if sub in ("last", "show", ""):
            if not buf:
                state = "enabled" if enabled else "disabled"
                return f"No trace records (tracing is {state}).\nRun /trace on, then take a turn."
            n = int(rest) if rest.isdigit() else 3
            recs = list(buf)[-n:]
            lines = [f"Last {len(recs)} of {len(buf)} traced call(s):", ""]
            for rec in recs:
                lines.append(f"  {rec.get('ts', '?')}  {rec.get('model', '?')}")
                lines.append(f"    latency      {rec.get('latency_ms', '?')} ms")
                lines.append(
                    f"    tokens       in {rec.get('input_tokens', '?')} / out {rec.get('output_tokens', '?')}"
                )
                lines.append(f"    cache        read {rec.get('cache_read', 0)} / write {rec.get('cache_write', 0)}")
                lines.append(f"    system hash  {rec.get('system_hash', '?')}")
                lines.append(f"    tools sent   {rec.get('tool_count', '?')}")
                lines.append("")
            return "\n".join(lines).rstrip()
        return "Usage: /trace [on | off | last [n] | events [n] | dump <path>]"

    def _install_trace_hook(self) -> None:
        """Wrap ``api.send_message`` once to record call envelopes.

        Deliberately a wrapper rather than instrumentation inside every
        backend: backends are the thing most likely to be edited by the agent
        itself, and a hook that lives outside them keeps observability from
        being a casualty of self-modification. Idempotent, and it re-wraps
        automatically when the backend object is swapped by /backend.
        """
        import hashlib
        import time as _time

        api = self.api
        if getattr(api, "_ryu_traced", False):
            return
        original = api.send_message
        ryu = self

        def traced(messages, system=None, tools_override=None):
            started = _time.perf_counter()
            error = None
            resp = None
            try:
                resp = original(messages, system=system, tools_override=tools_override)
                return resp
            except Exception as e:
                error = f"{type(e).__name__}: {e}"
                raise
            finally:
                if getattr(ryu, "_trace_enabled", False):
                    usage = (resp or {}).get("usage", {}) if isinstance(resp, dict) else {}
                    cost = (resp or {}).get("cost", {}) if isinstance(resp, dict) else {}
                    sys_text = system if isinstance(system, str) else json.dumps(system, default=str)
                    tools = tools_override if tools_override is not None else (ryu.config.tools or [])
                    ryu._trace_buffer.append(
                        {
                            "ts": datetime.now().strftime("%H:%M:%S"),
                            "model": ryu.config.model,
                            "backend": api.backend_name,
                            "latency_ms": int((_time.perf_counter() - started) * 1000),
                            "input_tokens": usage.get("input_tokens"),
                            "output_tokens": usage.get("output_tokens"),
                            "cache_read": (
                                usage.get("cache_read_input_tokens")
                                or usage.get("cache_read_tokens")
                                or cost.get("cache_read", 0)
                                or 0
                            ),
                            "cache_write": (
                                usage.get("cache_creation_input_tokens")
                                or usage.get("cache_write_tokens")
                                or cost.get("cache_write", 0)
                                or 0
                            ),
                            "system_hash": hashlib.sha256((sys_text or "").encode()).hexdigest()[:12],
                            "system_chars": len(sys_text or ""),
                            "tool_count": len(tools),
                            "message_count": len(messages),
                            "error": error,
                        }
                    )

        api.send_message = traced
        api._ryu_traced = True

    def _cmd_agents(self, arg: str) -> str:
        """``/agents`` — observability for subagents and drive units.

        Agents were creatable by the model but invisible to the human, which
        is the wrong asymmetry for anything running unattended.
        """
        from . import commands as cmdreg

        cmd = cmdreg.require("agents")
        sub, rest = cmdreg.resolve_sub(cmd, arg)
        orch = getattr(self, "orchestrator", None)
        if orch is None:
            return "Agent orchestrator unavailable."

        if sub == "show":
            if not rest:
                return "Usage: /agents show <id>"
            try:
                return orch.get_transcript(rest)
            except Exception as e:
                return f"Could not read agent '{rest}': {e}"

        if sub == "drives":
            return orch._t_drive_status({})

        try:
            agents = orch.snapshot()
        except Exception as e:
            return f"Could not list agents: {e}"
        if not agents:
            return "No subagents. The model creates them with agent_create and runs them with agent_dispatch."
        lines = [
            "Subagents:",
            "",
            f"  {'id':<10} {'tier':<8} {'status':<10} {'depth':<6} {'iters':<6} name",
        ]
        for a in agents:
            tier = "leader" if a.get("leader") else "worker"
            lines.append(
                f"  {str(a.get('id', '?')):<10} {tier:<8} "
                f"{str(a.get('status', '?')):<10} {str(a.get('depth', 0)):<6} "
                f"{str(a.get('iterations', 0)):<6} {a.get('name', '')}"
            )
        lines.append("")
        lines.append("  /agents show <id>   full transcript    /agents drives   background units")
        return "\n".join(lines)

    def _cmd_open(self, arg: str = "") -> str:
        """``/open <path|name>`` — open a project here, stay on the current one."""
        target = (arg or "").strip()
        if not target:
            return (
                f"Usage: /open <path|name>\n"
                f"Unknown names are created under {self.workspace_root()}."
            )
        ok, detail = self.open_project_any(target)
        return detail if ok else f"Error: {detail}"

    def _cmd_close(self, arg: str = "") -> str:
        """``/close [project]`` — close a project, back to the orchestrator."""
        ok, detail = self.close_project(arg)
        return detail if ok else f"Error: {detail}"

    def _cmd_goto(self, arg: str = "") -> str:
        """``/goto <path|name>`` — switch this terminal there, creating if needed."""
        target = (arg or "").strip()
        if not target:
            return (
                f"Usage: /goto <path|name>\n"
                f"Unknown names are created under {self.workspace_root()}."
            )
        ok, detail = self.goto_project(target)
        return detail if ok else f"Error: {detail}"

    def _cmd_start(self, arg: str = "") -> str:
        """``/start <path|name> [goal]`` — go there, put it to work, keep tabs.

        Core performs the navigation, the task and the watch. Running the turn
        itself belongs to the caller: the TUI owns the in-flight-turn machinery
        and intercepts this verb to drive it (see ``_handle_start_command``).
        """
        words = (arg or "").strip().split(None, 1)
        if not words:
            return (
                f"Usage: /start <path|name> [goal]\n"
                f"Unknown names are created under {self.workspace_root()}."
            )
        target = words[0]
        goal = words[1].strip() if len(words) > 1 else ""
        ok, detail = self.start_project(target, goal)
        if not ok:
            return f"Error: {detail}"
        if goal:
            return detail + "\nSend the goal as your next message to set it going."
        return detail

    def _cmd_projects(self, arg: str = "") -> str:
        """``/projects`` — the human-facing half of the fleet surface.

        The model reaches siblings through the ``projects`` tool; this is the
        same four operations reachable by hand, so the human and the model see
        one fleet rather than two.
        """
        from . import commands as cmdreg
        from . import projects as proj

        cmd = cmdreg.require("projects")
        sub, rest = cmdreg.resolve_sub(cmd, arg)

        # ── projects open in THIS process ───────────────────────────────
        # These four verbs are what make one terminal enough: a project can be
        # opened, switched to, and handed work without spawning a peer process.
        if sub in ("local", "here", "open"):
            if sub == "open":
                if not rest:
                    return "Usage: /projects open <path|name>"
                ok, detail = self.open_project(rest)
                return detail if ok else f"Error: {detail}"
            entries = self.local_projects()
            if not entries:
                return "No projects open in this process."
            lines = [f"Projects open here ({len(entries)}):"]
            for entry in entries:
                mark = "▸" if entry["active"] else " "
                extra = f"  [{entry['sessions']} session(s)]" if entry["sessions"] > 1 else ""
                lines.append(f" {mark} {entry['name']}{extra}  session {entry['session']}  {entry['path']}")
            lines.append("")
            lines.append("Switch with `/projects go <name>`, or enter a row in the pane.")
            return "\n".join(lines)

        if sub in ("go", "switch", "use"):
            if not rest:
                return "Usage: /projects go <name|path>"
            ok, detail = self.switch_project(rest)
            return detail if ok else f"Error: {detail}"

        if sub in ("task", "give"):
            words = rest.split(None, 1)
            if len(words) < 2:
                return "Usage: /projects task <project> <title>"
            ok, detail = self.give_task(words[0], words[1].strip())
            return detail if ok else f"Error: {detail}"

        if sub == "show":
            if not rest:
                return "Usage: /projects show <name>"
            path = self.resolve_project_path(rest)
            if path is not None and any(e["path"] == path for e in self.local_projects()):
                sess = next(
                    (s for s in self.sessions.ordered() if str(self._session_root(s)) == path), None
                )
                if sess is not None:
                    return "\n".join(
                        [
                            f"Project: {Path(path).name}  (open here, session {sess.id})",
                            f"  path:     {path}",
                            f"  messages: {len(sess.messages)}",
                            f"  active:   {'yes' if sess.id == self.sessions.active_id else 'no'}",
                        ]
                    )
            insts = [i for i in proj.discover() if i.path == rest or i.name.lower() == rest.lower()]
            if not insts:
                return f"No project matching {rest!r}. `/projects` lists the fleet."
            return proj.project_report(insts)

        if sub == "transcript":
            words = rest.split(None, 1)
            if not words:
                return "Usage: /projects transcript <name> [n]"
            limit = 40
            if len(words) > 1 and words[1].strip().isdigit():
                limit = max(1, int(words[1].strip()))
            local_view = self.local_transcript(words[0], limit=limit)
            if local_view is not None:
                return local_view
            reply = proj.fetch_transcript(words[0], limit=limit)
            if not reply.get("ok"):
                return f"Error: {reply.get('error', 'transcript unavailable')}"
            return str(reply.get("transcript") or "(empty)")

        if sub == "dispatch":
            words = rest.split(None, 1)
            if len(words) < 2:
                return "Usage: /projects dispatch <name[,name]> <prompt>"
            targets = [t.strip() for t in words[0].split(",") if t.strip()]
            prompt = words[1].strip()
            if not targets or not prompt:
                return "Usage: /projects dispatch <name[,name]> <prompt>"
            # One dispatch path for the human and the model: in-process
            # projects first, then sibling terminals, with reports routed back.
            return self.tool_executor._exec_projects({"action": "dispatch", "projects": targets, "prompt": prompt})

        # ── durable coordination: the per-project fleet ledger ──────────
        ledger = self.tool_executor.fleet

        if sub in ("history", "log"):
            return ledger.summary()

        if sub in ("queue", "queued") and rest:
            words = rest.split(None, 1)
            if len(words) < 2:
                return "Usage: /projects queue <name> <prompt>"
            ledger.queue(words[0].strip(), words[1].strip())
            return f"Queued for {words[0].strip()}: {words[1].strip()}"

        if sub in ("pending", "queued"):
            items = ledger.pending(rest.strip() or None)
            if not items:
                return "Nothing queued."
            return "\n".join(
                f"  ⏳ {i.target} — {i.prompt}" + (f"  ({i.attempts} attempts)" if i.attempts else "")
                for i in items
            )

        if sub in ("deliver", "flush"):
            delivered = ledger.deliver()
            if not delivered:
                return "Nothing queued to deliver."
            lines = [f"Delivered {sum(1 for r in delivered if r.get('ok'))}/{len(delivered)}:"]
            for r in delivered:
                mark = "✓" if r.get("ok") else "✗"
                why = "" if r.get("ok") else f" — {r.get('error') or 'failed'}"
                lines.append(f"  {mark} {r.get('target')}{why}")
            return "\n".join(lines)

        if sub in ("mark", "done"):
            index = None
            if rest.strip():
                if not rest.strip().isdigit():
                    return "Usage: /projects mark [index]  (index counts back from the newest, 1 = most recent)"
                index = int(rest.strip())
            if index is None:
                # No index: close the newest open dispatch.
                index = 1
            marked = ledger.mark_done(index)
            return f"Marked {marked} dispatch(es) done." if marked else "Nothing matched to mark."

        if sub == "drop" and rest:
            dropped = ledger.drop(rest.strip())
            return f"Dropped {dropped} queued item(s) for {rest.strip()}."

        if sub == "forward":
            words = rest.split()
            if len(words) < 2:
                return "Usage: /projects forward <name|path> <host> [user]"
            from . import remote as rem

            name, host = words[0], words[1]
            user = words[2] if len(words) > 2 else ""
            insts = [i for i in proj.discover() if i.path == name or i.name.lower() == name.lower()]
            path = insts[0].path if insts else name
            if not Path(path).is_absolute():
                return (
                    f"No project matching {name!r}. Run `/projects` for the fleet, or pass "
                    "the absolute project path."
                )
            return rem.forward_hint(path, peer_host=host, peer_user=user)

        return proj.project_report()

    def _cmd_stats(self, arg: str = "") -> str:
        """``/stats`` — session aggregates, or tool-selection telemetry.

        Two surfaces, one namespace: the trace aggregates (latency, tokens,
        cache, tool mix) and the audit-log instrument (bypass, composition,
        regret). Both used to answer to `/stats`; the trace definition was
        declared last and silently shadowed the audit one, so the instrument
        was documented but unreachable.
        """
        words = arg.split()
        head = words[0].lower() if words else ""
        rest = " ".join(words[1:])
        if head == "tools":
            sub, trest = (rest.split(None, 1) + [""])[:2] if rest else ("", "")
            return self._toolstats(sub.lower(), trest.strip())
        if head in ("effectiveness", "eff"):
            return self._effectiveness(rest)
        if head in ("days", "all", "all-time", "live", "test"):
            return self._toolstats("all" if head == "all-time" else head, rest)

        tracer = getattr(self, "tracer", None)
        if tracer is None:
            return "Session tracer unavailable."
        return tracer.format_stats()

    def _cmd_templates(self, arg: str) -> str:
        """``/templates`` — list templated agents."""
        from .agent_templates import format_template_table

        return format_template_table()

    def execute_workflow(self, name: str) -> tuple[Path, Any]:
        """Resolve, load, run and record a workflow; return ``(path, report)``.

        The one implementation behind both ``/orchestrate run`` and the TUI's
        run worker. Keeping it here rather than in either caller means the
        ledger is written exactly once per run, whichever surface started it —
        so ``history`` does not depend on how a workflow was launched.

        Raises :class:`ryu_ai.workflow.WorkflowError` for anything the user can
        fix (missing file, malformed plan); the caller renders that.
        """
        from . import workflow as wf

        path = wf.resolve_workflow_file(self.config.data_root, name)
        plan = wf.load_workflow(path, cwd=self.project_root)
        report = wf.run_plan(plan)
        # Ledger writes are best-effort: an unwritable .ryu/ must not turn a
        # run that actually happened into one that reports failure.
        try:
            ledger = self.tool_executor.fleet
        except Exception:
            ledger = None
        if ledger is not None:
            wf.record_dispatches(plan, report, ledger)
        return path, report

    def _cmd_orchestrate(self, arg: str = "") -> str:
        """``/orchestrate [message]`` — switch to the orchestrator's own project.

        The TUI intercepts this to also send *message* as a turn; headless,
        the switch happens and the message is run by the caller's next send.
        """
        ok, message, _sess = self.enter_orchestration_space()
        if not ok:
            return f"Error: {message}"
        text = (arg or "").strip()
        return f"{message}\nSend your message to the orchestrator: {text}" if text else message

    def _cmd_dispatch(self, arg: str, progress_callback=None) -> str:
        """``/dispatch <template> <task>`` — one-shot templated agent run."""
        from .agent_templates import format_template_table, get_template

        arg = arg.strip()
        if not arg:
            return "Usage: /dispatch <template> <task>\n\n" + format_template_table()
        parts = arg.split(None, 1)
        template = parts[0]
        task = parts[1].strip() if len(parts) > 1 else ""
        if get_template(template) is None:
            return f"Unknown template '{template}'.\n\n" + format_template_table()
        if not task:
            return f"Usage: /dispatch {template} <task>"
        orch = getattr(self, "orchestrator", None)
        if orch is None:
            return "Agent orchestrator unavailable."
        if progress_callback:
            progress_callback(f"dispatching templated agent '{template}'…")
        return orch.handle_tool("agent_create", {"template": template, "task": task}, caller_id=None)

    def _cmd_ensemble(self, arg: str, progress_callback=None) -> str:
        """``/ensemble`` — fan one prompt across N models, compare answers.

        The cheap epistemics play: three independent cheap models agreeing is
        usually stronger evidence than one expensive model asserting, and the
        disagreements are exactly where you should look. Runs tool-free, so it
        is side-effect free by construction.
        """
        import concurrent.futures as cf

        arg = arg.strip()
        models: list[str] = []
        if arg.startswith("--models"):
            rest = arg[len("--models") :].strip()
            spec, _, arg = rest.partition(" ")
            models = [m.strip() for m in spec.split(",") if m.strip()]
            arg = arg.strip()

        if not arg:
            return (
                "Usage: /ensemble [--models a,b,c] <prompt>\n"
                "Defaults to the `ensemble:` config key, else the top 3 ranked free models."
            )

        if not models:
            models = list(getattr(self.config, "ensemble", []) or [])
        if not models:
            try:
                store = self._freebie_store()
                models = [m.id for m in store.get_ranked()[:3]]
            except Exception:
                models = []
        if not models:
            return (
                "No ensemble models configured and no free rankings available.\n"
                "Set `ensemble: [a, b, c]` in ~/.ryu/config.yml, pass --models, "
                "or run /free refresh."
            )

        messages = [{"role": "user", "content": [{"type": "text", "text": arg}]}]
        import copy

        # Captured here, on the calling thread: pool workers start with an
        # empty contextvars context, so reading self.config inside them would
        # resolve the active project's config, not this bound turn's.
        base_cfg = self.config
        tracer = self._tracer_or_none()

        def _ask(model: str) -> tuple[str, str, float]:
            try:
                cfg = copy.copy(base_cfg)
                cfg.model = model
                backend = create_backend(cfg)
                resp = traced_send(
                    tracer, "compare", backend.send_message, messages, system=None, tools_override=[], config=cfg
                )
                text = "".join(b.get("text", "") for b in resp.get("content", []) if b.get("type") == "text").strip()
                spend = float((resp.get("cost") or {}).get("total_cost", 0.0) or 0.0)
                return model, text or "(empty response)", spend
            except Exception as e:
                return model, f"(failed: {type(e).__name__}: {e})", 0.0

        if progress_callback:
            progress_callback(f"Querying {len(models)} models in parallel…")

        results: list[tuple[str, str]] = []
        spent = 0.0
        with cf.ThreadPoolExecutor(max_workers=min(len(models), 6)) as pool:
            futures = [pool.submit(contextvars.copy_context().run, _ask, m) for m in models]
            for fut in futures:
                model, text, cost = fut.result()
                results.append((model, text))
                spent += cost
                if progress_callback:
                    progress_callback(f"  {model} responded ({len(text)} chars)")

        lines = [f"Ensemble over {len(results)} model(s):", ""]
        for model, text in results:
            lines.append(f"── {model} " + "─" * max(0, 60 - len(model)))
            lines.append(text[:2000] + ("…" if len(text) > 2000 else ""))
            lines.append("")
        ok = [t for _, t in results if not t.startswith("(fail")]
        if len(ok) > 1:
            lengths = [len(t) for t in ok]
            spread = max(lengths) - min(lengths)
            lines.append(
                f"Signal: {len(ok)}/{len(results)} answered; response-length spread "
                f"{spread} chars. Wide spread usually means the question was "
                f"underspecified, not that one model is wrong."
            )
        # Costs are summed in the calling thread, not incremented inside the
        # workers: a bare `+=` on session_cost from six threads is a lost-update
        # race, and this fan-out is the one path that spends six times at once.
        if spent:
            self._add_session_cost(spent)
            lines.append(f"Spend: ${spent:.4f} across {len(results)} model(s).")
        return "\n".join(lines).rstrip()

    def _cmd_init(self, arg: str = "", progress_callback=None) -> str:
        """``/init [--analyze] [--force] [--no-tasks] [focus text]`` — scan the repo,
        write a project-specific system prompt, seed config + evidenced tasks.
        ``--analyze`` adds a structural codebase inspection to the scan."""
        from . import project_init as pi

        flags = {"--force", "-f", "--no-tasks", "--analyze", "--analyse", "-a"}
        tokens = arg.split()
        force = "--force" in tokens or "-f" in tokens
        no_tasks = "--no-tasks" in tokens
        analyze = bool({"--analyze", "--analyse", "-a"} & set(tokens))
        focus = " ".join(t for t in tokens if t not in flags)
        data_root = self.config.data_root
        prompt_path = data_root / "system_prompt.txt"
        if prompt_path.exists() and not force:
            return (
                f"{prompt_path} already exists — /init would overwrite it.\n"
                "Run `/init --force` to regenerate, or `/reset` first for a clean slate."
            )

        def _p(msg: str) -> None:
            if progress_callback:
                progress_callback(msg)

        _p("Scanning project…")
        scan = pi.scan_project(self.project_root)
        report = ["/init" + (" --analyze" if analyze else ""), "", scan.summary(), ""]
        if analyze:
            _p("Inspecting codebase…")
            scan.analysis = pi.analyze_codebase(scan)
            report.append(f"✓ Codebase analysis: {len(scan.analysis):,} chars fed to the prompt generator")

        _p("Generating system prompt…")
        data, err = None, ""
        try:
            resp = traced_send(
                self._tracer_or_none(),
                "init",
                self.api.send_message,
                [{"role": "user", "content": [{"type": "text", "text": pi.build_init_prompt(scan, focus)}]}],
                system="You configure AI coding agents. Output only the requested JSON.",
                tools_override=[],
                config=self.config,
            )
            text = "".join(b.get("text", "") for b in resp.get("content", []) if b.get("type") == "text")
            data = pi.parse_init_response(text)
            if data is None:
                err = "model reply was not valid JSON"
        except Exception as e:
            err = str(e)

        if data is None:
            data = {"domain": scan.project_type or "software", "system_prompt": pi.fallback_prompt(scan), "tasks": []}
            report.append(f"⚠ Model call failed ({err}) — wrote a deterministic fallback prompt.")

        data_root.mkdir(parents=True, exist_ok=True)
        prompt_path.write_text(str(data["system_prompt"]).strip() + "\n")
        domain = str(data.get("domain") or scan.project_type or "project").strip()
        (data_root / "system_mode.txt").write_text(f"project:{domain}")
        self.system_mode = "code"
        self._system_prompt_cache = None
        self._system_prompt_mtime = 0.0
        report.append(f"✓ System prompt → {prompt_path}  (domain: {domain})")

        # Seed project config without clobbering anything the user wrote.
        cfg_path = data_root / "config.yml"
        existing = cfg_path.read_text() if cfg_path.exists() else ""
        additions = []
        if "project_name:" not in existing:
            additions.append(f"project_name: {scan.name}")
            self.config.project_name = scan.name
        if scan.project_type and "project_type:" not in existing:
            additions.append(f"project_type: {scan.project_type}")
            self.config.project_type = scan.project_type
        if additions:
            header = "" if existing else "# Project-level ryu config (overrides ~/.ryu/config.yml)\n"
            sep = "" if not existing or existing.endswith("\n") else "\n"
            cfg_path.write_text(existing + sep + header + "\n".join(additions) + "\n")
            report.append(f"✓ Config → {cfg_path}: " + ", ".join(additions))

        if not no_tasks and data.get("tasks"):
            tm = self.tool_executor.task_mgr
            created = []
            for t in data["tasks"]:
                pr = str(t.get("priority", "medium")).lower()
                tid, _ = tm.create_task(
                    str(t["title"])[:80],
                    str(t.get("description", "")),
                    priority=pr if pr in ("high", "medium", "low") else "medium",
                )
                created.append(f"  {tid}: {str(t['title'])[:80]}")
            report.append(f"✓ {len(created)} task(s) created:")
            report += created
        elif not no_tasks:
            report.append("· Nothing evident to do — no tasks created.")

        report += [
            "",
            "Review/edit .ryu/system_prompt.txt; it is layered onto the global prompt as its "
            "## Project section, and tool-use rules are appended automatically.",
        ]
        return "\n".join(report)

    def _cmd_reset(self, arg: str = "") -> str:
        """``/reset [confirm] [--no-logs] [--no-config] [--no-backup]`` — wipe ryu's
        project state (logs and config included unless excluded). Dry-run
        unless ``confirm`` is given."""
        from . import project_init as pi

        tokens = arg.lower().split()
        keep_logs = "--no-logs" in tokens
        keep_config = "--no-config" in tokens
        backup = "--no-backup" not in tokens
        data_root = self.config.data_root
        paths = pi.reset_plan(data_root, keep_logs=keep_logs, keep_config=keep_config)
        if not paths:
            return f"Nothing to reset in {data_root}."

        listing = pi.describe_plan(paths)
        if "confirm" not in tokens and "--yes" not in tokens and "-y" not in tokens:
            return "\n".join(
                [f"/reset would delete from {data_root}:", *listing, "",
                 "Kept: " + ", ".join(pi.kept_items(keep_logs, keep_config)),
                 f"Backup: {'tar.gz in .ryu/backups/' if backup else 'NONE (--no-backup)'}",
                 "", "Run `/reset confirm` to proceed."]
            )

        archive = pi.backup_and_delete(data_root, paths, backup=backup)

        # The tracer holds an open handle under trace/; re-point it at a fresh dir.
        if not keep_logs and getattr(self, "tracer", None) is not None:
            try:
                self.tracer = type(self.tracer)(data_root / "trace")
            except Exception:
                pass

        # Drop in-memory state so nothing stale gets written back.
        self.messages = []
        self._active_conversation_id = None
        # Rebuild the *project* tier only. The global store is untouched by
        # /reset — wiping cross-project knowledge because one project was reset
        # would be a surprise with no undo elsewhere.
        self.memory = MemoryHub(MemoryStore(data_root), getattr(self, "_global_memory", None))
        self.metadata = MetadataStore(self.project_root)
        self.__dict__.pop("_metadata_snapshot", None)
        self._system_prompt_cache = None
        self._system_prompt_mtime = 0.0
        self.system_mode = "code"
        orch = getattr(self, "orchestrator", None)
        if orch is not None:
            try:
                orch.advisories.clear()
            except Exception:
                pass
        self.config.ensure_dirs()

        lines = ["Reset complete. Deleted:", *listing]
        if archive:
            lines.append(f"Backup: {archive}")
        lines.append("Run /init to bootstrap a fresh project prompt.")
        return "\n".join(lines)

    def _cmd_clear(self, arg: str = "") -> str:
        """Wipe conversation history while keeping config/backend intact."""
        count = len(self.messages)
        self.messages = []
        return f"Context cleared ({count} messages removed). Ready for a fresh conversation."

    def _terminal_approver(self, request) -> str:
        """stdin/stdout approval prompt for gated mode in the plain CLI repl.

        The TUI overrides ``tool_executor.permissions.approver`` with a modal
        version; this is the fallback for `ryu-cli` interactive sessions.
        """
        print(f"\n⚠ Permission request — {request.tool} ({request.capability})")
        print(f"  {request.summary}")
        try:
            answer = input(f"  [y]es once / [s]ession (allow '{request.session_grant}') / [N]o: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            return "deny"
        if answer in ("y", "yes"):
            return "allow"
        if answer in ("s", "session"):
            return "allow_session"
        return "deny"

    def _cmd_sandbox(self, arg: str) -> str:
        """Show or change the execution sandbox mode.

        Usage:
            /sandbox                 show mode + policy
            /sandbox off|jail|docker set the mode
        """
        from .sandbox import SANDBOX_MODES, SandboxPolicy

        sb = self.tool_executor.sandbox
        mode = arg.strip().lower()
        if not mode:
            return sb.describe()
        if mode not in SANDBOX_MODES:
            return f"Unknown mode '{arg}'. Valid: {', '.join(SANDBOX_MODES)}"
        self.config.sandbox_mode = mode
        self.tool_executor.sandbox = SandboxPolicy.from_config(self.config)
        extra = "  (no confinement — classic behavior)" if mode == "off" else ""
        return f"Sandbox mode set to: {mode}{extra}"

    def _cmd_toolset(self, arg: str) -> str:
        """Show or switch the active tool set.

        Usage:
            /toolset                 show active set + all available
            /toolset list            same
            /toolset show [name]     list the members of a set
            /toolset <name>          switch to a set
        """
        from . import toolsets

        cfg = self.config
        custom = cfg.tool_sets or {}
        parts = arg.strip().split(None, 1)
        verb = parts[0].lower() if parts else ""
        rest = parts[1].strip() if len(parts) > 1 else ""

        registry = cfg.all_tools or cfg.tools

        if not verb or verb in ("list", "ls"):
            active = toolsets.canonical(cfg.tool_set)
            lines = [
                f"Active tool set: {active}  ({len(cfg.tools)}/{len(registry)} tools)",
                "",
            ]
            for name in toolsets.known_sets(custom):
                n, saved = toolsets.size_of(name, registry, custom)
                mark = "→" if name == active else " "
                desc = toolsets.DESCRIPTIONS.get(name, "user-defined set")
                lines.append(f" {mark} {name:<14} {n:>3}  -{saved:>2}%  {desc}")
            lines += [
                "",
                "Switch with /toolset <name>; inspect with /toolset show <name>.",
                "List composable groups with /toolset groups.",
            ]
            if cfg.tool_set_warnings:
                lines += [""] + [f"⚠ {w}" for w in cfg.tool_set_warnings]
            return "\n".join(lines)

        if verb in ("groups", "group"):
            return toolsets.describe_groups(registry)

        if verb == "show":
            return toolsets.describe(rest or cfg.tool_set, registry, custom)

        name = toolsets.canonical(verb)
        if toolsets._resolve_named(name, {t.get("name") for t in (cfg.all_tools or cfg.tools)}, custom) is None:
            known = ", ".join(toolsets.known_sets(custom))
            return f"Unknown tool set '{verb}'. Known: {known}"

        before = len(cfg.tools)
        warnings = cfg.apply_tool_set(name)
        saved = toolsets._pct_saved(cfg.tools, registry)
        self.tool_executor._rebuild_tool_def_index()
        after = len(cfg.tools)
        out = [
            f"Tool set: {name}  ({after} tools, was {before}; -{saved}% schema)",
            f"  {toolsets.DESCRIPTIONS.get(name, 'user-defined set')}",
        ]
        if warnings:
            out += [f"⚠ {w}" for w in warnings]
        return "\n".join(out)

    def _cmd_permissions(self, arg: str) -> str:
        """Show or change the tool permission mode / grants.

        Usage:
            /permissions                     show mode + grants
            /permissions mode <yolo|gated|plan>
            /permissions allow <tool-or-command>
            /permissions revoke <grant>
            /permissions persist
        """
        from .permissions import MODES

        pm = self.tool_executor.permissions
        parts = arg.strip().split(None, 1)
        verb = parts[0].lower() if parts else ""
        rest = parts[1].strip() if len(parts) > 1 else ""
        if not verb:
            return pm.describe()
        if verb == "mode":
            mode = rest.lower()
            if mode not in MODES:
                return f"Unknown mode '{rest}'. Valid: {', '.join(MODES)}"
            pm.mode = mode
            self.config.permission_mode = mode
            extra = ""
            if mode == "yolo":
                extra = "  (full permissive — no prompts, classic behavior)"
            return f"Permission mode set to: {mode}{extra}"
        if verb == "allow":
            if not rest:
                return "Usage: /permissions allow <tool-name or command-prefix>"
            return pm.add_grant(rest)
        if verb == "revoke":
            if rest in pm.session_grants:
                pm.session_grants.discard(rest)
                return f"Session grant revoked: {rest}"
            if rest in pm.allow_tools or rest in pm.allow_commands:
                pm.allow_tools.discard(rest)
                pm.allow_commands = [c for c in pm.allow_commands if c != rest]
                pm.persist()
                return f"Persistent grant revoked: {rest}"
            return f"No grant named '{rest}'."
        if verb == "persist":
            return pm.persist()
        return f"Unknown subcommand '{verb}'. See /help permissions."

    def _cmd_danger(self, arg: str) -> str:
        """Show or change the dangerous command policy.

        Usage:
            /danger              show current mode + patterns
            /danger allow        allow all commands (no warnings)
            /danger warn         warn but execute (default)
            /danger block        block dangerous commands entirely
        """
        from .config import DANGEROUS_COMMAND_PATTERNS

        valid_modes = ("allow", "warn", "block")
        arg = arg.strip().lower()
        if arg in valid_modes:
            self.config.dangerous_commands = arg
            return f"Dangerous command policy set to: {arg}"
        if arg:
            return f"Unknown mode '{arg}'. Valid: {', '.join(valid_modes)}"
        mode = self.config.dangerous_commands
        mode_desc = {
            "allow": "execute everything without warning",
            "warn": "print a warning but still execute",
            "block": "refuse to execute matching commands",
        }
        lines = [
            f"Dangerous command policy: {mode}  ({mode_desc.get(mode, mode)})",
            "",
            "Available modes:",
            "  allow  — execute everything without warning",
            "  warn   — print a warning but still execute (default)",
            "  block  — refuse to execute matching commands",
            "",
            "Patterns that trigger the guard:",
        ]
        for pat in DANGEROUS_COMMAND_PATTERNS:
            lines.append(f"  {pat}")
        lines.append("")
        lines.append("Change with:  /danger allow|warn|block")
        return "\n".join(lines)

    def _cmd_memory(self, arg: str) -> str:
        """/memory [list [query] | get key | set key=data | pin/unpin key | delete key | clear]"""
        parts = arg.strip().split(None, 1)
        sub = parts[0].lower() if parts else "list"
        rest = parts[1].strip() if len(parts) > 1 else ""

        if sub in ("", "list", "ls", "search", "find"):
            return self.memory.index(rest or None)
        if sub == "get":
            if not rest:
                return "Usage: /memory get <key>"
            return self.memory.get(rest)
        if sub in ("pin", "unpin"):
            if not rest:
                return f"Usage: /memory {sub} <key>"
            return self.memory.pin(rest, pinned=(sub == "pin"))
        if sub in ("delete", "rm", "del"):
            if not rest:
                return "Usage: /memory delete <key>"
            return self.memory.delete(rest)
        if sub == "clear":
            return self.memory.clear()
        if sub == "set":
            if "=" in rest:
                k, _, v = rest.partition("=")
                key, data = k.strip(), v.strip()
            else:
                kv = rest.split(None, 1)
                if len(kv) < 2:
                    return "Usage: /memory set key=data"
                key, data = kv[0], kv[1]
            if not key or not data:
                return "Usage: /memory set key=data"
            return self.memory.set(key, data)
        return f"Unknown /memory sub-command '{sub}'. Use: list, get, set, pin, unpin, delete, clear"

    def _cmd_update(self, arg: str = "", progress_callback=None) -> str:
        """``/update [check]`` — upgrade ryu the way it was installed."""
        from .updater import update

        return update(arg, progress=progress_callback)

    def _cmd_reload(self, arg: str = "") -> str:
        """Reinstall ryu from source then exec-replace the current process."""
        repo_dir = Path(__file__).parent.parent.resolve()
        pip = subprocess.run(
            [sys.executable, "-m", "pip", "install", "-e", "."],
            cwd=repo_dir,
            capture_output=True,
            text=True,
            timeout=120,
        )
        if pip.returncode != 0:
            return f"pip install failed — aborting reload:\n{pip.stderr.strip()}"
        return ControlResult("__RELOAD__", ToolAction.RELOAD)

    def repl(self) -> None:
        while True:
            try:
                line = input(" >>  ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break

            if not line:
                continue

            if line.startswith("/"):
                result = self.handle_slash_command(line)
                if result is not None:
                    print(result)
                    continue

            if line.startswith("! "):
                cmd = line[len("! ") :]
                try:
                    proc = _run_group(cmd, timeout=120)
                    out = (proc.stdout or "") + (proc.stderr or "")
                    print(out.strip() if out.strip() else "(no output)")
                except subprocess.TimeoutExpired:
                    print("Error: Command timed out")
                except Exception as e:
                    print(f"Error running command: {e}")
                continue

            self.send_user_message(line)

    def _load_project_metadata(self) -> tuple[str, str | None]:
        """Return ``(frozen, changed)`` metadata sections.

        ``frozen`` is snapshotted once per session and project so a metadata
        write or a stale flag flipping mid-session cannot rewrite the cached
        system prefix. ``changed`` is the live render when it differs from the
        snapshot, for the volatile tail; ``None`` otherwise.
        """
        self.metadata = MetadataStore(self.project_root)
        section = self.metadata.build_prompt_section()
        live = ("\n" + section) if section else ""
        snap = self.__dict__.get("_metadata_snapshot")
        if snap is None or snap[0] != str(self.project_root):
            snap = (str(self.project_root), live)
            self.__dict__["_metadata_snapshot"] = snap
        frozen = snap[1]
        return frozen, (None if live == frozen else live)

    def _generate_custom_system_prompt(self, project_desc: str, task_desc: str, domain: str) -> str:
        metadata_path = self.project_root / ".ryu" / "metadata.json"
        metadata = {}
        try:
            if metadata_path.exists():
                metadata = json.loads(metadata_path.read_text())
        except (json.JSONDecodeError, FileNotFoundError):
            pass

        meta_prompt = (
            self.config.custom_prompt_meta_template.replace("{{ domain }}", domain)
            .replace("{{ project_desc }}", project_desc)
            .replace("{{ task_desc }}", task_desc or "General project work")
            .replace("{{ metadata_json }}", json.dumps(metadata, indent=2) if metadata else "None")
        )

        try:
            resp = traced_send(
                self._tracer_or_none(),
                "set_system",
                self.api.send_message,
                [{"role": "user", "content": [{"type": "text", "text": meta_prompt}]}],
                system="You are an expert prompt engineer. Generate only the requested system prompt, nothing else.",
                tools_override=[],
                config=self.config,
            )
        except Exception as e:
            return f"Error calling API to generate system prompt: {e}"

        custom_prompt = ""
        for block in resp.get("content", []):
            if block.get("type") == "text":
                custom_prompt += block.get("text", "")

        if not custom_prompt.strip():
            return "Error: Generated prompt was empty"

        custom_prompt = custom_prompt.strip()

        # Tool guidance is no longer baked into the file: it is generated from
        # the live tool set at prompt-build time (see _build_system_parts).
        full_prompt = custom_prompt

        prompt_path = self.project_root / ".ryu" / "system_prompt.txt"
        prompt_path.parent.mkdir(parents=True, exist_ok=True)
        prompt_path.write_text(full_prompt)

        mode_path = self.project_root / ".ryu" / "system_mode.txt"
        mode_path.write_text(f"custom:{domain}")

        self.system_mode = "custom"
        self._system_prompt_cache = None
        self._system_prompt_mtime = 0.0

        return f"Custom system prompt generated and saved to {prompt_path}. It will be used for all subsequent interactions in this project."

    def _project_layered_prompt(self) -> bool:
        """True when system_prompt.txt is a project layer over the stock prompt.

        ``/init`` marks its output ``project:<domain>``; ``set_system`` and the
        orchestrator persona keep ``custom:`` and replace the stock prompt.
        """
        mode_path = self.project_root / ".ryu" / "system_mode.txt"
        try:
            return mode_path.read_text().strip().startswith("project:")
        except OSError:
            return False

    def _read_custom_system_prompt(self, path: Path) -> str:
        """Return system_prompt.txt contents, using mtime-based cache to avoid
        redundant disk reads on every message in a long session."""
        mtime = path.stat().st_mtime
        if self._system_prompt_cache is None or mtime != self._system_prompt_mtime:
            self._system_prompt_cache = path.read_text()
            self._system_prompt_mtime = mtime
        return self._system_prompt_cache

    def _system_prompt_ir(self) -> SystemPrompt:
        """The system prompt as the neutral IR (see :mod:`ryu_ai.ir`).

        Single entry point for the stable/volatile split. Backends no longer
        receive Anthropic-shaped blocks unless they are the Anthropic codec --
        they receive this and place it themselves.

        Within one round-trip this is built ONCE and reused by both consumers
        (``_build_system_blocks`` for the cached prefix and
        ``messages_with_status`` for the volatile tail). Building it twice was
        not merely wasteful: ``_build_system_parts`` re-reads
        ``.ryu/metadata.json`` from disk, re-counts live context tokens, and
        re-renders the advisory digest, so the two halves of one request could
        disagree about the same moment in time.
        """
        cached = getattr(self, "_ir_cache", None)
        if cached is not None:
            return cached
        return SystemPrompt.coerce(self._build_system_parts())

    def _build_system_prompt(self) -> str:
        """Backward-compatible flat system prompt (stable body + volatile tail).

        To build the flat string, dialects concatenate via
        :meth:`ryu_ai.ir.SystemPrompt.to_text`.
        """
        stable, volatile = self._build_system_parts()
        return stable if not volatile else f"{stable}\n\n{volatile}"

    def _build_system_parts(self) -> tuple[str, str]:
        """Return ``(stable_body, volatile_tail)`` for the system prompt.

        The *stable body* is everything that does not change turn-to-turn
        within a session: the base instructions, project identity/metadata,
        commands, and static context budget numbers. It is the cacheable
        prefix — a single ``cache_control`` breakpoint at its end lets the
        provider reuse it on every subsequent request.

        The *volatile tail* holds the handful of things that legitimately
        change every turn — the live context-usage snapshot and cross-agent
        advisories. Memories are never injected; the agent fetches them with
        ``memory_list`` / ``memory_get``. It is
        small and deliberately placed *after* the cache breakpoint so it
        never invalidates the cached body.
        """
        custom_prompt_path = self.project_root / ".ryu" / "system_prompt.txt"

        # There is no separate planner prompt for the first turn any more. It
        # swapped ``system`` between turn 1 and turn 2, which is a guaranteed
        # full cache miss on the tools+system prefix of every session (trace:
        # calls 1 and 2 both cache_read=0). The planning guidance lives in the
        # stock prompt's Scale section and the first-turn kickoff message.
        if custom_prompt_path.exists() and self._project_layered_prompt():
            from .project_init import strip_legacy_tools_section

            # Layered: the global stock prompt (working style, reporting,
            # delegation, context discipline) stays, and the /init-generated
            # project prompt is added as a project section. A generated coding
            # prompt used to REPLACE the stock one, silently dropping every
            # harness rule -- including when to delegate to agents.
            layer = strip_legacy_tools_section(self._read_custom_system_prompt(custom_prompt_path)).strip()
            stock = self.config.system_prompt_template or ""
            section = f"## Project\n{layer}\n\n"
            if "{{ tool_guidance }}" in stock:
                base_system = stock.replace("{{ tool_guidance }}", section + "{{ tool_guidance }}", 1)
            else:
                base_system = f"{stock.rstrip()}\n\n{section}"
            self.system_mode = "code"
        elif custom_prompt_path.exists():
            from .project_init import strip_legacy_tools_section

            # A domain prompt (set_system, orchestrator persona) replaces the
            # stock one entirely, including the "use the dedicated tool" rules.
            # Those are re-attached below from the live set, so they cannot
            # drift from what the model can see.
            base_system = strip_legacy_tools_section(self._read_custom_system_prompt(custom_prompt_path))
            self.system_mode = "custom"
        else:
            base_system = self.config.system_prompt_template or ""
            self.system_mode = "code"

        # Tool knowledge has exactly ONE source: ``tool_guidance()`` rendered
        # from the set this model is actually offered. Templates carry behaviour
        # and mark where the block goes with ``{{ tool_guidance }}``. The stock
        # template used to hand-maintain the same rules, and that duplicate list
        # is what let a ``coding`` model be told to delegate with a tool its set
        # had removed. A template without the placeholder (a user's own, or the
        # planner) gets the block appended, which is the same prompt reordered.
        from .project_init import filter_prompt_for_tools, tool_guidance

        active_names = {t.get("name") for t in (self.config.tools or []) if t.get("name")}
        known_names = {
            t.get("name") for t in (getattr(self.config, "all_tools", None) or []) if t.get("name")
        }

        # Filter BEFORE inserting guidance, deliberately. The filter drops
        # bullets naming absent tools; running it after insertion would let it
        # edit the generated block, and guidance is already built from the live
        # set so it can never name an absent tool. Two mechanisms guarding the
        # same invariant is how they start contradicting each other.
        if self.system_mode in ("code", "plan"):
            base_system = filter_prompt_for_tools(base_system, active_names, known_names or active_names)

        guidance = tool_guidance(active_names)
        if "{{ tool_guidance }}" in base_system:
            base_system = base_system.replace("{{ tool_guidance }}", guidance)
        elif guidance:
            base_system = f"{base_system.rstrip()}\n\n{guidance}"

        # Frozen per process: a date that flips at midnight rewrites the cached
        # prefix mid-session.
        session_date = self.__dict__.setdefault("_session_date", datetime.now().strftime("%Y-%m-%d"))
        base_system = base_system.replace("{{ current_datetime }}", session_date)
        base_system = base_system.replace("{{ cwd }}", str(self.project_root))
        base_system = base_system.replace("{{ max_context_token_count }}", str(self.config.max_context_token_count))
        base_system = base_system.replace("{{ max_response_token_count }}", str(self.config.max_response_token_count))
        base_system = base_system.replace(
            "{{ max_compaction_token_count }}", str(self.config.max_compaction_token_count)
        )
        base_system = base_system.replace("{{ context_token_count }}", "(see live status below)")

        metadata_section, metadata_changed = self._load_project_metadata()
        base_system = base_system.replace("{{ project_metadata }}", metadata_section)
        base_system = base_system.replace("{{ project_commands }}", self._build_project_commands_section())

        # Publish the stable body to the token accountant so the usage figure
        # the model is shown includes the system prompt it is standing on.
        # Done here because this is the single place the stable half is
        # finalised; the volatile tail below is message-sized and counted there.
        try:
            self.context_mgr.set_system_prompt(base_system)
        except Exception:
            log.debug("could not publish system prompt to context accountant", exc_info=True)

        tail_parts: list[str] = []

        usage = self._context_usage()
        status = f"## Live Status\n- Current context token count: {usage.live()}"
        try:
            for ctx_line in self.context_mgr.live_status_lines(
                self.messages, usage, active_tools=active_names or None
            ):
                status += f"\n- {ctx_line}"
        except Exception:
            log.debug("live status context lines unavailable", exc_info=True)
        n_mem = len(self.memory) if getattr(self, "memory", None) is not None else 0
        if n_mem and (not active_names or bool({"memory_list", "memory_get"} & active_names)):
            mem_hints: list[str] = []
            if not active_names or "memory_list" in active_names:
                mem_hints.append("memory_list to browse")
            if not active_names or "memory_get" in active_names:
                mem_hints.append("memory_get to read")
            status += f"\n- Memories stored: {n_mem} ({', '.join(mem_hints)})"
        executor = getattr(self, "tool_executor", None)
        jobs_line = ""
        if executor is not None:
            try:
                jobs_line = executor._jobs_status_line()
            except Exception:
                # A partial/stub executor must never break prompt building: the
                # jobs digest is an optional convenience, not load-bearing.
                log.debug("jobs digest unavailable", exc_info=True)
        if jobs_line:
            status += f"\n- {jobs_line}"
        tail_parts.append(status)
        if metadata_changed is not None:
            header = "## Project Metadata (updated; supersedes the system prompt copy)"
            body = metadata_changed.strip().replace("## Project Metadata", header, 1)
            tail_parts.append(body or f"{header}\n(all entries removed)")

        orch = getattr(self, "orchestrator", None)
        if orch is not None:
            advisory_section = orch.advisory_digest(exclude="leader")
            if advisory_section:
                tail_parts.append(advisory_section)

        return base_system, "\n\n".join(tail_parts)

    def _build_system_blocks(self) -> list[dict[str, Any]] | str:
        """Cache-aware system prompt as Anthropic content blocks.

        Returns ONLY the stable body, marked with a ``cache_control``
        breakpoint. The volatile tail is deliberately *not* here — it is
        injected into the message stream by :meth:`volatile_status_block`.

        WHY (measured, v294): this used to return
        ``[stable(+cache_control), volatile]``. The request was built
        correctly and every breakpoint was present, yet across 1,219 recorded
        api_calls ``cache_read`` was 0 — always. Two independent causes, both
        fixed by moving the tail out:

        1. Anthropic's cache prefix is ordered ``[tools, system, messages]``
           and matched strictly. A 1,692-token tail that changes every turn
           (live token count, memory digest, advisories) sat *inside*
           ``system``, so it invalidated the prefix on every request —
           including the 7,593-token tools block, our single largest
           cacheable asset.
        2. The stable block alone is ~817 tokens, under the 1024-token
           minimum for an ephemeral breakpoint. A sub-minimum breakpoint is
           silently ignored: no error, no cache. With ``tools`` now inside
           the cached prefix the threshold is cleared comfortably.

        Backends that understand structured ``system`` apply the marker;
        others flatten (see ``Backend._system_to_text``).
        """
        stable = self._system_prompt_ir().stable
        return [
            {"type": "text", "text": stable, "cache_control": {"type": "ephemeral"}},
        ]

    def messages_with_status(self) -> list[dict[str, Any]]:
        """``self.messages`` with the per-turn status tail appended.

        The tail (live token count, cross-agent advisories) legitimately changes every turn. Kept in ``system`` it sat
        *inside* the cached prefix and forced a ~2,300-token cache re-write on
        every single request (measured; see ``_build_system_blocks``). Appended
        here instead it lands after the moving message-tail breakpoint, so the
        model still sees identical information while the prefix stays stable.

        Returns a shallow copy; ``self.messages`` is never mutated.
        """
        if not self.messages:
            return self.messages
        try:
            volatile = self._system_prompt_ir().volatile
        except Exception:
            log.debug("status tail unavailable; sending without it", exc_info=True)
            return self.messages
        if not volatile:
            return self.messages
        last = self.messages[-1]
        if last.get("role") == "assistant":
            content = last.get("content")
            if isinstance(content, list) and any(isinstance(b, dict) and b.get("type") == "tool_use" for b in content):
                return self.messages
        from .backends import STATUS_MESSAGE_KEY

        return [
            *self.messages,
            {
                "role": "user",
                "content": [{"type": "text", "text": volatile}],
                STATUS_MESSAGE_KEY: True,
            },
        ]

    def _effective_project_commands(self, root: Path | None = None) -> dict[str, str]:
        fn = self.config.get_effective_commands
        if root is not None:
            try:
                return fn(project_root=root)
            except TypeError:
                pass
        return fn()

    def _build_project_commands_section(self) -> str:
        """Build a compact project identity + commands + subprojects section for the system prompt."""
        root = self.project_root
        cmds = self._effective_project_commands(root)
        get_subs = getattr(self.config, "get_subprojects", None)
        subs = get_subs(root) if callable(get_subs) else {}
        has_identity = self.config.project_type or self.config.project_name
        has_commands = any(cmds.values())

        if not has_identity and not has_commands and not subs:
            return ""

        lines: list[str] = ["\n## Project"]
        if self.config.project_name:
            lines.append(f"- **name**: {self.config.project_name}")
        if self.config.project_type:
            lines.append(f"- **type**: {self.config.project_type}")
            preset_keys = list(PROJECT_TYPE_PRESETS.get(self.config.project_type, {}).keys())
            if preset_keys:
                lines.append(f"  (preset: {', '.join(preset_keys)})")

        if has_commands:
            lines.append("\n## Project Commands")
            for cmd_name in ("build", "run", "test", "lint"):
                cmd_val = cmds.get(cmd_name, "")
                if cmd_val:
                    lines.append(f"- **{cmd_name}**: `{cmd_val}`  → use `{cmd_name}` tool")
                else:
                    lines.append(f"- **{cmd_name}**: *(not configured)*")

        if subs:
            lines.append("\n## Subprojects")
            lines.append("Pass `target=\"<name>\"` to `build`, `run`, `test`, or `lint` to run inside a subproject:")
            for name, sub in sorted(subs.items()):
                stype = sub.effective_type(root) or "unknown"
                scmds = sub.get_effective_commands(root)
                summary = ", ".join(
                    f"{k}=`{v}`" for k, v in scmds.items() if k in ("build", "run", "test", "lint") and v
                )
                lines.append(f"- **{name}** (`{sub.path}/`, {stype})" + (f": {summary}" if summary else ""))

        return "\n".join(lines)

    def _result_content(
        self,
        te: Any,
        tool_name: str,
        tool_input: dict[str, Any],
        tool_id: str | None,
        body: str,
        normal: bool,
    ) -> str:
        """The text that enters the conversation for one tool result.

        A loop-control result (finish, task_done, …) is never stubbed: its body
        *is* the signal the caller is waiting for. For ordinary results the
        executor's persist policy decides — full inline now, id stub next turn.
        """
        if not body:
            return f"{tool_name} completed successfully."
        if not normal:
            return body
        return te.prepare_result(tool_name, tool_input or {}, tool_id or "", body)

    def send_user_message(
        self,
        text: str,
        max_turns: int | None = None,
        max_tool_calls: int | None = None,
        quiet: bool = False,
        claimed: bool = False,
    ) -> TurnResult:
        """Run one user turn to completion, binding it to the active session.

        Unless *claimed*, the call claims the session first and returns
        ``StopReason.BUSY`` (text queued to the owner's inbox) when another
        turn owns it, then releases it on exit. ``claimed=True`` means the
        caller already holds the claim and keeps it: this call neither claims
        nor releases. Being bound (``_turn()``) is never proof of a claim.

        Headless callers (the REPL, ``-x``, auto-drive) never bind a turn
        themselves, so this does it for the duration of the call. Without that,
        every per-turn value -- the pinned session, the system-prompt snapshot,
        the pause_turn resume count -- is invisible to the loop, and a server
        that always pauses would spin forever instead of stopping.

        A turn already bound by the caller (the TUI binds per task so two
        projects can run at once) is respected and left bound afterwards.
        """
        already_bound = self._turn() is not None
        if not already_bound:
            self.bind_turn(self.sessions.active)
        busy = self.__dict__.setdefault("_busy_sessions", set())
        sid = str(getattr(self._state_session, "id", "") or "")
        sess = self._state_session
        if claimed:
            if sid not in busy:
                if not already_bound:
                    self.unbind_turn()
                raise RuntimeError(f"send_user_message(claimed=True) but session {sid!r} is not claimed")
        elif not self.claim_session(sess, text):
            if not already_bound:
                self.unbind_turn()
            return TurnResult(
                stop_reason=StopReason.BUSY,
                error="session busy: another turn owns this conversation; message queued to its inbox",
            )
        settled = False
        try:
            result = self._run_turn(text, max_turns=max_turns, max_tool_calls=max_tool_calls, quiet=quiet)
            first = result
            settled = True
            while sess is not None:
                if not self._settle_pending(sess, result):
                    self._report_watched_turn(sess)
                follow = self.take_inbox_followup(sess, release_sid=None if claimed else sid)
                if not follow:
                    break
                result = self._run_turn(follow, max_turns=max_turns, max_tool_calls=max_tool_calls, quiet=True)
            return first
        except Exception as exc:
            if sess is not None:
                self._settle_pending(sess, None, error=f"Error: {exc}")
            settled = True
            raise
        finally:
            if not claimed:
                busy.discard(sid)
            self.fleet_phase("idle")
            if sess is not None and not settled:
                self.flush_replies(sess)
            if not already_bound:
                self.unbind_turn()

    def _session_kickoff(self) -> str:
        """The orient→review→plan briefing for a session's opening turn, or "".

        Empty on every turn after the first, in a headless run, and when
        ``session_kickoff`` is off. The predicate is "no assistant message yet"
        — the same one the planner prompt uses — so a session whose first turn
        died on an API error still gets the briefing on the retry.

        Filtered to the active tool set: the briefing names ``task_list`` and
        friends, and an instruction naming an absent tool costs a turn spent
        discovering it is not there.
        """
        if not getattr(self, "allow_user_input", True):
            return ""
        if not getattr(self.config, "session_kickoff", True):
            return ""
        template = getattr(self.config, "session_kickoff_template", "") or ""
        if not template.strip():
            return ""
        if any(msg.get("role") == "assistant" for msg in self.messages):
            return ""
        from .project_init import filter_prompt_for_tools

        active = {t.get("name") for t in (self.config.tools or []) if t.get("name")}
        known = {
            t.get("name") for t in (getattr(self.config, "all_tools", None) or []) if t.get("name")
        }
        return filter_prompt_for_tools(template.strip(), active, known or active)

    def _run_turn(
        self,
        text: str,
        max_turns: int | None = None,
        max_tool_calls: int | None = None,
        quiet: bool = False,
    ) -> TurnResult:
        """The turn loop itself. See :meth:`send_user_message` for the contract.

        ``max_turns`` bounds model round-trips and ``max_tool_calls`` bounds
        total tool executions; either stops the loop cleanly with
        ``stop_reason=MAX_*`` rather than leaving the caller to SIGKILL the
        process and guess. ``None`` means unbounded, which is the historical
        behaviour and remains the default for interactive use.

        The return value is additive: the REPL and TUI ignore it, so this is
        backward-compatible with every existing caller.
        """
        result = TurnResult()
        _turn_t0 = time.monotonic()
        _cost0 = self.session_cost
        _err0 = getattr(self.tool_executor, "_session_tool_errors", 0)
        _texts: list[str] = []

        def _emit(s: str) -> None:
            if not quiet:
                print(s)

        def _done(reason: StopReason) -> TurnResult:
            result.stop_reason = reason
            result.text = "\n".join(t for t in _texts if t).strip()
            result.duration_s = time.monotonic() - _turn_t0
            result.cost_usd = max(0.0, self.session_cost - _cost0)
            result.tool_errors = max(0, getattr(self.tool_executor, "_session_tool_errors", 0) - _err0)
            return result

        def _send_next(after_tools: bool = False) -> dict[str, Any] | None:
            """One backend round-trip. ``None`` means the error was reported.

            Both send sites in the turn (the opening request and every
            continuation) had the same six lines with one word of difference.
            Folding them into one closure is what makes resuming a
            ``pause_turn`` a loop iteration rather than a third copy.
            """
            label = "API error while continuing after tool results" if after_tools else "API error"
            _t0: float | None = None
            try:
                # Built once here; both the cached prefix and the volatile tail
                # read this same snapshot (see _system_prompt_ir).
                self._ir_cache = self._system_prompt_ir()
                augmented_system = self._build_system_blocks()
                outgoing = self.messages_with_status()
                fp = self._cache_fingerprint(augmented_system, outgoing)
                self.fleet_phase("model")
                _t0 = time.monotonic()
                resp = self._send_message(outgoing, system=augmented_system, on_fallback=_emit)
                self._trace_api(resp, time.monotonic() - _t0, fp=fp)
                self._record_cost(resp)
                self._observe_prompt(resp, outgoing)
                result.turns += 1
                return resp
            except Exception as e:
                self._trace_api_error(label, e, time.monotonic() - _t0 if _t0 is not None else 0.0)
                log.error("%s: %s", label, e)
                _emit(f"{label}: {e}")
                result.error = str(e)
                return None
            finally:
                self._ir_cache = None

        def _drop_partial_tool_uses(content: list[dict[str, Any]]) -> list[dict[str, Any]]:
            """Remove tool_use blocks from a reply the provider cut short.

            A truncated turn's tool_use blocks describe a call the model had
            not finished emitting: the decoded ``input`` falls back to ``{}``
            or a half-parsed dict, so executing one runs the tool with
            defaults. The assistant turn is removed outright when nothing
            survives, so no dangling tool_use is left in the history.
            """
            kept = [b for b in content if b.get("type") != "tool_use"]
            if kept:
                self.messages[-1] = {"role": "assistant", "content": kept}
            elif self.messages:
                self.messages.pop()
            return kept

        opening: list[dict[str, Any]] = [{"type": "text", "text": text}]
        kickoff = self._session_kickoff()
        if kickoff:
            # A separate block, after the user's own words: the request stays
            # the first thing read, and the briefing is filtered to the live
            # tool set so a `min` set is never told to call a tool it lacks.
            opening.append({"type": "text", "text": kickoff})
        # A job that finished while this session was idle is waiting. Deliver it
        # with the user's first message, or it would sit unread until the model
        # happened to make a tool call (which might never happen on a turn that
        # just answers a question).
        pending_job = self._drain_job_notice()
        if pending_job:
            opening.append({"type": "text", "text": pending_job})
        inbox = self._drain_inbox()
        if inbox:
            opening.append({"type": "text", "text": inbox})
        # An effort whose `end` never came pins its files for the rest of the
        # session. Swept before the prompt is appended so the newest turn is the
        # work that just finished, and before eviction so the budget sees the
        # released pins. The notice rides on this message: silently dropping
        # context the model believed was protected is how it re-reads files it
        # thought it still had.
        for closed in self.context_mgr.sweep_efforts(self.messages):
            opening.append({"type": "text", "text": closed.notice})
            _emit(closed.notice)
        self.messages.append({"role": "user", "content": opening})
        self._maybe_auto_compact(_emit)
        self.messages = self.context_mgr._sanitize_tool_pairs(self.messages)
        resp = _send_next()
        if resp is None:
            return _done(StopReason.API_ERROR)

        te = self.tool_executor

        while True:
            assistant_content = resp.get("content", [])
            self.messages.append({"role": "assistant", "content": assistant_content})
            # The model has now READ whatever it asked for last turn, so this is
            # the earliest (and cheapest) moment to replace those bodies with
            # ids: only this brand-new assistant turn sits behind the edit, and
            # it has not been billed as cached input yet.
            te.apply_stubs(self.messages)

            tool_uses = []
            for block in assistant_content:
                btype = block.get("type")
                if btype == "text":
                    text_block = block.get("text", "")
                    _texts.append(text_block)
                    _emit(text_block)
                elif btype == "thinking":
                    log.debug("Thinking: %s", block.get("thinking", ""))
                    _emit(f"[thinking] {block.get('thinking', '')}")
                elif btype == "tool_use":
                    tool_uses.append(block)

            stop_reason = resp.get("stop_reason")

            # -- provider-side terminations ---------------------------------
            # These are checked BEFORE the "no tool_use => done" shortcut so
            # a refusal, a truncation or a context overflow is never reported
            # as a clean end_turn. Each stops the loop without executing any
            # tool block, because a reply the provider cut short may carry a
            # half-formed tool_use.
            if stop_reason == "refusal":
                _emit("[stop] model declined the request (stop_reason=refusal)")
                result.error = "model declined the request (refusal)"
                _drop_partial_tool_uses(assistant_content)
                return _done(StopReason.REFUSAL)
            if stop_reason == "context_exceeded":
                _emit("[stop] context window exceeded — work may be incomplete")
                result.error = "context window exceeded before the model finished"
                _drop_partial_tool_uses(assistant_content)
                return _done(StopReason.CONTEXT_EXCEEDED)
            if stop_reason == "api_error":
                _emit("[stop] provider reported an unmapped stop reason — see logs")
                result.error = result.error or "provider returned an unrecognised stop reason"
                _drop_partial_tool_uses(assistant_content)
                return _done(StopReason.API_ERROR)
            if stop_reason == "max_tokens":
                # Truncation. Report it as such and execute nothing: a cut-off
                # tool_use describes a call the model never finished emitting.
                _emit(f"[stop] output cap reached (max_tokens={self.config.max_tokens}); reply is truncated")
                result.error = result.error or "output token cap reached; reply is truncated"
                if tool_uses:
                    _emit("[stop] discarding truncated tool call(s) rather than running them half-formed")
                _drop_partial_tool_uses(assistant_content)
                return _done(StopReason.MAX_TOKENS)
            if stop_reason == "pause_turn":
                # Anthropic's long-running-turn continuation. The reply is
                # complete as far as it goes; resend the history unchanged to
                # let the model keep going. Give up after a bounded number of
                # resumes so a server that always pauses cannot spin forever.
                resumes = getattr(self, "_pause_turn_resumes", 0) + 1
                self._pause_turn_resumes = resumes
                if resumes > _MAX_PAUSE_TURN_RESUMES:
                    _emit(f"[stop] model paused {resumes}x without finishing; giving up")
                    result.error = "model repeatedly paused without completing the turn"
                    _drop_partial_tool_uses(assistant_content)
                    return _done(StopReason.MAX_TOKENS)
                _emit(f"[resume] model paused (pause_turn), resuming [{resumes}/{_MAX_PAUSE_TURN_RESUMES}]")
                self._maybe_auto_compact(_emit)
                self.messages = self.context_mgr._sanitize_tool_pairs(self.messages)
                resp = _send_next(after_tools=True)
                if resp is None:
                    return _done(StopReason.API_ERROR)
                continue
            self._pause_turn_resumes = 0

            if not tool_uses:
                return _done(StopReason.END_TURN)
            if stop_reason in ("end_turn", "stop_sequence"):
                self.messages[-1] = {
                    "role": "assistant",
                    "content": [b for b in assistant_content if b.get("type") != "tool_use"],
                }
                if not self.messages[-1]["content"]:
                    self.messages[-1] = {"role": "assistant", "content": [{"type": "text", "text": ""}]}
                return _done(StopReason.END_TURN)

            if max_tool_calls is not None and result.tool_calls + len(tool_uses) > max_tool_calls:
                self.messages[-1] = {
                    "role": "assistant",
                    "content": [b for b in assistant_content if b.get("type") != "tool_use"]
                    or [{"type": "text", "text": ""}],
                }
                _emit(f"[stop] tool-call cap reached ({max_tool_calls}); work may be incomplete")
                return _done(StopReason.MAX_TOOL_CALLS)

            tool_results = []
            context_cleared = False
            compaction_triggered = False
            compaction_summary = ""
            te.prefetch_readonly(tool_uses)
            for tool_idx, tool_use in enumerate(tool_uses):
                tool_id = tool_use.get("id")
                tool_name = tool_use.get("name")
                tool_input = tool_use.get("input", {}) or {}

                if tool_name == "clear_context":
                    tool_desc = te.format_tool_call(tool_name, tool_input)
                    log.info("Tool: %s", tool_desc)
                    _emit(f"[tool] {tool_desc}")
                    te.exec_tool(tool_use)
                    result.tool_calls += 1
                    log.info("Context cleared")
                    _emit("[result] Context cleared")
                    context_cleared = True
                    for pending in tool_uses[tool_idx + 1 :]:
                        tool_results.append(
                            {
                                "type": "tool_result",
                                "tool_use_id": pending.get("id"),
                                "content": "(skipped: context cleared)",
                            }
                        )
                    break

                if tool_name == "compact":
                    tool_desc = te.format_tool_call(tool_name, tool_input)
                    log.info("Tool: %s", tool_desc)
                    _emit(f"[tool] {tool_desc}")
                    compact_out = te.exec_tool(tool_use)
                    result.tool_calls += 1
                    _compact_sig = interpret_tool_result(compact_out)
                    if _compact_sig.action is ToolAction.COMPACT:
                        compaction_summary = _compact_sig.payload
                        log.info("Compacting context")
                        _emit("[result] Compacting context...")
                        compaction_triggered = True
                    else:
                        log.info("Compact result: %s", compact_out)
                        _emit(f"[result] {compact_out}")
                        tool_results.append({"type": "tool_result", "tool_use_id": tool_id, "content": compact_out})
                    for pending in tool_uses[tool_idx + 1 :]:
                        tool_results.append(
                            {
                                "type": "tool_result",
                                "tool_use_id": pending.get("id"),
                                "content": "(skipped: compaction triggered)",
                            }
                        )
                    break

                tool_desc = te.format_tool_call(tool_name, tool_input)
                log.info("Tool: %s", tool_desc)
                _emit(f"[tool] {tool_desc}")

                self.fleet_phase(phase_for_tool(tool_name), tool_name)
                _tt0 = time.monotonic()
                tool_out = te.exec_tool(tool_use)
                result.tool_calls += 1
                self._emit_trace(
                    "tool_call",
                    name=tool_name,
                    duration_s=round(time.monotonic() - _tt0, 2),
                    result_len=len(tool_out or ""),
                    error=bool(tool_out and tool_out.startswith("Error")),
                )
                sig = interpret_tool_result(tool_out)

                if sig.action is ToolAction.CLEAR_CONTEXT:
                    log.info("Context cleared")
                    _emit("[result] Context cleared")
                    context_cleared = True
                    for pending in tool_uses[tool_idx + 1 :]:
                        tool_results.append(
                            {
                                "type": "tool_result",
                                "tool_use_id": pending.get("id"),
                                "content": "(skipped: context cleared)",
                            }
                        )
                    break

                if sig.action is ToolAction.FOCUS_TASK:
                    self.messages = []
                    self.messages.append({"role": "user", "content": [{"type": "text", "text": sig.payload}]})
                    log.info("Context cleared and focused on task")
                    _emit("[result] Context cleared and focused on task")
                    context_cleared = True
                    break

                if sig.action is ToolAction.FINISH:
                    log.info("Finished: %s", sig.payload)
                    _emit(f"[result] Finished: {sig.payload}")
                    _texts.append(sig.payload)
                    tool_results.append({"type": "tool_result", "tool_use_id": tool_id, "content": sig.payload})
                    for pending in tool_uses[tool_idx + 1 :]:
                        tool_results.append(
                            {
                                "type": "tool_result",
                                "tool_use_id": pending.get("id"),
                                "content": "(skipped: finish triggered)",
                            }
                        )
                    self.messages.append({"role": "user", "content": tool_results})
                    return _done(StopReason.FINISH)

                if sig.action is ToolAction.COMPACT:
                    compaction_summary = sig.payload
                    log.info("Compacting context")
                    _emit("[result] Compacting context...")
                    compaction_triggered = True
                    for pending in tool_uses[tool_idx + 1 :]:
                        tool_results.append(
                            {
                                "type": "tool_result",
                                "tool_use_id": pending.get("id"),
                                "content": "(skipped: compaction triggered)",
                            }
                        )
                    break

                body = sig.payload if sig.action is ToolAction.TASK_DONE else tool_out
                if body:
                    result_preview = te.truncate_output(body, 200)
                    log.info("Result: %s", result_preview)
                    _emit(f"[result] {result_preview}")
                else:
                    log.info("Result: %s completed", tool_name)
                    _emit(f"[result] {tool_name} completed successfully")

                tool_results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": tool_id,
                        "content": self._result_content(
                            te, tool_name, tool_input, tool_id, body, sig.action is ToolAction.NORMAL
                        ),
                    }
                )

            if context_cleared:
                return _done(StopReason.CLEAR_CONTEXT)

            if compaction_triggered:
                self._execute_compaction(compaction_summary)
                return _done(StopReason.COMPACT)

            # A background job that finished while this round was running is a
            # result, not something to poll for. Hand it over in the same user
            # message as the tool results so it is in the very next request —
            # and so a job that lands between rounds is never stranded until
            # the model happens to call `job`.
            job_notice = self._drain_job_notice()
            if job_notice:
                tool_results.append({"type": "text", "text": job_notice})
            inbox = self._drain_inbox()
            if inbox:
                tool_results.append({"type": "text", "text": inbox})

            if tool_results:
                self.messages.append({"role": "user", "content": tool_results})

            if max_turns is not None and result.turns >= max_turns:
                _emit(f"[stop] turn cap reached ({max_turns}); work may be incomplete")
                return _done(StopReason.MAX_TURNS)

            self._maybe_auto_compact(_emit)
            self.messages = self.context_mgr._sanitize_tool_pairs(self.messages)
            resp = _send_next(after_tools=True)
            if resp is None:
                return _done(StopReason.API_ERROR)

    def _drain_job_notice(self) -> str:
        """Formatted background-job completions queued since the last drain.

        Kept tiny and defensive: the notice is a convenience, and a failure in
        it must never break a turn that is otherwise fine. Scoped to the turn's
        own session so project A's build result never lands in project B's
        transcript — service turns for another project run concurrently.
        """
        executor = getattr(self, "tool_executor", None)
        drain = getattr(executor, "job_completion_notice", None)
        if drain is None:
            return ""
        try:
            session = getattr(self._state_session, "id", "") or ""
        except Exception:
            session = ""
        try:
            return drain(None, session)
        except Exception:
            log.debug("job completion notice unavailable", exc_info=True)
            return ""

    def _execute_compaction(self, summary: str) -> None:
        if getattr(self, "_compaction_active", False):
            log.warning("Compaction requested while one is already in progress — ignored")
            return
        self._compaction_active = True
        try:
            self._execute_compaction_inner(summary)
        finally:
            self._compaction_active = False

    def _apply_compaction_snapshot(self, summary: str) -> None:
        """Persist compaction artifacts, capture into memory, and reset messages.

        Shared by the CLI loop (``_execute_compaction``) and the TUI loop so
        both record traces, precompact snapshots, and durable memory entries.
        """
        self._emit_trace("compaction", note=f"summary {len(summary)} chars")
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        path = self.config.get_context_dir() / f"compaction_{ts}.txt"
        path.write_text(summary)
        log.info("Compaction context saved to %s", path)

        try:
            raw_path = self.config.get_context_dir() / f"precompact_{ts}.json"
            raw_path.write_text(json.dumps(self.messages, default=str))
            log.info("Pre-compaction history saved to %s", raw_path)
        except Exception:
            log.debug("Failed to snapshot pre-compaction history", exc_info=True)

        try:
            self.memory.capture(
                summary,
                summary=f"Compaction summary {ts}: " + summary.strip().splitlines()[0][:110] if summary.strip() else None,
                kind="summary",
                tags=["compaction"],
                source="compaction",
                confidence=0.75,
                key=f"compaction:{ts}",
            )
        except Exception:
            log.debug("Failed to capture compaction summary into memory", exc_info=True)

        self.messages = []
        try:
            self.context_mgr.reset_anchor()
        except Exception:
            log.debug("no context manager to re-anchor after compaction", exc_info=True)
        self.messages.append(
            {"role": "user", "content": [{"type": "text", "text": f"[COMPACTION CONTEXT]\n{summary}"}]}
        )
        self.messages.append(
            {"role": "assistant", "content": [{"type": "text", "text": "Understood. I have the compaction context."}]}
        )

    def _execute_compaction_inner(self, summary: str) -> None:
        self._apply_compaction_snapshot(summary)
        log.info("Context cleared and reset, continuing")
        # Runs inside the send_user_message that owns this session's claim.
        self.send_user_message("Compaction complete. Continue.", claimed=True)

    def _build_crashover_context(self, messages: list[dict[str, Any]] | None = None) -> str:
        """Build a focused context for crashover (over *messages*, default the leader's)."""
        MAX_CHARS = 200_000
        parts: list[str] = []
        history = self.messages if messages is None else messages

        for msg in reversed(history):
            if msg.get("role") == "assistant":
                for block in msg.get("content") or []:
                    if block.get("type") == "text" and block.get("text", "").strip():
                        parts.append(f"[Last assistant response]\n{block['text']}")
                        break
                if parts:
                    break

        user_texts: list[str] = []
        for msg in reversed(history):
            if msg.get("role") == "user":
                for block in msg.get("content") or []:
                    if block.get("type") == "text" and block.get("text", "").strip():
                        user_texts.append(block["text"])
                        break
            if len(user_texts) >= 5:
                break
        user_texts.reverse()
        if user_texts:
            parts.append("[Recent user messages]\n" + "\n---\n".join(user_texts))

        tool_names: list[str] = []
        for msg in history:
            if msg.get("role") == "assistant":
                for block in msg.get("content") or []:
                    if block.get("type") == "tool_use":
                        tool_names.append(block.get("name", "?"))
        if tool_names:
            parts.append(f"[Tools executed ({len(tool_names)} total)]\n" + ", ".join(tool_names))

        result = "\n\n".join(parts)
        if len(result) > MAX_CHARS:
            result = result[:MAX_CHARS] + "\n...(truncated)"
        return result

    def _crashover_summary(self, source: str = "crashover", messages: list[dict[str, Any]] | None = None) -> str:
        """One tool-less summary call over the crashover context; "" on failure."""
        prompt = self.config.crashover_prompt_template
        try:
            crashover_context = (
                self._build_crashover_context() if messages is None else self._build_crashover_context(messages)
            )
        except TypeError as e:
            log.warning(
                "%s summary unavailable: _build_crashover_context rejected its arguments (contract error, not an API error): %s",
                source,
                e,
            )
            return ""
        try:
            base_system = self.config.system_prompt_template or ""
            resp = traced_send(
                self._tracer_or_none(),
                source,
                self.api.send_message,
                [
                    {"role": "user", "content": [{"type": "text", "text": prompt}]},
                    {
                        "role": "assistant",
                        "content": [{"type": "text", "text": "I'll analyze the context and produce a summary."}],
                    },
                    {"role": "user", "content": [{"type": "text", "text": crashover_context}]},
                ],
                system=base_system,
                config=self.config,
            )
        except Exception as e:
            log.error("Crashover API error: %s", e)
            return ""

        summary_text = ""
        for block in resp.get("content", []):
            if block.get("type") == "text":
                summary_text += block.get("text", "") + "\n"
        if not summary_text.strip():
            log.warning("Crashover: model returned no summary")
            return ""
        return summary_text

    #: Per-result cap when an in-flight tool result is carried across an
    #: automatic compaction as text (its tool_use did not survive the reset).
    _CARRY_RESULT_CHARS = 4_000

    def _maybe_auto_compact(self, emit: Callable[[str], None] | None = None) -> bool:
        """Budget-triggered compaction: the only automatic history edit.

        Fires when :meth:`ContextManager.should_compact` is true. Needs no
        model cooperation: the summary comes from the crashover prompt in a
        separate tool-less call, then :meth:`_apply_compaction_snapshot`
        persists the summary, the pre-compaction JSON snapshot and the memory
        capture, and resets to the ``[COMPACTION CONTEXT]`` pair. The in-flight
        user message (the new instruction, or the tool results just produced)
        is re-appended as text so nothing the model is about to act on is lost.
        If the summary call fails, falls back to one emergency eviction.
        """
        cm = self.context_mgr
        if getattr(self, "_compaction_active", False) or not cm.should_compact(self.messages):
            return False
        _say = emit or (lambda _s: None)
        before = cm.count_tokens(self.messages) + cm.fixed_overhead()
        summary = self._crashover_summary("auto_compact")
        if not summary:
            log.warning("auto-compaction fell back to eviction: summary call returned nothing")
            self.messages, freed = cm.auto_evict(self.messages)
            if freed:
                _say(f"[context] Compaction summary unavailable; evicted ~{freed:,} tokens instead")
            return False
        tail = self.messages[-1] if self.messages and self.messages[-1].get("role") == "user" else None
        self._apply_compaction_snapshot(summary)
        carried = self._carry_user_message(tail)
        if carried:
            self.messages.append(carried)
        after = cm.count_tokens(self.messages) + cm.fixed_overhead()
        _say(f"[context] Auto-compacted at {before:,} tokens -> {after:,} (summary + in-flight message)")
        return True

    def _carry_user_message(self, msg: dict[str, Any] | None) -> dict[str, Any] | None:
        """*msg* with tool_result blocks rendered as text (their tool_use is gone)."""
        if not msg:
            return None
        content = msg.get("content")
        if isinstance(content, str):
            return {"role": "user", "content": [{"type": "text", "text": content}]}
        blocks: list[dict[str, Any]] = []
        for b in content or []:
            if not isinstance(b, dict):
                continue
            if b.get("type") == "tool_result":
                body = b.get("content")
                if isinstance(body, list):
                    body = "\n".join(str(x.get("text", "")) for x in body if isinstance(x, dict))
                body = str(body or "")
                if len(body) > self._CARRY_RESULT_CHARS:
                    body = body[: self._CARRY_RESULT_CHARS] + "\n...(truncated at compaction)"
                blocks.append({"type": "text", "text": f"[tool result {b.get('tool_use_id', '?')}, pre-compaction]\n{body}"})
            elif b.get("type") == "text" and str(b.get("text", "")).strip():
                blocks.append(b)
        if not blocks:
            blocks = [{"type": "text", "text": "Compaction complete. Continue."}]
        return {"role": "user", "content": blocks}

    def request_crashover(self) -> None:
        summary_text = self._crashover_summary()
        if not summary_text:
            return

        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        path = self.config.get_context_dir() / f"crashover_{ts}.txt"
        path.write_text(summary_text)
        log.info("Crashover summary saved to %s", path)

        sanitized_message = None
        for msg in reversed(self.messages):
            role = msg.get("role")
            content = msg.get("content", []) if isinstance(msg.get("content", []), list) else []
            if role == "user":
                non_tool = [c for c in content if c.get("type") != "tool_result"]
                if non_tool:
                    sanitized_message = {"role": "user", "content": non_tool}
                    break
            elif role == "assistant":
                non_tool = [c for c in content if c.get("type") != "tool_use"]
                if non_tool:
                    sanitized_message = {"role": "assistant", "content": non_tool}
                    break

        self.messages = []
        if sanitized_message:
            self.messages.append(sanitized_message)
        self.messages.append(
            {"role": "user", "content": [{"type": "text", "text": "[CRASHOVER_SUMMARY]\n" + summary_text}]}
        )


NONINTERACTIVE_DEFAULT_MODELS: dict[str, str] = {
    "claude-code": "claude-opus-5",
}


def main():
    parser = argparse.ArgumentParser(
        description="Ryu AI agent",
        epilog=(
            "Non-interactive examples:\n"
            "  ryu-cli -p 'summarize this' < notes.md\n"
            "  git diff | ryu-cli -p 'review these changes' --format json\n"
            "  ryu-cli --max-turns 20 --quiet -x 'fix the failing test'\n"
            "    (flags must precede -x: it is REMAINDER, so anything after\n"
            "     it is parsed as part of the prompt)\n"
            "\nExit codes: 0 ok · 3 cap reached (work may be incomplete) · "
            "4 api error · 130 interrupted"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "-x", "--exec", dest="exec_cmd", nargs=argparse.REMAINDER, help="Execute a command non-interactively and exit"
    )
    parser.add_argument(
        "-p",
        "--print",
        dest="print_prompt",
        default=None,
        help="Non-interactive prompt. Reads additional context from "
        "stdin when piped; use '-' to take the whole prompt "
        "from stdin.",
    )
    parser.add_argument(
        "--format",
        "--output-format",
        dest="output_format",
        choices=["text", "json"],
        default="text",
        help="Output format for non-interactive runs (default: text)",
    )
    parser.add_argument(
        "--max-turns", dest="max_turns", type=int, default=None, help="Cap model round-trips; exit 3 if hit"
    )
    parser.add_argument(
        "--max-tool-calls",
        dest="max_tool_calls",
        type=int,
        default=None,
        help="Cap total tool executions; exit 3 if hit",
    )
    parser.add_argument("-m", "--model", dest="model", default=None, help="Override the model for this run")
    parser.add_argument("--backend", dest="backend", default=None, help="Override the backend for this run")
    parser.add_argument(
        "-q", "--quiet", dest="quiet", action="store_true", help="Suppress progress chatter; print only the final text"
    )
    parser.add_argument("--no-tools", dest="no_tools", action="store_true", help="Disable all tools (pure generation)")
    parser.add_argument(
        "--tool-set",
        dest="tool_set",
        default=None,
        help="Restrict the tool surface for this run (min|coding|standard|orchestrator|meta|complete|readonly|max). "
        "Exists so schema economics can be A/B'd from bench/harness_ab.py with the model pinned.",
    )
    parser.add_argument(
        "--auto",
        "--drive",
        dest="auto_goal",
        nargs=argparse.REMAINDER,
        help="Auto-driver mode: treat the prompt as a GOAL; a Driver "
        "agent directs a Worker agent until the goal is met",
    )
    parser.add_argument(
        "--rounds",
        dest="rounds",
        type=int,
        default=20,
        help="Max Driver<->Worker rounds in auto-driver mode (default 20)",
    )
    parser.add_argument(
        "--permission-mode",
        dest="permission_mode",
        choices=["yolo", "gated", "plan"],
        default=None,
        help="Tool permission mode (default: yolo — fully permissive)",
    )
    parser.add_argument(
        "--yolo",
        action="store_const",
        const="yolo",
        dest="permission_mode",
        help="Full permissive mode: no approval prompts (default)",
    )
    parser.add_argument(
        "--gated",
        action="store_const",
        const="gated",
        dest="permission_mode",
        help="Prompt for approval on write/exec/spawn tools",
    )
    parser.add_argument(
        "--plan",
        action="store_const",
        const="plan",
        dest="permission_mode",
        help="Read-only planning mode: deny mutations",
    )
    parser.add_argument(
        "--sandbox",
        dest="sandbox_mode",
        choices=["off", "jail", "docker"],
        default=None,
        help="Execution sandbox mode (default: off)",
    )
    parser.add_argument(
        "--no-network",
        dest="no_network",
        action="store_true",
        help="Block network egress from sandboxed commands "
        "(implies --sandbox jail). Required for SWE-bench "
        "submissions, which forbid browsing to solutions.",
    )
    args = parser.parse_args()

    def _apply_permission_mode(r: Ryu) -> None:
        if args.permission_mode:
            r.config.permission_mode = args.permission_mode
            r.tool_executor.permissions.mode = args.permission_mode
        if args.sandbox_mode or args.no_network:
            from .sandbox import SandboxPolicy

            r.config.sandbox_mode = args.sandbox_mode or "jail"
            if args.no_network:
                r.config.sandbox_network = False
            r.tool_executor.sandbox = SandboxPolicy.from_config(r.config)
        if args.no_tools:
            r.config.tools = []
        elif getattr(args, "tool_set", None):
            warnings = r.config.apply_tool_set(args.tool_set)
            for w in warnings:
                print(f"⚠ {w}", file=sys.stderr)

    def _noninteractive_config(cfg: Config) -> None:
        """Apply CLI overrides + the non-interactive model default.

        Order matters: an explicit --model always wins, then --backend's
        configured default, then the non-interactive default for that backend.
        The default is only applied when the user has expressed no preference
        on the command line, so scripted runs get the strong model without
        overriding anyone who asked for something specific.
        """
        # Mark these explicit: ``Ryu.__init__`` applies ``default_package``
        # for any field the user did not name, and without this a
        # ``default_package: venice`` block silently overwrote --backend/-m
        # *after* this mutator ran, so the request went to Venice anyway.
        if args.backend:
            cfg.backend = args.backend
            cfg.explicit.add("backend")
        if args.model:
            cfg.model = args.model
            cfg.explicit.add("model")
            return
        default = NONINTERACTIVE_DEFAULT_MODELS.get(cfg.backend)
        if default:
            cfg.model = default

    def _run_noninteractive(prompt: str) -> int:
        r = Ryu(allow_user_input=False, config_mutator=_noninteractive_config)
        _apply_permission_mode(r)
        quiet = args.quiet or args.output_format == "json"
        try:
            res = r.send_user_message(
                prompt,
                max_turns=args.max_turns,
                max_tool_calls=args.max_tool_calls,
                quiet=quiet,
            )
        except KeyboardInterrupt:
            res = TurnResult(stop_reason=StopReason.INTERRUPTED)

        if args.output_format == "json":
            envelope = res.to_dict()
            envelope["model"] = r.config.model
            envelope["backend"] = r.config.backend
            print(json.dumps(envelope, indent=2))
        elif quiet and res.text:
            print(res.text)
        return res.exit_code

    if args.auto_goal:
        from .autodrive import run_auto_drive

        goal = " ".join(args.auto_goal).strip()
        if not goal:
            print("Error: --auto requires a goal")
            sys.exit(2)
        r = Ryu(allow_user_input=False)
        _apply_permission_mode(r)

        def _on_turn(turn):
            label = "DRIVER" if turn.speaker == "driver" else "WORKER"
            print(f"\n=== [{label}] round {turn.round} ===\n{turn.text}")

        transcript_path = r.config.data_root / "autodrive" / (datetime.now().strftime("%Y%m%d-%H%M%S") + ".md")
        result = run_auto_drive(
            r,
            goal,
            max_rounds=args.rounds,
            use_tools=True,
            on_turn=_on_turn,
            transcript_path=transcript_path,
        )
        print(f"\n--- auto-drive {result.status} after {result.rounds} round(s) ---")
        print(f"Transcript saved to {transcript_path}")
        sys.exit(0 if result.succeeded else 1)
    elif args.print_prompt is not None or args.exec_cmd:
        if args.exec_cmd:
            prompt = " ".join(args.exec_cmd)
        else:
            prompt = args.print_prompt

        if not sys.stdin.isatty():
            piped = sys.stdin.read()
            if prompt.strip() == "-":
                prompt = piped
            elif piped.strip():
                prompt = f"{prompt}\n\n<stdin>\n{piped}\n</stdin>"

        if not prompt.strip():
            print("Error: empty prompt", file=sys.stderr)
            sys.exit(2)
        sys.exit(_run_noninteractive(prompt))
    else:
        r = Ryu()
        _apply_permission_mode(r)
        r.repl()


if __name__ == "__main__":
    main()
