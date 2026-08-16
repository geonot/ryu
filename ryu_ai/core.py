"""Ryu AI agent — slim orchestrator that delegates to extracted modules."""

from __future__ import annotations

import argparse
import json
import logging
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any

import yaml

from .agents import AgentOrchestrator
from .backends import Backend, create_backend
from .config import (
    BACKEND_NAMES,
    BEDROCK_GEOGRAPHIES,
    BEDROCK_REGIONS,
    MODEL_ALIASES,
    PROJECT_TYPE_PRESETS,
    Config,
    Package,
)
from .context import ContextManager
from .conversations import ConversationStore
from .memory import MemoryStore
from .metadata import MetadataStore
from .sessions import SessionManager
from .tools import ToolExecutor
from .trace import SessionTracer

log = logging.getLogger("ryu")


# ── Shared tool-result classification ─────────────────────────────────────
# Both the CLI loop (Ryu.send_user_message) and the TUI loop
# (RyuTUI._handle_response) must interpret the magic sentinel strings that
# ToolExecutor returns (``__CLEAR_CONTEXT__``, ``__FOCUS_TASK__:`` …).  This
# parsing was previously duplicated in both places and had already diverged
# (e.g. __FINISH__ wiped context in the CLI but preserved it in the TUI).
# ``interpret_tool_result`` is the single source of truth; each loop maps the
# returned ``ToolSignal`` onto its own I/O model (print vs. widgets).

class ToolAction(Enum):
    NORMAL = "normal"            # ordinary result → append tool_result, continue
    CLEAR_CONTEXT = "clear"      # wipe messages, stop loop
    FOCUS_TASK = "focus"         # reset messages to focus prompt, restart
    FINISH = "finish"            # show summary, PRESERVE context, stop loop
    TASK_DONE = "task_done"      # show summary, deliver result, continue
    COMPACT = "compact"          # trigger compaction, stop loop
    RELOAD = "reload"            # reinstall/restart (TUI only)
    ROLLBACK = "rollback"        # rollback/restart (TUI only)


@dataclass
class ToolSignal:
    """Structured interpretation of a raw tool-result string."""
    action: ToolAction
    payload: str = ""          # body after the sentinel prefix (e.g. summary)
    raw: str = ""              # the original, unmodified result string

    @property
    def is_normal(self) -> bool:
        return self.action is ToolAction.NORMAL


class StopReason(str, Enum):
    """Why the agent's tool loop stopped. Maps 1:1 onto process exit codes.

    The distinction that matters for scripting is *finished vs. truncated*:
    ``END_TURN``/``FINISH`` mean the model decided it was done, whereas
    ``MAX_TURNS``/``MAX_TOOL_CALLS`` mean we cut it off with work possibly
    outstanding. A pipeline that cannot tell those apart will silently treat
    partial work as complete — see bench/README.md §4 for what that costs.
    """
    END_TURN = "end_turn"              # model stopped on its own
    FINISH = "finish"                  # finish/task_done tool ended the turn
    CLEAR_CONTEXT = "clear_context"    # context wiped, loop stopped
    COMPACT = "compact"                # handed off to compaction
    MAX_TURNS = "max_turns"            # step cap hit — WORK MAY BE INCOMPLETE
    MAX_TOOL_CALLS = "max_tool_calls"  # tool-call cap hit — ditto
    API_ERROR = "api_error"            # backend raised
    INTERRUPTED = "interrupted"        # SIGINT / KeyboardInterrupt


#: Exit codes for non-interactive runs. 0 only when the model genuinely
#: finished; every truncation or failure is distinguishable by a caller.
EXIT_CODES: dict[StopReason, int] = {
    StopReason.END_TURN: 0,
    StopReason.FINISH: 0,
    StopReason.CLEAR_CONTEXT: 0,
    StopReason.COMPACT: 0,
    StopReason.MAX_TURNS: 3,
    StopReason.MAX_TOOL_CALLS: 3,
    StopReason.API_ERROR: 4,
    StopReason.INTERRUPTED: 130,
}


@dataclass
class TurnResult:
    """Outcome of one :meth:`Ryu.send_user_message` call.

    Returned rather than printed so callers (``-x``, benchmarks, pipelines)
    can branch on the outcome. Interactive callers ignore it, which keeps
    this backward-compatible with the REPL and TUI.
    """
    stop_reason: StopReason = StopReason.END_TURN
    turns: int = 0                 # model round-trips consumed
    tool_calls: int = 0
    tool_errors: int = 0
    text: str = ""                 # concatenated assistant text
    error: str = ""                # populated on API_ERROR
    cost_usd: float = 0.0
    duration_s: float = 0.0

    @property
    def ok(self) -> bool:
        return self.exit_code == 0

    @property
    def truncated(self) -> bool:
        """True when a cap stopped the loop, i.e. work may be unfinished."""
        return self.stop_reason in (StopReason.MAX_TURNS, StopReason.MAX_TOOL_CALLS)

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


# Sentinel prefix → (action, has_payload).  Order does not matter; these are
# mutually exclusive prefixes emitted by ToolExecutor.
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
                return ToolSignal(action, payload=result[len(prefix):], raw=result)
        elif result == prefix:
            return ToolSignal(action, raw=result)
    return None


class Ryu:
    def __init__(
        self,
        config_path: Path | None = None,
        allow_user_input: bool = True,
        config_mutator: Callable[[Config], None] | None = None,
    ):
        self.config = Config.load(config_path)
        # Applied after load but BEFORE create_backend, because the backend is
        # constructed from config.backend/model — mutating them afterwards
        # would leave the client talking to the previous provider.
        if config_mutator is not None:
            config_mutator(self.config)
        self.allow_user_input = allow_user_input
        if not allow_user_input:
            # Strip from the master registry too, not just the active view:
            # all_tools is what a later /toolset switch re-filters from, so
            # dropping it only from config.tools would let get_user_input
            # reappear on the next set change and hang a headless run.
            self.config.tools = [t for t in self.config.tools if t.get("name") != "get_user_input"]
            self.config.all_tools = [
                t for t in self.config.all_tools if t.get("name") != "get_user_input"
            ]
        self.api: Backend = create_backend(self.config)
        _aliases = MODEL_ALIASES.get(self.api.backend_name, {})
        if self.config.model in _aliases:
            self.config.model = _aliases[self.config.model]
        elif not self.config.model and _aliases:
            _default_alias = "sonnet" if self.api.backend_name in ("bedrock", "aws") else "elephant" if self.api.backend_name == "openrouter" else "sonnet"
            self.config.model = _aliases.get(_default_alias) or next(iter(_aliases.values()))
        self.session_cost: float = 0.0
        # Interactive top-level sessions. The active session owns the live
        # `messages` / `context_mgr` / `system_mode` / `_undo_history`, exposed
        # below as properties so the whole conversation loop stays agnostic of
        # which session it is operating on. Session "0" ("main") is the
        # original primary and can never be closed.
        self.sessions = SessionManager(ContextManager(self.config, self.api))
        # Archived conversations, addressed by short id. Startup no longer
        # replays history implicitly — you begin fresh and restore on request
        # (`/conversations restore <id>`), so nothing is loaded here.
        self.conversations = ConversationStore(self.config.data_root / "conversations")
        # Id of the archive entry the active session is being written back to,
        # so repeated autosaves update one entry instead of spawning many.
        self._active_conversation_id: str | None = None
        self.tool_executor = ToolExecutor(self)
        # Interactive terminal approver for gated permission mode. The TUI
        # replaces this with its modal approver; non-interactive contexts
        # (allow_user_input=False) leave it None so gated calls fail closed.
        if allow_user_input:
            self.tool_executor.permissions.approver = self._terminal_approver
        # Multi-agent orchestration: leader-dispatched parallel subagents
        self.orchestrator = AgentOrchestrator(self)
        # Surface any tools.json <-> handler-registry mismatches at startup
        # rather than at tool-call time.
        self.tool_executor.validate_tool_registry()
        self.config.ensure_dirs()
        # Structured JSONL session tracer (.ryu/trace/session_*.jsonl)
        self.tracer = SessionTracer(self.config.data_root / "trace")
        self.tracer.emit(
            "session_start",
            backend=self.api.backend_name,
            model=self.config.model,
            max_context=self.config.max_context_token_count,
        )
        # Persistent memory store (key/value scratchpad)
        self.memory = MemoryStore(self.config.data_root)
        # Structured project metadata store (typed, provenance-aware)
        self.metadata = MetadataStore(Path.cwd())
        # System-prompt file cache (invalidated by mtime)
        self._system_prompt_cache: str | None = None
        self._system_prompt_mtime: float = 0.0
        # Cache the initial mode by building the system prompt once
        self._build_system_prompt()

        # ── Active package tracking ────────────────────────────────────
        # Populated by _apply_package(); None means no package active yet.
        self.active_package: str | None = None

        # Apply default_package if configured
        if self.config.default_package:
            pkg = self.config.packages.get(self.config.default_package)
            if pkg:
                self._apply_package(pkg)
                log.info("Loaded default package '%s'", pkg.name)
            else:
                log.warning(
                    "default_package '%s' not found in packages config",
                    self.config.default_package,
                )

    # ── active-session delegation ──────────────────────────────────────
    # `messages`, `context_mgr`, `system_mode` and `_undo_history` live on the
    # active Session. The entire conversation loop reads/writes these as plain
    # attributes; the property setters keep them routed to the active session,
    # so `self.messages = []` (clear/compact/focus) mutates only that session.
    @property
    def messages(self) -> list[dict[str, Any]]:
        return self.sessions.active.messages

    @messages.setter
    def messages(self, value: list[dict[str, Any]]) -> None:
        self.sessions.active.messages = value

    @property
    def context_mgr(self) -> ContextManager:
        return self.sessions.active.context_mgr

    @context_mgr.setter
    def context_mgr(self, value: ContextManager) -> None:
        self.sessions.active.context_mgr = value

    @property
    def system_mode(self) -> str:
        return self.sessions.active.system_mode

    @system_mode.setter
    def system_mode(self, value: str) -> None:
        self.sessions.active.system_mode = value

    @property
    def _undo_history(self) -> dict[str, list[str]]:
        return self.sessions.active.undo_history

    @_undo_history.setter
    def _undo_history(self, value: dict[str, list[str]]) -> None:
        self.sessions.active.undo_history = value

    # ── session management ─────────────────────────────────────────────
    def new_session(self, name: str | None = None):
        """Spawn a new interactive top-level session with its own context.

        Does NOT switch to it — the caller (TUI) decides when to switch so it
        can snapshot the current scrollback first.
        """
        return self.sessions.create(ContextManager(self.config, self.api), name=name)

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
                lines.append(
                    f"  {mark} {s['id']}: {s['name']}{tag} — "
                    f"{s['messages']} msgs, ~{s['tokens']:,} tok"
                )
            return "\n".join(lines)
        if sub in ("new", "spawn"):
            sess = self.new_session(name=rest or None)
            self.sessions.switch(sess.id)
            return f"Created and switched to session '{sess.id}' ({sess.name})."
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

    # ── conversation archive ──────────────────────────────────────────
    def save_conversation(self, name: str = "", scrollback: list | None = None) -> str | None:
        """Archive the active session, updating its existing entry if any."""
        sess = self.sessions.active
        records = scrollback if scrollback is not None else sess.scrollback
        try:
            tokens = self.api.count_tokens_estimate(self.messages)
        except Exception:
            tokens = 0
        conv_id = self.conversations.save(
            messages=self.messages,
            scrollback=records if isinstance(records, list) else [],
            conv_id=self._active_conversation_id,
            name=name,
            session_name=sess.name,
            tokens=tokens,
        )
        if conv_id:
            self._active_conversation_id = conv_id
        return conv_id

    def restore_conversation(self, ref: str) -> tuple[bool, str]:
        """Load an archived conversation into the ACTIVE session.

        Restores both halves of the state: ``messages`` (so the model actually
        remembers the conversation) and ``scrollback`` (so the front-end can
        repaint it). The caller is responsible for the repaint.
        """
        conv = self.conversations.load(ref)
        if conv is None:
            return False, f"No conversation '{ref}'. Try /conversations list."
        # Archive whatever is currently in the session before overwriting it,
        # so restoring never silently destroys unsaved work.
        if self.messages:
            self.save_conversation()
        sess = self.sessions.active
        self.messages = list(conv.messages)
        sess.scrollback = list(conv.scrollback)
        self._active_conversation_id = conv.meta.id
        # The context manager's eviction bookkeeping describes the old
        # conversation; rebuild it against the restored one.
        try:
            self.context_mgr = ContextManager(self.config, self.api)
        except Exception:
            pass
        return True, (
            f"Restored conversation {conv.meta.id} "
            f"({conv.meta.label()}) — {len(conv.messages)} messages."
        )

    def _cmd_conversation(self, arg: str) -> str:
        """`/conversations` — list / restore / save / rename / delete archives."""
        parts = arg.split(None, 1)
        sub = parts[0].lower() if parts else "list"
        rest = parts[1].strip() if len(parts) > 1 else ""
        # Bare `/conversations 3` is a restore — the common case deserves the
        # short spelling rather than requiring the verb.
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
                    f" {mark} {m.id:>3}  {m.when()}  ({m.age():>3} ago)  "
                    f"{m.message_count:>3} msgs  ~{m.tokens:,} tok"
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

        from . import commands as cmdreg
        return cmdreg.help_text("conversations")

    # ── cost tracking ─────────────────────────────────────────────────
    def _emit_trace(self, kind: str, **fields: Any) -> None:
        """Defensive trace emit — tolerates partially constructed instances
        (tests, crashover) where the tracer is not yet attached."""
        tracer = getattr(self, "tracer", None)
        if tracer is not None:
            tracer.emit(kind, **fields)

    def _trace_api(self, resp: dict[str, Any], duration_s: float) -> None:
        """Emit one api_call trace event from a backend response."""
        try:
            usage = resp.get("usage", {}) or {}
            cost = resp.get("cost", {}) or {}
            # Cache counts live under `cost` (normalised there by every
            # backend's _to_ryu_response), NOT under the raw `usage` echo.
            # Reading them from `usage` is why /stats reported a 0% hit rate
            # across 1,219 recorded calls while caching was in fact working —
            # the metric was structurally blind, not the cache broken.
            # `usage` is still checked first so any backend that does surface
            # the native Anthropic field names keeps working.
            self._emit_trace(
                "api_call",
                duration_s=round(duration_s, 2),
                input_tokens=usage.get("input_tokens", 0),
                output_tokens=usage.get("output_tokens", 0),
                cache_read_tokens=(
                    usage.get("cache_read_input_tokens") or cost.get("cache_read", 0) or 0
                ),
                cache_write_tokens=(
                    usage.get("cache_creation_input_tokens") or cost.get("cache_write", 0) or 0
                ),
                stop_reason=resp.get("stop_reason", ""),
                cost=round((resp.get("cost", {}) or {}).get("total_cost", 0.0), 6),
            )
        except Exception:
            log.debug("trace api emit failed", exc_info=True)

    def _record_cost(self, resp: dict[str, Any]) -> None:
        cost = resp.get("cost", {})
        if cost:
            self.session_cost += cost.get("total_cost", 0.0)
            return
        usage = resp.get("usage", {})
        if usage:
            input_tokens = usage.get("input_tokens", 0)
            output_tokens = usage.get("output_tokens", 0)
            if input_tokens or output_tokens:
                estimated_cost = (input_tokens * 0.5 + output_tokens * 1.5) / 1_000_000
                self.session_cost += estimated_cost

    # ── system mode ────────────────────────────────────────────────────
    def get_system_mode(self) -> str:
        return self.system_mode

    def get_system_mode_display(self) -> str:
        mode_path = Path.cwd() / ".ryu" / "system_mode.txt"
        if self.system_mode == "custom" and mode_path.exists():
            content = mode_path.read_text().strip()
            if content.startswith("custom:"):
                domain = content[7:][:12]
                return f"custom:{domain}"
        return self.system_mode

    # ── slash command handling ─────────────────────────────────────────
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
            return (
                f"Unknown command '/{res.token}'.\n{hint}\n"
                "Use /help for the grouped command list."
            ).replace("\n\n", "\n")

        cmd = res.command
        handler = getattr(self, cmd.handler, None)
        if handler is None:
            return (
                f"Command /{cmd.name} is registered but its handler "
                f"'{cmd.handler}' is missing — this is a ryu bug."
            )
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

        transcript_path = self.config.data_root / "autodrive" / (
            datetime.now().strftime("%Y%m%d-%H%M%S") + ".md"
        )
        result = run_auto_drive(
            self, goal, max_rounds=max_rounds, use_tools=True,
            on_turn=_on_turn, transcript_path=transcript_path,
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

        cmd = cmdreg.get("model")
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

        if not arg:
            from .backends import BedrockBackend, CompatBackend
            if isinstance(self.api, BedrockBackend):
                return (
                    f"Current model: {self.config.model}\n"
                    f"Full model ID: {self.api.build_model_id()}\n"
                    f"Provider: {self.api.provider} | Geo: {self.api.geo} | Region: {self.api.region}"
                )
            if isinstance(self.api, CompatBackend):
                p = self.api.provider
                return (
                    f"Current model: {self.config.model}\n"
                    f"Provider: {p.name} ({p.label})  endpoint {p.base_url}\n"
                    f"Price hint: ${p.price_in:g}/${p.price_out:g} per Mtok"
                )
            return f"Current model: {self.config.model} (backend: {self.api.backend_name})"
        arg = arg.strip()
        backend_key = self.api.backend_name
        aliases = MODEL_ALIASES.get(backend_key, {})

        # ── cross-namespace repair ────────────────────────────────────
        # `claude-code`, `openrouter`, `kimi` etc. name a BACKEND or a
        # PACKAGE, not a model. Setting config.model to one of those used to
        # "succeed" here and then fail at API-call time with an opaque
        # provider error. Intent is unambiguous, so act on it and say so
        # rather than storing a value we know is wrong.
        if arg not in aliases:
            redirect = self._model_arg_redirect(arg)
            if redirect is not None:
                return redirect

        if arg in aliases:
            resolved = aliases[arg]
            self.config.model = resolved
            from .backends import BedrockBackend
            if isinstance(self.api, BedrockBackend):
                return f"Model set to {resolved} (alias '{arg}')\nFull ID: {self.api.build_model_id()}"
            return f"Model set to {resolved} (alias '{arg}', backend: {backend_key})"
        self.config.model = arg
        from .backends import BedrockBackend
        if isinstance(self.api, BedrockBackend):
            return f"Model set to {arg}\nFull ID: {self.api.build_model_id()}"
        return f"Model set to {arg} (raw, backend: {backend_key})"

    def _cmd_models(self, arg: str = "") -> str:
        backend_key = self.api.backend_name

        # For openrouter: rich sub-commands
        from .backends import OpenRouterBackend
        if backend_key == "openrouter" and isinstance(self.api, OpenRouterBackend):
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
                # Treat as a search query
                results = reg.search(arg)
                if not results:
                    return f"No models matching '{arg}'."
                lines = [f"Models matching '{arg}' ({len(results)}):"]
                for m in results[:25]:
                    lines.append("  " + reg.format_model_line(m.id, m.id == self.config.model))
                if len(results) > 25:
                    lines.append(f"  ... and {len(results) - 25} more")
                return "\n".join(lines)

            # Default: show aliases with metadata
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

        # Non-openrouter backends – simple alias list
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
        from .providers import get_provider

        key = arg.strip().lower()

        # 1. A backend name → switch backend, keep the current tier.
        backend_tokens = {
            "openrouter": "openrouter", "or": "openrouter",
            "google": "google", "gemini": "google",
            "bedrock": "bedrock", "aws": "bedrock",
            "anthropic-aws": "anthropic-aws", "anthropic_aws": "anthropic-aws",
            "claude-code": "claude-code", "claude_code": "claude-code", "cc": "claude-code",
            "compat": "compat", "openai-compat": "compat",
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

        # 2. A package name → activate the bundle (backend + model + routing).
        if key in self.config.packages:
            result = self._cmd_package(key)
            return (
                f"'{arg}' is a package, not a model — activating it instead.\n\n{result}"
            )

        # 3. A compat provider name → tell them the two-step, do not guess.
        provider = get_provider(key)
        if provider is not None:
            return (
                f"'{arg}' is a provider ({provider.label}), not a model.\n"
                f"  /backend compat        then  /provider {provider.name}\n"
                f"  or, in one step:       /package {key} (if defined)\n"
                f"Its default model is {provider.default_model}."
            )

        return None

    def _cmd_model_info(self, model_id: str) -> str:
        """Full card for one model: pricing, context, modality, tool support."""
        from .backends import OpenRouterBackend

        model_id = model_id.strip()
        aliases = MODEL_ALIASES.get(self.api.backend_name, {})
        resolved = aliases.get(model_id, model_id)
        lines = [f"{resolved}"]
        if resolved != model_id:
            lines[0] += f"   (alias '{model_id}')"

        if isinstance(self.api, OpenRouterBackend):
            reg = self.api.registry
            m = next((x for x in reg.models if x.id == resolved), None)
            if m is None:
                matches = reg.search(model_id)[:5]
                if matches:
                    return (
                        f"No exact model '{resolved}'. Closest:\n  "
                        + "\n  ".join(x.id for x in matches)
                    )
                return f"No model matching '{model_id}'."
            lines.append(f"  context     {getattr(m, 'context_length', '?'):,}" if isinstance(getattr(m, "context_length", None), int) else "  context     ?")
            price_in = getattr(m, "prompt_price", None)
            price_out = getattr(m, "completion_price", None)
            if price_in is not None:
                lines.append(f"  price       ${price_in * 1e6:.3f} in / ${(price_out or 0) * 1e6:.3f} out per Mtok")
            lines.append(f"  active      {'yes' if resolved == self.config.model else 'no'}")
            return "\n".join(lines)

        from .config import ANTHROPIC_AWS_PRICING
        pricing = ANTHROPIC_AWS_PRICING.get(resolved)
        if pricing:
            lines.append(
                f"  price       ${pricing['input']:g} in / ${pricing['output']:g} out per Mtok"
            )
            lines.append(
                f"  cache       ${pricing['cache_read']:g} read / ${pricing['cache_write']:g} write per Mtok"
            )
        lines.append(f"  backend     {self.api.backend_name}")
        lines.append(f"  active      {'yes' if resolved == self.config.model else 'no'}")
        return "\n".join(lines)

    def _cmd_backend(self, arg: str) -> str:
        arg = arg.strip()
        if arg.lower() in ("list", "ls"):
            return self._cmd_backends()
        if not arg:
            return f"Current backend: {self.api.backend_name}"
        old_backend = self.api.backend_name
        old_model = self.config.model
        old_aliases = MODEL_ALIASES.get(old_backend, {})
        # Find which tier alias (e.g. "sonnet") the current model corresponds to
        current_alias = next((a for a, m in old_aliases.items() if m == old_model), None)
        # Save live objects so recovery never needs to call create_backend again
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
            # Preserve the same tier in the new backend (e.g. sonnet → sonnet)
            self.config.model = new_aliases[current_alias]
        elif new_aliases:
            _default_alias = "sonnet" if new_backend_key in ("bedrock", "aws") else "elephant" if new_backend_key == "openrouter" else "sonnet"
            self.config.model = new_aliases.get(_default_alias) or next(iter(new_aliases.values()))
        return (
            f"Backend switched to {new_backend_key}\n"
            f"Model: {self.config.model}"
        )

    def _cmd_backends(self, arg: str = "") -> str:
        """Backend list annotated with auth status, so the answer to "why did
        that fail" is visible before the call rather than after."""
        import os

        descriptions = {
            "anthropic-aws": "Anthropic native API (workspace key)",
            "claude-code":   "Anthropic via Claude Pro/Max subscription OAuth",
            "bedrock":       "AWS Bedrock Converse API",
            "google":        "Gemini via OpenAI-compatible shim",
            "openrouter":    "OpenRouter aggregator (incl. free tier)",
            "compat":        "Any OpenAI-compatible endpoint (see /provider list)",
        }
        auth = {
            "anthropic-aws": bool(self.config.anthropic_api_key or os.environ.get("ANTHROPIC_API_KEY")),
            "claude-code":   bool(self.config.claude_code_oauth_token or (Path.home() / ".claude" / ".credentials.json").exists() or os.environ.get("CLAUDE_CODE_OAUTH_TOKEN")),
            "bedrock":       bool(self.config.bedrock_api_key or self.config.aws_access_key_id or os.environ.get("AWS_ACCESS_KEY_ID")),
            "google":        bool(self.config.google_api_key or self.config.google_api_keys or os.environ.get("GOOGLE_API_KEY")),
            "openrouter":    bool(self.config.openrouter_api_key or os.environ.get("OPENROUTER_API_KEY")),
            "compat":        bool(getattr(self.config, "compat_api_keys", None)) or any(
                os.environ.get(v) for v in
                ("MOONSHOT_API_KEY", "DEEPSEEK_API_KEY", "ZAI_API_KEY", "GROQ_API_KEY")
            ),
        }
        lines = ["Backends:", ""]
        for name in BACKEND_NAMES:
            marker = "→" if name == self.api.backend_name else " "
            state = "✓" if auth.get(name) else "✗"
            lines.append(f"{marker} {state} {name:<14} {descriptions.get(name, '')}")
        lines.append("")
        lines.append("✓ credentials found   ✗ not configured   → active")
        lines.append("Switch with /backend <name>; /provider list for compat endpoints.")
        return "\n".join(lines)

    def _cmd_provider(self, arg: str) -> str:
        """``/provider`` — Bedrock model-vendor prefix, or compat endpoint.

        The two backends mean different things by "provider", and the command
        dispatches on the live backend rather than making the user remember
        which spelling applies where.
        """
        import os

        from .backends import BedrockBackend, CompatBackend
        from .providers import (
            format_provider_detail,
            format_provider_table,
            get_provider,
            provider_names,
        )

        arg = arg.strip()

        if isinstance(self.api, CompatBackend) or arg.lower() in ("list", "ls") or get_provider(arg):
            def _has_key(env: str) -> bool:
                keys = getattr(self.config, "compat_api_keys", None) or {}
                if isinstance(keys, dict) and any(keys.get(k) for k in (env,)):
                    return True
                return bool(os.environ.get(env, ""))

            active = self.api.provider.name if isinstance(self.api, CompatBackend) else ""
            if not arg or arg.lower() in ("list", "ls"):
                return format_provider_table(active=active, key_lookup=_has_key)

            p = get_provider(arg)
            if p is None:
                return (
                    f"Unknown provider '{arg}'.\n"
                    f"Available: {', '.join(provider_names())}"
                )
            # Naming a provider while already on compat switches to it.
            if isinstance(self.api, CompatBackend):
                old = self.api.provider.name
                self.config.provider = p.name
                self.config.model = p.default_model
                try:
                    self.api = create_backend(self.config)
                    self.context_mgr = ContextManager(self.config, self.api)
                except (ValueError, ImportError) as e:
                    self.config.provider = old
                    return f"Failed to switch provider: {e}"
                return (
                    f"Provider switched to {p.name} ({p.label}).\n"
                    f"Model: {self.config.model}\n"
                    f"Endpoint: {p.base_url}"
                )
            return (
                format_provider_detail(p, _has_key(p.env_var))
                + "\n\nSwitch to it with:  /backend compat  then  /provider "
                + p.name
            )

        if not isinstance(self.api, BedrockBackend):
            return (
                "Provider applies to the Bedrock backend (model-ID vendor) and "
                "the compat backend (endpoint selection).\n"
                "Use /provider list to see the compat provider table."
            )
        be = self.api
        if not arg:
            return f"Current provider: {be.provider}\nFull model ID: {be.build_model_id()}"
        be.provider = arg
        return f"Provider set to {arg}\nFull model ID: {be.build_model_id()}"

    def _cmd_route(self, arg: str) -> str:
        """``/route`` — unified geo/region/rotation control.

        Previously three separate top-level commands (``/geo``, ``/region``,
        and rotation hidden inside ``/region rotate``) that all did one thing:
        decide where the request lands. Old spellings still work as aliases.
        """
        from . import commands as cmdreg

        cmd = cmdreg.get("route")
        sub, rest = cmdreg.resolve_sub(cmd, arg)

        if sub == "geo":
            return self._cmd_geo(rest)
        if sub == "region":
            return self._cmd_region(rest)
        if sub == "rotate":
            return self._cmd_region("rotate")

        from .backends import BedrockBackend
        if not isinstance(self.api, BedrockBackend):
            return (
                f"Routing is Bedrock-only; active backend is "
                f"{self.api.backend_name}.\n"
                "Use /backend bedrock to enable geo/region routing."
            )
        be = self.api
        return (
            f"Routing:\n"
            f"  geo     {be.geo}   (options: {', '.join(BEDROCK_GEOGRAPHIES)})\n"
            f"  region  {be.region}\n"
            f"  full ID {be.build_model_id()}\n\n"
            "  /route geo <g> | /route region <r> | /route region list | /route rotate"
        )

    def _cmd_geo(self, arg: str) -> str:
        from .backends import BedrockBackend
        if not isinstance(self.api, BedrockBackend):
            return "Geography setting is only available for the Bedrock backend."
        be = self.api
        if not arg:
            return (
                f"Current geography: {be.geo}\n"
                f"Available: {', '.join(BEDROCK_GEOGRAPHIES)}\n"
                f"Full model ID: {be.build_model_id()}"
            )
        if arg not in BEDROCK_GEOGRAPHIES:
            return f"Unknown geography '{arg}'. Available: {', '.join(BEDROCK_GEOGRAPHIES)}"
        be.geo = arg
        return f"Geography set to {arg}\nFull model ID: {be.build_model_id()}"

    def _cmd_region(self, arg: str) -> str:
        from .backends import BedrockBackend
        if not isinstance(self.api, BedrockBackend):
            return "Region setting is only available for the Bedrock backend."
        be = self.api
        current_region = be.region
        current_geo = be.geo
        if not arg:
            return (
                f"Current region: {current_region}\n"
                f"Current geo: {current_geo}\n"
                f"Available regions: {', '.join(BEDROCK_REGIONS)}\n"
                f"Full model ID: {be.build_model_id()}"
            )
        if arg == "list":
            lines = ["Bedrock regions:"]
            for r in be._regions:
                marker = " ← active" if r == current_region else ""
                lines.append(f"  {r}{marker}")
            lines.append(f"\nGeography: {current_geo}")
            lines.append(f"Full model ID: {be.build_model_id()}")
            return "\n".join(lines)
        if arg == "rotate":
            new_region, new_geo, new_model_id = be._rotate_on_throttle()
            return (
                f"Rotated: region={new_region} geo={new_geo}\n"
                f"Full model ID: {new_model_id}\n"
                f"(was: region={current_region} geo={current_geo})"
            )
        if arg in BEDROCK_REGIONS or arg.startswith(("us-", "eu-", "ap-")):
            be.region = arg
            return f"Region set to {arg}\nFull model ID: {be.build_model_id()}"
        return (
            f"Unknown region '{arg}'.\n"
            f"Available: {', '.join(BEDROCK_REGIONS)}\n"
            f"  /region              Show current region\n"
            f"  /region <region>     Set region (e.g., us-east-2)\n"
            f"  /region list         List all regions\n"
            f"  /region rotate       Force rotate geo/region"
        )

    # ── package commands ───────────────────────────────────────────────

    def _apply_package(self, pkg: Package) -> str:
        """Apply a Package's settings to the live config + backend.

        Returns a multi-line status string describing what changed.
        """
        lines: list[str] = [f"Package '{pkg.name}' applied:"]

        # ── Backend switch (must happen first so model aliases resolve correctly) ──
        if pkg.backend and pkg.backend != self.api.backend_name:
            result = self._cmd_backend(pkg.backend)
            lines.append(f"  {result.splitlines()[0]}")  # first line of backend switch msg

        # ── Provider (Bedrock-only) ───────────────────────────────────────────────
        if pkg.provider:
            from .backends import BedrockBackend
            if isinstance(self.api, BedrockBackend):
                self.api.provider = pkg.provider
                self.config.provider = pkg.provider
                lines.append(f"  provider → {pkg.provider}")

        # ── Geo (Bedrock-only) ────────────────────────────────────────────────────
        if pkg.geo:
            from .backends import BedrockBackend
            if isinstance(self.api, BedrockBackend):
                from .config import BEDROCK_GEOGRAPHIES
                if pkg.geo in BEDROCK_GEOGRAPHIES:
                    self.api.geo = pkg.geo
                    self.config.geo = pkg.geo
                    lines.append(f"  geo      → {pkg.geo}")
                else:
                    lines.append(f"  geo      → '{pkg.geo}' invalid (ignored)")

        # ── Region (Bedrock-only) ─────────────────────────────────────────────────
        if pkg.region:
            from .backends import BedrockBackend
            if isinstance(self.api, BedrockBackend):
                self.api.region = pkg.region
                self.config.aws_region = pkg.region
                lines.append(f"  region   → {pkg.region}")

        # ── Model (resolved via alias table for current backend) ──────────────────
        if pkg.model:
            result = self._cmd_model(pkg.model)
            lines.append(f"  {result.splitlines()[0]}")

        # ── max_tokens override ───────────────────────────────────────────────────
        if pkg.max_tokens:
            self.config.max_tokens = pkg.max_tokens
            lines.append(f"  max_tokens → {pkg.max_tokens}")

        # ── Tool set ──────────────────────────────────────────────────────────────
        # Applied last: it depends on nothing above, and putting it here means
        # the reported tool count reflects the fully-switched backend (which can
        # itself add or drop tools).
        if pkg.tool_set:
            from . import toolsets

            self.config.apply_tool_set(pkg.tool_set)
            self.tool_executor._rebuild_tool_def_index()
            n = len(self.config.tools)
            saved = toolsets._pct_saved(self.config.tools, self.config.all_tools or self.config.tools)
            lines.append(f"  tool_set → {toolsets.canonical(pkg.tool_set)} ({n} tools, -{saved}% schema)")
            for w in self.config.tool_set_warnings:
                lines.append(f"  ⚠ {w}")

        # ── Show the resolved Bedrock model ID ────────────────────────────────────
        from .backends import BedrockBackend
        if isinstance(self.api, BedrockBackend):
            lines.append(f"  full ID  → {self.api.build_model_id()}")

        self.active_package = pkg.name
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
            return (
                "No package active.\n"
                "Use /package <name> to activate one.\n"
                "Use /packages to list available packages."
            )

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

    def _cmd_project(self, arg: str = "") -> str:
        arg = arg.strip()
        if arg.lower().startswith("type"):
            new_type = arg[4:].strip()
            from .config import PROJECT_TYPE_PRESETS
            if not new_type:
                return f"Project type: {self.config.project_type or '(not set)'}\nOptions: {', '.join(PROJECT_TYPE_PRESETS)}"
            if new_type not in PROJECT_TYPE_PRESETS:
                return f"Unknown type '{new_type}'. Options: {', '.join(PROJECT_TYPE_PRESETS)}"
            self.config.project_type = new_type
            cmds = self.config.get_effective_commands()
            return (
                f"Project type set to '{new_type}'.\n"
                f"  build {cmds['build']}\n  test  {cmds['test']}\n  run   {cmds['run']}"
            )
        cfg = self.config
        cmds = cfg.get_effective_commands()
        lines = ["Project config (.ryu/config.yml):"]
        lines.append(f"  name:  {cfg.project_name or '(not set)'}")
        lines.append(f"  type:  {cfg.project_type or '(not set)'}")
        lines.append("")
        lines.append("Commands (effective):")
        for cmd_name in ("build", "run", "test"):
            val = cmds.get(cmd_name, "")
            source = ""
            explicit = getattr(cfg, f"{cmd_name}_command", "")
            if explicit:
                source = " [config]"
            elif cfg.project_type and val:
                source = f" [preset:{cfg.project_type}]"
            lines.append(f"  {cmd_name:<6} {val or '(not set)'}{source}")
        lines.append("")
        lines.append("Available project types:")
        from .config import PROJECT_TYPE_PRESETS
        for pt in PROJECT_TYPE_PRESETS:
            lines.append(f"  {pt}")
        lines.append("")
        lines.append("Set in .ryu/config.yml:  project_type, project_name,")
        lines.append("  build_command, run_command, test_command")
        return "\n".join(lines)

    def _cmd_status(self, arg: str = "") -> str:
        ctx = self.api.count_tokens_estimate(self.messages)
        avail = self.config.max_context_token_count - self.config.max_response_token_count
        pct = (ctx / avail * 100) if avail > 0 else 0
        self.context_mgr.index_turns(self.messages)
        n_turns = len(self.context_mgr.turns)
        n_evicted = sum(1 for t in self.context_mgr.turns if t.evicted)
        lines = [
            f"backend: {self.api.backend_name}",
            f"model:   {self.config.model}",
        ]
        from .backends import BedrockBackend
        if isinstance(self.api, BedrockBackend):
            be = self.api
            lines.append(f"provider: {be.provider}")
            lines.append(f"geo:     {be.geo}")
            lines.append(f"region:  {be.region}")
            lines.append(f"full ID: {be.build_model_id()}")
        lines.extend([
            f"context: {ctx:,} / {avail:,} tokens ({pct:.1f}%)",
            f"turns:   {n_turns} ({n_evicted} evicted)",
            f"cost:    ${self.session_cost:.4f}",
            f"mode:    {self.get_system_mode_display()}",
        ])
        if self.active_package:
            lines.append(f"package: {self.active_package}")
        # ── Improvement #9: session tool-call stats ────────────────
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

    # ── freebie commands ──────────────────────────────────────────────

    def _cmd_free(self, arg: str, progress_callback=None) -> str:
        """``/free`` — the single namespace for zero/near-zero-cost access.

        Absorbs what used to be three overlapping surfaces: ``/free`` (ranked
        table), ``/freebie`` (session/blacklist status) and ``/models
        free|cheap`` (catalogue filters). One namespace, verb subcommands.
        """
        from . import commands as cmdreg

        cmd = cmdreg.get("free")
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

        # Default: the ranked table. A bare integer is a limit, not a model.
        try:
            from .freebie import FreeModelStore
        except ImportError as exc:
            return f"freebie package unavailable: {exc}"

        arg_stripped = (rest or arg).strip()
        store = FreeModelStore()
        store.load()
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
        try:
            from .freebie import FreeModelStore
        except ImportError as exc:
            return f"freebie package unavailable: {exc}"

        arg = arg.strip()
        if not arg:
            return "Usage: /free use <rank|model-id>   (see /free for the table)"
        store = FreeModelStore()
        store.load()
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
            f"Model set to {target.id}\n"
            f"  composite {target.composite_score:.1f}  "
            f"(quality {target.quality_score:.1f} / throughput {target.throughput_score:.1f} / "
            f"availability {target.availability_score:.1f})\n"
            f"  cost: $0.00 per Mtok"
        )

    def _cmd_free_cheap(self, arg: str) -> str:
        """Near-free *paid* models, ranked by input price.

        The honest framing free-tier tables miss: a model at $0.03/Mtok with
        real availability beats a $0 model that 429s every third call. This
        lists that band so the tradeoff is visible in one place.
        """
        from .backends import OpenRouterBackend

        if not isinstance(self.api, OpenRouterBackend):
            from .providers import PROVIDERS, provider_names
            rows = ["Cheapest configured providers ($/Mtok in/out):", ""]
            ranked = sorted(
                (PROVIDERS[n] for n in provider_names()),
                key=lambda p: (p.price_in, p.price_out),
            )
            for p in ranked:
                price = "free/local" if p.price_in == 0 and p.price_out == 0 else f"{p.price_in:g}/{p.price_out:g}"
                rows.append(f"  {p.name:<12} {price:<14} {p.default_model}")
            rows.append("")
            rows.append("Switch with:  /backend compat  then  /provider <name>")
            rows.append("For the OpenRouter catalogue, run /backend openrouter first.")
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
        """
        arg = arg.strip().lower()
        current = bool(getattr(self.config, "free_auto_failover", False))
        if not arg:
            state = "on" if current else "off"
            return (
                f"Free-model auto-failover: {state}\n"
                "  on  — 429/5xx/empty responses walk down the /free ranking\n"
                "  off — errors surface immediately\n"
                "Set with /free auto on|off"
            )
        if arg in ("on", "true", "yes", "enable"):
            self.config.free_auto_failover = True
            return (
                "Free-model auto-failover enabled. Failed models are "
                "session-blacklisted; /free reset clears the blacklist."
            )
        if arg in ("off", "false", "no", "disable"):
            self.config.free_auto_failover = False
            return "Free-model auto-failover disabled."
        return "Usage: /free auto [on|off]"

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
            from .backends import OpenRouterBackend
            from .freebie import FreeModelStore, refresh_free_models
        except ImportError as exc:
            return f"freebie package unavailable: {exc}"

        if not isinstance(self.api, OpenRouterBackend):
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
                # Fall back to print for CLI/REPL usage
                print(f"[freebie] {msg}")

        store = FreeModelStore()
        store.load()  # load existing blacklist + cached models
        ranked, summary = refresh_free_models(
            api_key,
            store=store,
            progress=_progress,
            skip_probe=False,
            force_reprobe_all=force_reprobe_all,
        )
        if not ranked:
            return f"Refresh failed: {summary}"
        return (
            f"{summary}\n"
            + store.format_table(limit=20, active_model=getattr(self.config, 'model', ''))
        )

    def _cmd_freebie(self, arg: str) -> str:
        """Show FreebieClient session status."""
        try:
            from .freebie import FreeModelStore
        except ImportError as exc:
            return f"freebie package unavailable: {exc}"

        sub = arg.strip().lower()
        store = FreeModelStore()
        store.load()

        if sub == "reset":
            store.clear_session_failures()
            return "Session blacklist cleared."

        ranked = store.get_ranked()
        failed = store.session_failures
        lines = [
            f"freebie status: {len(ranked)} models available, "
            f"{len(store.get_all_ranked()) - len(ranked)} session-blacklisted",
        ]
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
        lines.append("  /freebie reset    clear session blacklist")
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

    # ── context ────────────────────────────────────────────────────────

    def _cmd_context(self, arg: str) -> str:
        """``/context`` — one namespace for everything that shapes the window.

        Previously ``/context`` reported, ``/clear`` wiped, and compaction /
        eviction were reachable only as *tools* the model could call but the
        user could not. Same operations, one surface, both callers.
        """
        from . import commands as cmdreg

        cmd = cmdreg.get("context")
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
            targets = {"auto": 0.55, "aggressive": 0.40, "ultra": 0.30}
            before = self.api.count_tokens_estimate(self.messages)
            self.messages, freed = self.context_mgr.evict_auto_target(
                self.messages, target_pct=targets[strategy]
            )
            after = self.api.count_tokens_estimate(self.messages)
            return (
                f"Evicted with strategy '{strategy}': "
                f"{before:,} → {after:,} tokens (freed ~{freed:,})."
            )
        if sub == "compact":
            return (
                "Compaction is model-driven — it needs a summary only the model "
                "can write.\nAsk the agent to compact, or let auto-compaction "
                "fire at the configured threshold.\nUse /context evict for an "
                "immediate, deterministic reduction instead."
            )
        return self.context_mgr.get_context_report(self.messages)

    def _cmd_context_budget(self) -> str:
        """Token budget and cache posture — the numbers that decide cost."""
        cfg = self.config
        used = self.api.count_tokens_estimate(self.messages)
        avail = cfg.max_context_token_count - cfg.max_response_token_count
        pct = (used / avail * 100) if avail > 0 else 0.0
        bar_width = 32
        filled = int(bar_width * min(pct, 100) / 100)
        bar = "█" * filled + "░" * (bar_width - filled)
        lines = [
            "Context budget",
            f"  [{bar}] {pct:.1f}%",
            f"  used              {used:,}",
            f"  usable window     {avail:,}",
            f"  reserved output   {cfg.max_response_token_count:,}",
            f"  hard limit        {cfg.max_context_token_count:,}",
            f"  compaction budget {cfg.max_compaction_token_count:,}",
            "",
            "Injection budgets",
            f"  memory            {cfg.memory_inject_token_budget:,} tok / "
            f"{cfg.memory_inject_max_entries} entries max",
            "",
            "Prompt cache",
            f"  enabled           {'yes' if cfg.prompt_cache else 'no'}",
        ]
        if cfg.prompt_cache:
            lines.append("  breakpoints       system prefix, tool schema, moving tail")
            lines.append("  effect            repeat prefixes bill at ~10% of input rate")
        else:
            lines.append("  warning           caching off — every turn rebills the full prefix")
        headroom = avail - used
        if headroom > 0:
            lines.append("")
            lines.append(f"Headroom: ~{headroom:,} tokens before auto-eviction pressure.")
        else:
            lines.append("")
            lines.append("OVER BUDGET — run /context evict aggressive.")
        return "\n".join(lines)

    # ── reasoning ──────────────────────────────────────────────────────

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
            if self.api.backend_name in ("anthropic-aws", "claude-code"):
                lines.append("  → extended thinking `budget_tokens`")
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
            # Coerce to the nearest level for enum-only providers, but keep
            # the exact number for providers that accept one.
            level = min(THINK_LEVELS, key=lambda lv: abs(THINK_BUDGETS[lv] - budget))
            self.config.reasoning_effort = level
            self.config.thinking_budget_tokens = budget
            return (
                f"Thinking budget set to {budget:,} tokens "
                f"(nearest level '{level}' for enum-only providers)."
            )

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

    # ── cost ───────────────────────────────────────────────────────────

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
        tokens = self.api.count_tokens_estimate(self.messages)

        if arg == "rate":
            return self._cmd_cost_rate(tokens)

        lines = [
            "Session cost",
            f"  total          ${self.session_cost:.4f}",
            f"  assistant turns {turns}",
        ]
        if turns:
            lines.append(f"  per turn       ${self.session_cost / turns:.4f}")
        lines.append(f"  context now    {tokens:,} tokens")
        lines.append(f"  model          {self.config.model} ({self.api.backend_name})")
        lines.append("")
        lines.append(self._cmd_cost_rate(tokens))
        return "\n".join(lines)

    def _cmd_cost_rate(self, tokens: int) -> str:
        """Marginal cost of the current model vs. cheaper tool-capable options."""
        from .config import ANTHROPIC_AWS_PRICING
        from .providers import PROVIDERS

        pricing = ANTHROPIC_AWS_PRICING.get(self.config.model)
        lines = ["Rate comparison (input $/Mtok, tool-capable only):"]
        if pricing:
            cur_in = pricing["input"]
            lines.append(f"  current  {self.config.model:<24} {cur_in:>8.2f}")
            cheaper = sorted(
                ((p.name, p.price_in, p.default_model) for p in PROVIDERS.values()
                 if p.tools and p.price_in < cur_in),
                key=lambda t: t[1],
            )[:4]
            for name, price, model in cheaper:
                label = "free" if price == 0 else f"{price:.2f}"
                saving = "∞" if price == 0 else f"{cur_in / price:.0f}x"
                lines.append(f"  {name:<8} {model:<24} {label:>8}   {saving} cheaper")
            if cheaper:
                lines.append("")
                lines.append(
                    "  A cheaper model is not a free lunch: weaker models emit more "
                    "malformed tool calls, which costs retries. Measure with "
                    "/status (tool error rate) before committing."
                )
        else:
            lines.append(f"  No pricing table for {self.config.model}.")
            lines.append("  /free cheap ranks the live catalogue by price.")
        return "\n".join(lines)

    # ── trace ──────────────────────────────────────────────────────────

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
            buf = self._trace_buffer = deque(maxlen=64)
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
            # Structured session-trace tail (every API + tool call with
            # timings), from the persistent JSONL tracer.
            n = int(rest) if rest.isdigit() else 30
            tracer = getattr(self, "tracer", None)
            if tracer is None:
                return "Session tracer unavailable."
            return tracer.format_trace(limit=max(1, min(n, 500)))
        if sub in ("last", "show", ""):
            if not buf:
                state = "enabled" if enabled else "disabled"
                return (
                    f"No trace records (tracing is {state}).\n"
                    "Run /trace on, then take a turn."
                )
            n = int(rest) if rest.isdigit() else 3
            recs = list(buf)[-n:]
            lines = [f"Last {len(recs)} of {len(buf)} traced call(s):", ""]
            for rec in recs:
                lines.append(f"  {rec.get('ts', '?')}  {rec.get('model', '?')}")
                lines.append(f"    latency      {rec.get('latency_ms', '?')} ms")
                lines.append(f"    tokens       in {rec.get('input_tokens', '?')} / out {rec.get('output_tokens', '?')}")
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
                    sys_text = system if isinstance(system, str) else json.dumps(system, default=str)
                    tools = tools_override if tools_override is not None else (ryu.config.tools or [])
                    ryu._trace_buffer.append({
                        "ts": datetime.now().strftime("%H:%M:%S"),
                        "model": ryu.config.model,
                        "backend": api.backend_name,
                        "latency_ms": int((_time.perf_counter() - started) * 1000),
                        "input_tokens": usage.get("input_tokens"),
                        "output_tokens": usage.get("output_tokens"),
                        "cache_read": usage.get("cache_read_input_tokens", 0),
                        "cache_write": usage.get("cache_creation_input_tokens", 0),
                        "system_hash": hashlib.sha256((sys_text or "").encode()).hexdigest()[:12],
                        "system_chars": len(sys_text or ""),
                        "tool_count": len(tools),
                        "message_count": len(messages),
                        "error": error,
                    })

        api.send_message = traced
        api._ryu_traced = True

    # ── agents ─────────────────────────────────────────────────────────

    def _cmd_agents(self, arg: str) -> str:
        """``/agents`` — observability for subagents and drive units.

        Agents were creatable by the model but invisible to the human, which
        is the wrong asymmetry for anything running unattended.
        """
        from . import commands as cmdreg

        cmd = cmdreg.get("agents")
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
            return (
                "No subagents. The model creates them with agent_create and "
                "runs them with agent_dispatch."
            )
        lines = [
            "Subagents:", "",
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

    def _cmd_stats(self, arg: str) -> str:
        """``/stats`` — session aggregates from the JSONL trace."""
        tracer = getattr(self, "tracer", None)
        if tracer is None:
            return "Session tracer unavailable."
        return tracer.format_stats()

    def _cmd_templates(self, arg: str) -> str:
        """``/templates`` — list templated agents."""
        from .agent_templates import format_template_table

        return format_template_table()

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
        return orch.handle_tool(
            "agent_run_template", {"template": template, "task": task}, caller_id=None
        )

    # ── ensemble ───────────────────────────────────────────────────────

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
            rest = arg[len("--models"):].strip()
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
                from .freebie import FreeModelStore
                store = FreeModelStore()
                store.load()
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

        def _ask(model: str) -> tuple[str, str]:
            import copy
            try:
                cfg = copy.copy(self.config)
                cfg.model = model
                backend = create_backend(cfg)
                # tools_override=[] keeps this strictly generative.
                resp = backend.send_message(messages, system=None, tools_override=[])
                text = "".join(
                    b.get("text", "") for b in resp.get("content", [])
                    if b.get("type") == "text"
                ).strip()
                return model, text or "(empty response)"
            except Exception as e:
                return model, f"(failed: {type(e).__name__}: {e})"

        if progress_callback:
            progress_callback(f"Querying {len(models)} models in parallel…")

        results: list[tuple[str, str]] = []
        with cf.ThreadPoolExecutor(max_workers=min(len(models), 6)) as pool:
            for model, text in pool.map(_ask, models):
                results.append((model, text))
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
        return "\n".join(lines).rstrip()

    # ── clear / danger ─────────────────────────────────────────────────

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
            answer = input(
                f"  [y]es once / [s]ession (allow '{request.session_grant}') / [N]o: "
            ).strip().lower()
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
                f"Active tool set: {active}  "
                f"({len(cfg.tools)}/{len(registry)} tools)",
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

        # Anything else is a set name to switch to.
        name = toolsets.canonical(verb)
        if toolsets._resolve_named(name, {t.get("name") for t in (cfg.all_tools or cfg.tools)}, custom) is None:
            known = ", ".join(toolsets.known_sets(custom))
            return f"Unknown tool set '{verb}'. Known: {known}"

        before = len(cfg.tools)
        warnings = cfg.apply_tool_set(name)
        saved = toolsets._pct_saved(cfg.tools, registry)
        # The executor caches a name→def index sized off config.tools; the
        # lazy rebuild only triggers on a length change, so force it here.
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
            pm.session_grants.add(rest)
            return f"Session grant added: {rest}  (persist with /permissions persist)"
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
        # Show current state
        mode = self.config.dangerous_commands
        mode_desc = {
            "allow": "execute everything without warning",
            "warn":  "print a warning but still execute",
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

    # ── reload ────────────────────────────────────

    def _cmd_memory(self, arg: str) -> str:
        """/memory [list | set key=value | get key | delete key | clear]"""
        parts = arg.strip().split(None, 1)
        sub = parts[0].lower() if parts else "list"
        rest = parts[1].strip() if len(parts) > 1 else ""

        if sub in ("", "list", "ls"):
            return self.memory.list_all()
        if sub == "get":
            if not rest:
                return "Usage: /memory get <key>"
            return self.memory.get(rest)
        if sub in ("search", "find"):
            if not rest:
                return "Usage: /memory search <query>"
            return self.memory.search(rest)
        if sub in ("pin", "unpin"):
            if not rest:
                return f"Usage: /memory {sub} <key>"
            result = self.memory.pin(rest, pinned=(sub == "pin"))
            self._build_system_prompt()
            return result
        if sub in ("delete", "rm", "del"):
            if not rest:
                return "Usage: /memory delete <key>"
            result = self.memory.delete(rest)
            self._build_system_prompt()
            return result
        if sub == "clear":
            result = self.memory.clear(scope=rest or "session")
            self._build_system_prompt()
            return result
        if sub == "set":
            # Accept "key=value" or "key value"
            if "=" in rest:
                k, _, v = rest.partition("=")
                key, value = k.strip(), v.strip()
            else:
                kv = rest.split(None, 1)
                if len(kv) < 2:
                    return "Usage: /memory set key=value"
                key, value = kv[0], kv[1]
            result = self.memory.set(key, value)
            self._build_system_prompt()
            return result
        # Unknown sub-command: fall through to set-style shorthand
        return f"Unknown /memory sub-command '{sub}'. Use: list, get, set, delete, clear"

    def _cmd_reload(self, arg: str = "") -> str:
        """Reinstall ryu from source then exec-replace the current process."""
        repo_dir = Path(__file__).parent.parent.resolve()
        pip = subprocess.run(
            [sys.executable, "-m", "pip", "install", "-e", "."],
            cwd=repo_dir, capture_output=True, text=True, timeout=120,
        )
        if pip.returncode != 0:
            return f"pip install failed — aborting reload:\n{pip.stderr.strip()}"
        # Re-exec the current process with the same arguments so the TUI
        # picks up the freshly-installed code.
        return ControlResult("__RELOAD__", ToolAction.RELOAD)

    # ── REPL ──────────────────────────────────────────────────────────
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
                cmd = line[len("! "):]
                try:
                    proc = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=120)
                    out = (proc.stdout or "") + (proc.stderr or "")
                    print(out.strip() if out.strip() else "(no output)")
                except subprocess.TimeoutExpired:
                    print("Error: Command timed out")
                except Exception as e:
                    print(f"Error running command: {e}")
                continue

            self.send_user_message(line)

    # ── project metadata / AI helpers ─────────────────────────────────
    def _load_project_metadata(self) -> str:
        # Reload from disk so external edits / tool writes are reflected.
        self.metadata = MetadataStore(Path.cwd())
        section = self.metadata.build_prompt_section()
        return ("\n" + section) if section else ""

    def _expand_task_with_ai(self, task: dict[str, Any]) -> str:
        task_id = task["id"]
        title = task.get("title", "Untitled")
        description = task.get("description", "")

        expand_prompt = (self.config.task_expand_prompt_template
            .replace("{{ task_id }}", str(task_id))
            .replace("{{ title }}", title)
            .replace("{{ description }}", description))

        try:
            resp = self.api.send_message(
                [{"role": "user", "content": [{"type": "text", "text": expand_prompt}]}],
                system="You are a task decomposition expert. Output only valid YAML as requested.",
                tools_override=[],  # plain text response — no tool calls
            )
        except Exception as e:
            return f"Error calling API for task expansion: {e}"

        response_text = ""
        for block in resp.get("content", []):
            if block.get("type") == "text":
                response_text += block.get("text", "")

        if not response_text.strip():
            return "Error: AI returned an empty response for task expansion. Try again."

        # Extract YAML — handle fenced blocks, bare YAML, or mixed prose
        yaml_text = response_text
        if "```yaml" in response_text:
            yaml_text = response_text.split("```yaml", 1)[1].split("```", 1)[0]
        elif "```" in response_text:
            yaml_text = response_text.split("```", 1)[1].split("```", 1)[0]
        yaml_text = yaml_text.strip()

        try:
            parsed = yaml.safe_load(yaml_text)
            if not isinstance(parsed, dict):
                return (
                    f"Error: AI response did not return a YAML mapping "
                    f"(got {type(parsed).__name__}). Raw response:\n{response_text}"
                )
            subtasks = parsed.get("subtasks", [])
        except yaml.YAMLError as e:
            return f"Error parsing AI response as YAML: {e}\n\nRaw response:\n{response_text}"

        if not subtasks:
            return "Error: AI generated no subtasks"

        tm = self.tool_executor.task_mgr
        created = []
        for i, st in enumerate(subtasks, 1):
            st_title = st.get("title", f"Subtask {i}")
            st_desc = st.get("description", "")
            st_atomic = st.get("atomic", True)
            st_id = f"{task_id}-{i}"
            tm.write_task_file(st_id, st_title, st_desc, st_atomic)
            created.append(f"  {st_id}: {st_title}")

        return f"Task {task_id} expanded into {len(created)} subtasks:\n" + "\n".join(created)

    def _generate_custom_system_prompt(self, project_desc: str, task_desc: str, domain: str) -> str:
        metadata_path = Path.cwd() / ".ryu" / "metadata.json"
        metadata = {}
        try:
            if metadata_path.exists():
                metadata = json.loads(metadata_path.read_text())
        except (json.JSONDecodeError, FileNotFoundError):
            pass

        meta_prompt = (self.config.custom_prompt_meta_template
            .replace("{{ domain }}", domain)
            .replace("{{ project_desc }}", project_desc)
            .replace("{{ task_desc }}", task_desc or "General project work")
            .replace("{{ metadata_json }}", json.dumps(metadata, indent=2) if metadata else "None"))

        try:
            resp = self.api.send_message(
                [{"role": "user", "content": [{"type": "text", "text": meta_prompt}]}],
                system="You are an expert prompt engineer. Generate only the requested system prompt, nothing else.",
                tools_override=[],  # plain text response — no tool calls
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

        tools_section = self.config.custom_prompt_tools_section_template
        full_prompt = custom_prompt + tools_section

        prompt_path = Path.cwd() / ".ryu" / "system_prompt.txt"
        prompt_path.parent.mkdir(parents=True, exist_ok=True)
        prompt_path.write_text(full_prompt)

        mode_path = Path.cwd() / ".ryu" / "system_mode.txt"
        mode_path.write_text(f"custom:{domain}")

        self.system_mode = "custom"
        # Invalidate the system-prompt cache so the new file is picked up immediately
        self._system_prompt_cache = None
        self._system_prompt_mtime = 0.0

        return f"Custom system prompt generated and saved to {prompt_path}. It will be used for all subsequent interactions in this project."

    def _focus_on_task(self, task: dict[str, Any], include_files: list[str], additional_context: str) -> str:
        task_id = task.get("id", "")
        title = task.get("title", "Untitled")
        description = task.get("description", "")
        priority = task.get("priority", "medium")
        atomic = task.get("atomic", False)
        blocked_by = task.get("blocked_by", [])

        metadata = self._load_project_metadata()

        lines = [
            f"[FOCUS TASK] Task {task_id}: {title}",
            f"\nPriority: {priority}",
            f"Atomic: {atomic}",
        ]
        if blocked_by:
            lines.append(f"Blocked by: {', '.join(blocked_by)}")
        lines.append(f"\nDescription:\n{description}")

        if metadata:
            lines.append(f"\n{metadata}")

        file_contents: list[str] = []
        for fp in include_files:
            p = Path(fp).expanduser()
            if p.exists():
                try:
                    content = p.read_text()
                    file_contents.append(f"--- {p} ---\n{content}")
                except Exception as e:
                    file_contents.append(f"--- {p} ---\nError reading file: {e}")
            else:
                file_contents.append(f"--- {p} ---\nFile not found")

        if file_contents:
            lines.append("\n## Included Files")
            lines.append("\n\n".join(file_contents))

        if additional_context:
            lines.append(f"\n## Additional Context\n{additional_context}")

        focus_message = "\n".join(lines)
        return ControlResult(
            f"__FOCUS_TASK__:{focus_message}", ToolAction.FOCUS_TASK, focus_message
        )

    def _read_custom_system_prompt(self, path: Path) -> str:
        """Return system_prompt.txt contents, using mtime-based cache to avoid
        redundant disk reads on every message in a long session."""
        mtime = path.stat().st_mtime
        if self._system_prompt_cache is None or mtime != self._system_prompt_mtime:
            self._system_prompt_cache = path.read_text()
            self._system_prompt_mtime = mtime
        return self._system_prompt_cache

    def _build_system_prompt(self) -> str:
        """Backward-compatible flat system prompt (stable body + volatile tail).

        Most callers want a single string; the cache-aware send path uses
        :meth:`_build_system_blocks` instead, which keeps the stable and
        volatile parts separate so a cache breakpoint can sit between them.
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
        change every turn — the live context-usage snapshot, the
        relevance-gated memory digest, and cross-agent advisories. It is
        small and deliberately placed *after* the cache breakpoint so it
        never invalidates the cached body.
        """
        custom_prompt_path = Path.cwd() / ".ryu" / "system_prompt.txt"

        is_first_message = not any(
            msg.get("role") == "assistant" for msg in self.messages
        )

        if custom_prompt_path.exists():
            base_system = self._read_custom_system_prompt(custom_prompt_path)
            self.system_mode = "custom"
        elif is_first_message and self.config.planner_prompt_template:
            base_system = self.config.planner_prompt_template
            self.system_mode = "plan"
        else:
            base_system = self.config.system_prompt_template or ""
            self.system_mode = "code"

        # ── stable substitutions (cacheable) ──────────────────────────────
        # NOTE: we deliberately do NOT inject a live timestamp or the live
        # token count into the cached body — both change every turn/second and
        # would bust the prompt cache on every request. The date alone is
        # stable within a session; the live token snapshot moves to the tail.
        base_system = base_system.replace("{{ current_datetime }}", datetime.now().strftime("%Y-%m-%d"))
        base_system = base_system.replace("{{ cwd }}", str(Path.cwd()))
        base_system = base_system.replace("{{ max_context_token_count }}", str(self.config.max_context_token_count))
        base_system = base_system.replace("{{ max_response_token_count }}", str(self.config.max_response_token_count))
        base_system = base_system.replace("{{ max_compaction_token_count }}", str(self.config.max_compaction_token_count))
        # Any legacy live-count placeholder left in a custom prompt: neutralise
        # it (point the model at the tail / context_status instead).
        base_system = base_system.replace("{{ context_token_count }}", "(see live status below)")

        metadata_section = self._load_project_metadata()
        base_system = base_system.replace("{{ project_metadata }}", metadata_section)
        base_system = base_system.replace("{{ project_commands }}", self._build_project_commands_section())

        # ── volatile tail (never cached) ──────────────────────────────────
        tail_parts: list[str] = []

        # Live context-usage snapshot — coarse so small per-turn drift does not
        # spam re-reads, but precise enough to steer eviction/compaction.
        ctx_tokens = self.api.count_tokens_estimate(self.messages)
        tail_parts.append(
            f"## Live Status\n- Current context token count: ~{ctx_tokens}"
        )

        # Relevance-gated, token-budgeted memory injection: only the memories
        # most salient + relevant to the *current* work enter context; the rest
        # stay on disk, recallable via `memory search`.
        query_text = self._recent_context_query()
        budget = getattr(self.config, "memory_inject_token_budget", 0) or 700
        max_entries = getattr(self.config, "memory_inject_max_entries", 0) or 24
        memory_section = self.memory.build_prompt_section(
            query_text, token_budget=budget, max_entries=max_entries,
        )
        if memory_section:
            tail_parts.append(memory_section)

        # Cross-agent advisories: a compact, token-bounded digest so the leader
        # stays aware of what subagents (and the user) are doing in the shared
        # source tree. Excludes the leader's own posts to avoid echo.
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
        stable, _volatile = self._build_system_parts()
        return [
            {"type": "text", "text": stable, "cache_control": {"type": "ephemeral"}},
        ]

    def messages_with_status(self) -> list[dict[str, Any]]:
        """``self.messages`` with the per-turn status tail appended.

        The tail (live token count, relevance-gated memory digest, cross-agent
        advisories) legitimately changes every turn. Kept in ``system`` it sat
        *inside* the cached prefix and forced a ~2,300-token cache re-write on
        every single request (measured; see ``_build_system_blocks``). Appended
        here instead it lands after the moving message-tail breakpoint, so the
        model still sees identical information while the prefix stays stable.

        Returns a shallow copy; ``self.messages`` is never mutated.
        """
        if not self.messages:
            return self.messages
        # Advisory only: the status tail is a nice-to-have, never a reason to
        # fail a send. Building it touches memory/orchestrator/token counting,
        # any of which can be absent (partially-constructed Ryu, stubbed test
        # double) or transiently raise. Degrade to the plain message list.
        try:
            _stable, volatile = self._build_system_parts()
        except Exception:
            log.debug("status tail unavailable; sending without it", exc_info=True)
            return self.messages
        if not volatile:
            return self.messages
        # Never append after an assistant turn holding tool_use blocks: the
        # very next message must carry the matching tool_results, and slipping
        # a status message in between would break the pairing invariant the
        # send path spends effort enforcing. In practice sends happen after a
        # user message or a tool_result, so this is belt-and-braces.
        last = self.messages[-1]
        if last.get("role") == "assistant":
            content = last.get("content")
            if isinstance(content, list) and any(
                isinstance(b, dict) and b.get("type") == "tool_use" for b in content
            ):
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

    def _recent_context_query(self, window: int = 6) -> str:
        """Derive a relevance query from the recent working context.

        Concatenates the text of the last *window* conversation messages plus
        the focused/active task title (if any) so memory retrieval is steered
        by what the agent is doing right now rather than the whole history.
        """
        chunks: list[str] = []
        for msg in self.messages[-window:]:
            content = msg.get("content", [])
            if isinstance(content, str):
                chunks.append(content)
            elif isinstance(content, list):
                for b in content:
                    if isinstance(b, dict) and b.get("type") == "text":
                        chunks.append(b.get("text", ""))
        task_title = getattr(self, "_focus_task_title", "") or ""
        if task_title:
            chunks.append(task_title)
        return " ".join(chunks)[-4000:]

    def _build_project_commands_section(self) -> str:
        """Build a compact project identity + commands section for the system prompt."""
        cmds = self.config.get_effective_commands()
        has_identity = self.config.project_type or self.config.project_name
        has_commands = any(cmds.values())

        if not has_identity and not has_commands:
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
            for cmd_name in ("build", "run", "test"):
                cmd_val = cmds.get(cmd_name, "")
                if cmd_val:
                    lines.append(f"- **{cmd_name}**: `{cmd_val}`  → use `{cmd_name}` tool")
                else:
                    lines.append(f"- **{cmd_name}**: *(not configured)*")

        return "\n".join(lines)

    # ── conversation loop ─────────────────────────────────────────────
    def send_user_message(
        self,
        text: str,
        max_turns: int | None = None,
        max_tool_calls: int | None = None,
        quiet: bool = False,
    ) -> TurnResult:
        """Run one user turn to completion, returning a :class:`TurnResult`.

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
            result.tool_errors = max(
                0, getattr(self.tool_executor, "_session_tool_errors", 0) - _err0
            )
            return result

        self.messages.append({"role": "user", "content": [{"type": "text", "text": text}]})
        self.messages, freed = self.context_mgr.auto_evict(self.messages)
        if freed:
            _emit(f"[context] Auto-evicted turns, freed ~{freed:,} tokens")
        # Unconditionally enforce the tool_use ↔ tool_result pairing invariant
        # before every send. auto_evict only sanitizes when it actually evicts,
        # so a turn orphaned by a prior interruption (exception mid-loop,
        # rollback, retry, crashover) could otherwise reach the API and trigger
        # a 400 "tool_use ids were found without tool_result blocks".
        self.messages = self.context_mgr._sanitize_tool_pairs(self.messages)
        try:
            augmented_system = self._build_system_blocks()
            _t0 = time.monotonic()
            resp = self.api.send_message(self.messages_with_status(), system=augmented_system)
            self._trace_api(resp, time.monotonic() - _t0)
            self._record_cost(resp)
            result.turns += 1
        except Exception as e:
            log.error("API error: %s", e)
            _emit(f"API error: {e}")
            result.error = str(e)
            return _done(StopReason.API_ERROR)

        te = self.tool_executor

        while True:
            assistant_content = resp.get("content", [])
            self.messages.append({"role": "assistant", "content": assistant_content})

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
            if not tool_uses:
                return _done(StopReason.END_TURN)
            if stop_reason in ("end_turn", "stop_sequence"):
                self.messages[-1] = {"role": "assistant", "content": [b for b in assistant_content if b.get("type") != "tool_use"]}
                if not self.messages[-1]["content"]:
                    self.messages[-1] = {"role": "assistant", "content": [{"type": "text", "text": ""}]}
                return _done(StopReason.END_TURN)

            # Tool-call cap: checked BEFORE executing this batch so the cap is
            # an upper bound on side effects, not a post-hoc observation.
            if max_tool_calls is not None and \
                    result.tool_calls + len(tool_uses) > max_tool_calls:
                self.messages[-1] = {
                    "role": "assistant",
                    "content": [b for b in assistant_content if b.get("type") != "tool_use"]
                    or [{"type": "text", "text": ""}],
                }
                _emit(f"[stop] tool-call cap reached ({max_tool_calls}); "
                      "work may be incomplete")
                return _done(StopReason.MAX_TOOL_CALLS)

            tool_results = []
            context_cleared = False
            compaction_triggered = False
            compaction_summary = ""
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
                    # Stub out any remaining tool_uses so the message list stays valid
                    for pending in tool_uses[tool_idx + 1:]:
                        tool_results.append({"type": "tool_result", "tool_use_id": pending.get("id"), "content": "(skipped: context cleared)"})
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
                    # Stub out any remaining tool_uses
                    for pending in tool_uses[tool_idx + 1:]:
                        tool_results.append({"type": "tool_result", "tool_use_id": pending.get("id"), "content": "(skipped: compaction triggered)"})
                    break

                tool_desc = te.format_tool_call(tool_name, tool_input)
                log.info("Tool: %s", tool_desc)
                _emit(f"[tool] {tool_desc}")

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
                    for pending in tool_uses[tool_idx + 1:]:
                        tool_results.append({"type": "tool_result", "tool_use_id": pending.get("id"), "content": "(skipped: context cleared)"})
                    break

                if sig.action is ToolAction.FOCUS_TASK:
                    self.messages = []
                    self.messages.append({"role": "user", "content": [{"type": "text", "text": sig.payload}]})
                    log.info("Context cleared and focused on task")
                    _emit("[result] Context cleared and focused on task")
                    context_cleared = True
                    break

                if sig.action is ToolAction.FINISH:
                    # Canonical semantics (see ToolExecutor._exec_finish):
                    # context is PRESERVED, the loop simply stops.  The finish
                    # tool_use still needs a matching tool_result for protocol
                    # validity, then we end the turn.
                    log.info("Finished: %s", sig.payload)
                    _emit(f"[result] Finished: {sig.payload}")
                    _texts.append(sig.payload)
                    tool_results.append({"type": "tool_result", "tool_use_id": tool_id, "content": sig.payload})
                    for pending in tool_uses[tool_idx + 1:]:
                        tool_results.append({"type": "tool_result", "tool_use_id": pending.get("id"), "content": "(skipped: finish triggered)"})
                    self.messages.append({"role": "user", "content": tool_results})
                    return _done(StopReason.FINISH)

                if sig.action is ToolAction.COMPACT:
                    compaction_summary = sig.payload
                    log.info("Compacting context")
                    _emit("[result] Compacting context...")
                    compaction_triggered = True
                    for pending in tool_uses[tool_idx + 1:]:
                        tool_results.append({"type": "tool_result", "tool_use_id": pending.get("id"), "content": "(skipped: compaction triggered)"})
                    break

                # TASK_DONE and all NORMAL results: deliver the body back to
                # the model and continue the loop.
                body = sig.payload if sig.action is ToolAction.TASK_DONE else tool_out
                if body:
                    result_preview = te.truncate_output(body, 200)
                    log.info("Result: %s", result_preview)
                    _emit(f"[result] {result_preview}")
                else:
                    log.info("Result: %s completed", tool_name)
                    _emit(f"[result] {tool_name} completed successfully")

                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": tool_id,
                    "content": body if body else f"{tool_name} completed successfully.",
                })

            if context_cleared:
                return _done(StopReason.CLEAR_CONTEXT)

            if compaction_triggered:
                self._execute_compaction(compaction_summary)
                return _done(StopReason.COMPACT)

            if tool_results:
                self.messages.append({"role": "user", "content": tool_results})

            # Turn cap: the loop is about to make another model round-trip.
            # Checked here so tool_results are already appended and the
            # message list is left in a valid, resumable state.
            if max_turns is not None and result.turns >= max_turns:
                _emit(f"[stop] turn cap reached ({max_turns}); work may be incomplete")
                return _done(StopReason.MAX_TURNS)

            self.messages, freed = self.context_mgr.auto_evict(self.messages)
            if freed:
                _emit(f"[context] Auto-evicted turns, freed ~{freed:,} tokens")
            # Same invariant guard as the initial send (see above).
            self.messages = self.context_mgr._sanitize_tool_pairs(self.messages)
            try:
                augmented_system = self._build_system_blocks()
                _t0 = time.monotonic()
                resp = self.api.send_message(self.messages_with_status(), system=augmented_system)
                self._trace_api(resp, time.monotonic() - _t0)
                self._record_cost(resp)
                result.turns += 1
            except Exception as e:
                log.error("API error after tool results: %s", e)
                _emit(f"API error while continuing after tool results: {e}")
                result.error = str(e)
                return _done(StopReason.API_ERROR)

    # ── compaction / crashover ────────────────────────────────────────
    def _execute_compaction(self, summary: str) -> None:
        # Re-entrancy guard: _execute_compaction ends by calling
        # send_user_message, whose tool loop can itself trigger compaction.
        # A model stuck in a "compact → continue → compact" loop would
        # otherwise recurse until the stack (or the wallet) gives out.
        if getattr(self, "_compaction_active", False):
            log.warning("Compaction requested while one is already in progress — ignored")
            return
        self._compaction_active = True
        try:
            self._execute_compaction_inner(summary)
        finally:
            self._compaction_active = False

    def _execute_compaction_inner(self, summary: str) -> None:
        self._emit_trace("compaction", note=f"summary {len(summary)} chars")
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        path = self.config.get_context_dir() / f"compaction_{ts}.txt"
        path.write_text(summary)
        log.info("Compaction context saved to %s", path)

        # Recovery path: snapshot the full pre-compaction message history so
        # a bad summary is never a one-way door. Restore via /checkpoint.
        try:
            raw_path = self.config.get_context_dir() / f"precompact_{ts}.json"
            raw_path.write_text(json.dumps(self.messages, default=str))
            log.info("Pre-compaction history saved to %s", raw_path)
        except Exception:
            log.debug("Failed to snapshot pre-compaction history", exc_info=True)

        # Generative consolidation: a compaction summary is already a
        # high-value, LLM-distilled snapshot of the session — capture it as a
        # durable memory so the knowledge survives even this compacted context
        # being evicted later. Cheap: reuses the existing summary, no new call.
        try:
            self.memory.capture(
                summary[:2000],
                kind="summary",
                tags=["compaction"],
                source="compaction",
                confidence=0.75,
                key=f"compaction:{ts}",
            )
        except Exception:
            log.debug("Failed to capture compaction summary into memory", exc_info=True)

        self.messages = []
        self.messages.append({"role": "user", "content": [{"type": "text", "text": f"[COMPACTION CONTEXT]\n{summary}"}]})
        self.messages.append({"role": "assistant", "content": [{"type": "text", "text": "Understood. I have the compaction context."}]})

        log.info("Context cleared and reset, continuing")
        self.send_user_message("Compaction complete. Continue.")

    def _build_crashover_context(self) -> str:
        """Build a focused context for crashover."""
        MAX_CHARS = 200_000
        parts: list[str] = []

        for msg in reversed(self.messages):
            if msg.get("role") == "assistant":
                for block in (msg.get("content") or []):
                    if block.get("type") == "text" and block.get("text", "").strip():
                        parts.append(f"[Last assistant response]\n{block['text']}")
                        break
                if parts:
                    break

        user_texts: list[str] = []
        for msg in reversed(self.messages):
            if msg.get("role") == "user":
                for block in (msg.get("content") or []):
                    if block.get("type") == "text" and block.get("text", "").strip():
                        user_texts.append(block["text"])
                        break
            if len(user_texts) >= 5:
                break
        user_texts.reverse()
        if user_texts:
            parts.append("[Recent user messages]\n" + "\n---\n".join(user_texts))

        tool_names: list[str] = []
        for msg in self.messages:
            if msg.get("role") == "assistant":
                for block in (msg.get("content") or []):
                    if block.get("type") == "tool_use":
                        tool_names.append(block.get("name", "?"))
        if tool_names:
            parts.append(f"[Tools executed ({len(tool_names)} total)]\n" + ", ".join(tool_names))

        result = "\n\n".join(parts)
        if len(result) > MAX_CHARS:
            result = result[:MAX_CHARS] + "\n...(truncated)"
        return result

    def request_crashover(self) -> None:
        prompt = self.config.crashover_prompt_template

        try:
            base_system = self.config.system_prompt_template or ""
            crashover_context = self._build_crashover_context()

            resp = self.api.send_message([
                {"role": "user", "content": [{"type": "text", "text": prompt}]},
                {"role": "assistant", "content": [{"type": "text", "text": "I'll analyze the context and produce a summary."}]},
                {"role": "user", "content": [{"type": "text", "text": crashover_context}]}
            ], system=base_system)
        except Exception as e:
            log.error("Crashover API error: %s", e)
            return

        summary_text = ""
        for block in resp.get("content", []):
            if block.get("type") == "text":
                summary_text += block.get("text", "") + "\n"

        if not summary_text.strip():
            log.warning("Crashover: model returned no summary")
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
        self.messages.append({"role": "user", "content": [{"type": "text", "text": "[CRASHOVER_SUMMARY]\n" + summary_text}]})


#: Model used for non-interactive (`-x` / `-p`) runs on the claude-code
#: backend unless the user names one explicitly. Non-interactive runs are
#: typically unattended and one-shot — benchmarks, pipelines, hooks — where a
#: wrong answer costs more than a slower one, so the default is the strongest
#: model rather than the cheapest. Interactive sessions keep the configured
#: model, since a human is there to escalate with /model.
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
            "  ryu-cli -x 'fix the failing test' --max-turns 20 --quiet\n"
            "\nExit codes: 0 ok · 3 cap reached (work may be incomplete) · "
            "4 api error · 130 interrupted"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("-x", "--exec", dest="exec_cmd", nargs=argparse.REMAINDER,
                        help="Execute a command non-interactively and exit")
    parser.add_argument("-p", "--print", dest="print_prompt", default=None,
                        help="Non-interactive prompt. Reads additional context from "
                             "stdin when piped; use '-' to take the whole prompt "
                             "from stdin.")
    parser.add_argument("--format", "--output-format", dest="output_format",
                        choices=["text", "json"], default="text",
                        help="Output format for non-interactive runs (default: text)")
    parser.add_argument("--max-turns", dest="max_turns", type=int, default=None,
                        help="Cap model round-trips; exit 3 if hit")
    parser.add_argument("--max-tool-calls", dest="max_tool_calls", type=int, default=None,
                        help="Cap total tool executions; exit 3 if hit")
    parser.add_argument("-m", "--model", dest="model", default=None,
                        help="Override the model for this run")
    parser.add_argument("--backend", dest="backend", default=None,
                        help="Override the backend for this run")
    parser.add_argument("-q", "--quiet", dest="quiet", action="store_true",
                        help="Suppress progress chatter; print only the final text")
    parser.add_argument("--no-tools", dest="no_tools", action="store_true",
                        help="Disable all tools (pure generation)")
    parser.add_argument("--auto", "--drive", dest="auto_goal", nargs=argparse.REMAINDER,
                        help="Auto-driver mode: treat the prompt as a GOAL; a Driver "
                             "agent directs a Worker agent until the goal is met")
    parser.add_argument("--rounds", dest="rounds", type=int, default=20,
                        help="Max Driver<->Worker rounds in auto-driver mode (default 20)")
    parser.add_argument("--permission-mode", dest="permission_mode",
                        choices=["yolo", "gated", "plan"], default=None,
                        help="Tool permission mode (default: yolo — fully permissive)")
    parser.add_argument("--yolo", action="store_const", const="yolo",
                        dest="permission_mode",
                        help="Full permissive mode: no approval prompts (default)")
    parser.add_argument("--gated", action="store_const", const="gated",
                        dest="permission_mode",
                        help="Prompt for approval on write/exec/spawn tools")
    parser.add_argument("--plan", action="store_const", const="plan",
                        dest="permission_mode",
                        help="Read-only planning mode: deny mutations")
    parser.add_argument("--sandbox", dest="sandbox_mode",
                        choices=["off", "jail", "docker"], default=None,
                        help="Execution sandbox mode (default: off)")
    parser.add_argument("--no-network", dest="no_network", action="store_true",
                        help="Block network egress from sandboxed commands "
                             "(implies --sandbox jail). Required for SWE-bench "
                             "submissions, which forbid browsing to solutions.")
    args = parser.parse_args()

    def _apply_permission_mode(r: Ryu) -> None:
        if args.permission_mode:
            r.config.permission_mode = args.permission_mode
            r.tool_executor.permissions.mode = args.permission_mode
        if args.sandbox_mode or args.no_network:
            from .sandbox import SandboxPolicy
            # --no-network is meaningless without a wrapper to enforce it, so
            # it implies jail rather than silently doing nothing.
            r.config.sandbox_mode = args.sandbox_mode or "jail"
            if args.no_network:
                r.config.sandbox_network = False
            r.tool_executor.sandbox = SandboxPolicy.from_config(r.config)
        if args.no_tools:
            r.config.tools = []

    def _noninteractive_config(cfg: Config) -> None:
        """Apply CLI overrides + the non-interactive model default.

        Order matters: an explicit --model always wins, then --backend's
        configured default, then the non-interactive default for that backend.
        The default is only applied when the user has expressed no preference
        on the command line, so scripted runs get the strong model without
        overriding anyone who asked for something specific.
        """
        if args.backend:
            cfg.backend = args.backend
        if args.model:
            cfg.model = args.model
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

        transcript_path = r.config.data_root / "autodrive" / (
            datetime.now().strftime("%Y%m%d-%H%M%S") + ".md"
        )
        result = run_auto_drive(
            r, goal, max_rounds=args.rounds, use_tools=True,
            on_turn=_on_turn, transcript_path=transcript_path,
        )
        print(f"\n--- auto-drive {result.status} after {result.rounds} round(s) ---")
        print(f"Transcript saved to {transcript_path}")
        sys.exit(0 if result.succeeded else 1)
    elif args.print_prompt is not None or args.exec_cmd:
        if args.exec_cmd:
            prompt = " ".join(args.exec_cmd)
        else:
            prompt = args.print_prompt

        # UNIX composability: when stdin is a pipe (not a TTY), fold it into
        # the prompt so `git diff | ryu -p "review this"` works. `-p -` takes
        # the entire prompt from stdin.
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
