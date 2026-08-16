"""Tool execution engine — dispatches model tool_use calls to implementations."""

from __future__ import annotations

import difflib
import json
import logging
import re as _re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .config import DANGEROUS_COMMAND_PATTERNS
from .file_overview import dir_overview, file_structure_overview
from .redact import redact, redact_obj
from .tasks import TaskManager


def _action() -> Any:
    """Lazy handle on ``core.ToolAction`` (core imports tools -> circular)."""
    from .core import ToolAction

    return ToolAction


def _control(text: str, action: Any, payload: str = "") -> str:
    """Wrap *text* as a loop-control signal (see ``core.ControlResult``).

    The signal rides as a typed attribute rather than being pattern-matched
    out of the text, so untrusted tool output (``cat`` of a file containing
    ``__CLEAR_CONTEXT__``) can no longer seize the loop. The text itself is
    unchanged, so the model and the audit log see exactly what they did before.

    Imported lazily: ``core`` imports ``tools``, so a module-level import here
    would be circular.
    """
    from .core import ControlResult

    return ControlResult(text, action, payload)

if TYPE_CHECKING:
    from .core import Ryu

log = logging.getLogger("ryu")


class ToolExecutor:
    """Executes tool calls on behalf of a Ryu agent instance."""

    def __init__(self, agent: Ryu) -> None:
        self.agent = agent
        self.task_mgr = TaskManager()
        # ── Session tool-call statistics (improvement #9) ─────────────
        self._session_tool_counts: dict[str, int] = {}
        self._session_tool_errors: int = 0
        self._session_tool_total: int = 0
        # ── Last failed tool call (for /retry) ────────────────────────
        self._last_error_call: tuple[str, dict] | None = None
        # Groups audit entries by run. Without it the log is one undifferentiated
        # stream and per-session metrics (distinct tools/session, bypass rate)
        # have to be reconstructed from timestamp gaps — a heuristic that the
        # tool-audit analysis had to guess at (30-min idle gap).
        self._audit_session_id: str = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        # ── Tool-def lookup index (O(1) by name) ──────────────────────
        # Built once at init and invalidated lazily when config.tools changes.
        # Avoids O(n) linear scan over tools list on every tool dispatch.
        self._tool_def_index: dict[str, dict] = {}
        self._tool_def_index_len: int = 0
        self._rebuild_tool_def_index()
        # ── Dispatch registry: tool name -> handler(inp) -> str ───────
        # Replaces the former ~40-branch if/elif chain.  Irregular
        # signatures (no-arg, extra positional, inline) are normalized to
        # ``handler(inp) -> str`` via small lambdas so dispatch is uniform.
        self._handlers: dict[str, Any] = self._build_handler_registry()
        # ── User-defined plugin tools ─────────────────────────────────
        # Merged after the built-ins. Config.load_plugins() already rejects
        # names that collide with core tools, so this cannot silently
        # override `bash`/`save`; the dict update is a no-op for them.
        self._handlers.update(getattr(self.config, "plugin_handlers", {}) or {})
        # ── Permission gate (single choke point for every caller) ─────
        # TUI, CLI repl, sequence steps, and subagent dispatch all route
        # through exec_tool, so this one gate covers the whole surface.
        from .permissions import PermissionManager
        self.permissions = PermissionManager.from_config(self.config)
        # ── Sandbox policy (off by default — no behavior change) ──────
        from .sandbox import SandboxPolicy
        self.sandbox = SandboxPolicy.from_config(self.config)

    def _rebuild_tool_def_index(self) -> None:
        """Build O(1) name→tool_def lookup from config.tools.

        Called at init and lazily when the tools list length changes
        (e.g., after a /backend switch that adds/removes tools).
        """
        self._tool_def_index = {
            t.get("name"): t
            for t in self.config.tools
            if t.get("name")
        }
        self._tool_def_index_len = len(self.config.tools)

    def _build_handler_registry(self) -> dict[str, Any]:
        return {
            "task_create": self._exec_task_create,
            "task_list": self._exec_task_list,
            "task_get": self._exec_task_get,
            "task_update": self._exec_task_update,
            "task_delete": self._exec_task_delete,
            "task_complete": self._exec_task_complete,
            "task_next": lambda inp: self._exec_task_next(),
            "task_expand": self._exec_task_expand,
            "focus_task": self._exec_focus_task,
            "bash": self._exec_bash,
            "build": lambda inp: self._exec_project_cmd("build", inp),
            "run": lambda inp: self._exec_project_cmd("run", inp),
            "test": lambda inp: self._exec_project_cmd("test", inp),
            "file_overview": self._exec_file_overview,
            "multi_file_read": self._exec_multi_file_read,
            "multi_file_edit": self._exec_multi_file_edit,
            "evict_file": self._exec_evict_file,
            "effort": self._exec_effort,
            "str_replace_based_edit_tool": self._exec_edit_tool,
            "save": self._exec_save,
            "context_status": lambda inp: self.context_mgr.get_context_report(self.messages),
            "context_evict": self._exec_context_evict,
            "clear_context": self._exec_clear_context,
            "get_user_input": self._exec_get_user_input,
            "compact": self._exec_compact,
            "sequence": self._exec_sequence,
            "upgrade": self._exec_upgrade,
            "update_metadata": self._exec_update_metadata,
            "set_system": self._exec_set_system,
            "finish": self._exec_finish,
            # ── new tools (features 2-6) ──────────────────────────────
            "search_files": self._exec_search_files,
            "diff_files": self._exec_diff_files,
            "tool_help": self._exec_tool_help,
            "apply_patch": self._exec_apply_patch,
            "task_notes": self._exec_task_notes,
            "memory": self._exec_memory,
            "checkpoint": self._exec_checkpoint,
            # ── multi-agent orchestration (leader context) ────────────
            # Subagent recursive calls route via AgentOrchestrator.handle_tool
            # directly (with caller_id); these handlers serve the leader.
            "agent_create": lambda inp: self._exec_agent_tool("agent_create", inp),
            "agent_templates": lambda inp: self._exec_agent_tool("agent_templates", inp),
            "agent_run_template": lambda inp: self._exec_agent_tool("agent_run_template", inp),
            "agent_dispatch": lambda inp: self._exec_agent_tool("agent_dispatch", inp),
            "agent_send": lambda inp: self._exec_agent_tool("agent_send", inp),
            "agent_list": lambda inp: self._exec_agent_tool("agent_list", inp),
            "agent_get": lambda inp: self._exec_agent_tool("agent_get", inp),
            "advisory": lambda inp: self._exec_agent_tool("advisory", inp),
            "drive_start": lambda inp: self._exec_agent_tool("drive_start", inp),
            "drive_status": lambda inp: self._exec_agent_tool("drive_status", inp),
            "drive_close": lambda inp: self._exec_agent_tool("drive_close", inp),
        }

    def _exec_agent_tool(self, name: str, inp: dict) -> str:
        orch = getattr(self.agent, "orchestrator", None)
        if orch is None:
            return "Error: agent orchestration unavailable in this context"
        return orch.handle_tool(name, inp, caller_id=None)

    def _exec_clear_context(self, inp: dict) -> str:
        self.messages = []
        return _control("__CLEAR_CONTEXT__", _action().CLEAR_CONTEXT)

    def _exec_compact(self, inp: dict) -> str:
        summary = inp.get("summary", "")
        if not summary:
            return "Error: No summary provided"
        return _control(f"__COMPACT__:{summary}", _action().COMPACT, summary)

    def validate_tool_registry(self) -> list[str]:
        """Cross-check tools.json against the handler registry.

        Returns a list of human-readable mismatch warnings (empty == OK).
        Composed tools (handled by ``_exec_composed_tool``) are exempt from
        needing a direct handler entry.  Called at startup so missing or
        stale handlers surface immediately rather than at tool-call time.
        """
        warnings: list[str] = []
        # Plugin load diagnostics are registry problems too -- surface them
        # here so a typo'd `plugins:` entry is visible at startup instead of
        # manifesting as a mysteriously absent tool.
        warnings.extend(getattr(self.config, "plugin_errors", []) or [])
        declared = {t.get("name") for t in self.config.tools if t.get("name")}
        composed = {
            t.get("name") for t in self.config.tools
            if t.get("name") and "composed" in t
        }
        handled = set(self._handlers)

        for name in sorted(declared - handled - composed):
            warnings.append(f"tool '{name}' declared in tools.json has no handler")
        for name in sorted(handled - declared):
            warnings.append(f"handler '{name}' has no matching tools.json definition")
        for w in warnings:
            log.warning("tool registry mismatch: %s", w)
        return warnings

    @property
    def config(self):
        return self.agent.config

    @property
    def api(self):
        return self.agent.api

    @property
    def messages(self):
        return self.agent.messages

    @messages.setter
    def messages(self, value):
        self.agent.messages = value

    @property
    def context_mgr(self):
        return self.agent.context_mgr

    @property
    def _undo_history(self):
        return self.agent._undo_history

    # ── formatting ────────────────────────────────────────────────────
    def format_tool_call(self, name: str, inp: dict, full: bool = False) -> str:
        # When ``full`` is set, previews are not truncated — used by UIs that
        # offer an expand affordance to reveal the complete invocation.
        def _trunc(s: str, n: int) -> str:
            if full:
                return s
            return s[:n - 3] + "..." if len(s) > n else s

        def _fmt_task_create(inp: dict) -> str:
            pri = inp.get("priority", "medium")
            pri_marker = f" [{pri}]" if pri != "medium" else ""
            return f"task_create: {inp.get('task_id', 'auto')} - {_trunc(inp.get('title', ''), 40)}{pri_marker}"

        def _fmt_task_list(inp: dict) -> str:
            pid = inp.get("parent_id", "")
            all_m = " (all)" if inp.get("show_all", False) else ""
            return f"task_list: {pid if pid else '(top)'}{all_m}"

        def _fmt_edit(inp: dict) -> str:
            subcmd = inp.get("command", "")
            path = inp.get("path", "")
            if subcmd == "view":
                vr = inp.get("view_range")
                return f"view {path} [{vr[0]}:{vr[1]}]" if vr else f"view {path}"
            elif subcmd == "create":
                return f"create {path}"
            elif subcmd == "str_replace":
                return f"str_replace {path}"
            elif subcmd == "insert":
                return f"insert {path}:{inp.get('insert_line', 0)}"
            elif subcmd == "undo_edit":
                return f"undo_edit {path}"
            return f"edit:{subcmd} {path}"

        def _fmt_sequence(inp: dict) -> str:
            return f"sequence: {' -> '.join(s.get('tool', '?') for s in inp.get('steps', []))}"

        _FORMATTERS: dict[str, Any] = {
            "task_create": _fmt_task_create,
            "task_list": _fmt_task_list,
            "task_get": lambda i: f"task_get: {i.get('task_id', '')}",
            "task_update": lambda i: f"task_update: {i.get('task_id', '')}",
            "task_delete": lambda i: f"task_delete: {i.get('task_id', '')}",
            "task_complete": lambda i: f"task_complete: {i.get('task_id', '')}",
            "task_next": lambda i: "task_next",
            "task_expand": lambda i: f"task_expand: {i.get('task_id', '')}",
            "focus_task": lambda i: f"focus_task: {i.get('task_id', '')}",
            "bash": lambda i: f"bash: {_trunc(i.get('command', ''), 80)}",
            "build": lambda i: f"build: {_trunc(i.get('args', ''), 60)}",
            "run": lambda i: f"run: {_trunc(i.get('args', ''), 60)}",
            "test": lambda i: f"test: {_trunc(i.get('args', ''), 60)}",
            "str_replace_based_edit_tool": _fmt_edit,
            "file_overview": lambda i: f"file_overview: {_trunc(i.get('path', ''), 60)}",
            "multi_file_read": lambda i: f"multi_file_read: {len(i.get('files', []))} files",
            "multi_file_edit": lambda i: f"multi_file_edit: {len(i.get('edits', []))} edits",
            "evict_file": lambda i: f"evict_file: {_trunc(i.get('path', ''), 50)}",
            "effort": lambda i: f"effort: {i.get('action', '')} {_trunc(i.get('name', ''), 40)}",
            "save": lambda i: f"save: {_trunc(i.get('message', ''), 50)}",
            "upgrade": lambda i: f"upgrade: {_trunc(i.get('message', ''), 50)}",
            "clear_context": lambda i: "clear_context",
            "context_status": lambda i: "context_status",
            "context_evict": lambda i: f"context_evict: {i.get('strategy', 'manual')} {i.get('turn_ids', '')}",
            "get_user_input": lambda i: f"get_user_input: {_trunc(i.get('prompt', ''), 50)}",
            "compact": lambda i: f"compact: {_trunc(i.get('summary', ''), 50)}",
            "sequence": _fmt_sequence,
            "finish": lambda i: f"finish: {_trunc(i.get('message', ''), 50)}",
            "update_metadata": lambda i: f"update_metadata: {i.get('key', '')}={_trunc(i.get('value', ''), 30)}",
            "set_system": lambda i: f"set_system: {_trunc(i.get('domain', ''), 30)}",
            # ── new tools ─────────────────────────────────────────────
            "search_files": lambda i: f"search_files: {_trunc(i.get('query', ''), 50)} [{i.get('mode', 'literal')}]",
            "diff_files": lambda i: f"diff_files: {_trunc(i.get('path_a', ''), 40)} vs {'content' if i.get('content_b') else i.get('path_b', '?')}",
            "task_notes": lambda i: f"task_notes: {i.get('action', '')} {i.get('task_id', '')}",
            "memory": lambda i: f"memory: {i.get('action', '')} {i.get('key', '')}",
            "checkpoint": lambda i: f"checkpoint: {i.get('action', '')} {i.get('name', '')}",
            "agent_create": lambda i: f"agent_create: {_trunc(i.get('name', ''), 40)}",
            "agent_dispatch": lambda i: f"agent_dispatch: {len(i.get('dispatches', []))} task(s) → {', '.join(d.get('agent_id', '?') for d in i.get('dispatches', [])[:5])}",
            "agent_send": lambda i: f"agent_send: {i.get('agent_id', '')} — {_trunc(i.get('message', ''), 40)}",
            "agent_list": lambda i: "agent_list",
            "agent_get": lambda i: f"agent_get: {i.get('agent_id', '')}",
            "advisory": lambda i: (f"advisory: {_trunc(i.get('text', ''), 48)}" if i.get("text") else "advisory: read board"),
            "drive_start": lambda i: f"drive_start: {_trunc(i.get('goal', ''), 48)}",
            "drive_status": lambda i: f"drive_status: {i.get('drive_id', 'all')}",
            "drive_close": lambda i: f"drive_close: {i.get('drive_id', '')}",
        }

        formatter = _FORMATTERS.get(name)
        if formatter:
            return formatter(inp)
        return f"{name}"

    @staticmethod
    def truncate_output(text: str, max_len: int) -> str:
        text = text.replace("\n", " ").strip()
        if len(text) <= max_len:
            return text
        return text[:max_len - 3] + "..."

    # ── helpers ───────────────────────────────────────────────────────
    def _get_tool_def(self, name: str) -> dict[str, Any] | None:
        """O(1) lookup via pre-built index; lazily rebuilds if tools list grew."""
        if len(self.config.tools) != self._tool_def_index_len:
            self._rebuild_tool_def_index()
        return self._tool_def_index.get(name)

    def _exec_composed_tool(self, tool_def: dict[str, Any], inp: dict[str, Any]) -> str:
        composed = tool_def.get("composed", {})
        comp_type = composed.get("type")
        if comp_type == "sequence":
            steps = composed.get("steps", [])
            results = []
            for i, step in enumerate(steps):
                tool_name = step.get("tool")
                input_map = step.get("input_map", {})
                tool_input = {k: inp.get(v) for k, v in input_map.items() if inp.get(v) is not None}
                if step.get("input"):
                    tool_input.update(step.get("input", {}))
                fake_tool_use = {"name": tool_name, "input": tool_input, "id": f"composed_{i}_{int(time.time())}"}
                result = self.exec_tool(fake_tool_use)
                # Unified signal routing via interpret_tool_result
                from .core import interpret_tool_result
                sig = interpret_tool_result(result)
                if not sig.is_normal:
                    results.append(f"{tool_name}: {sig.action.value}")
                    return result
                results.append(f"{tool_name}: {result}")
                if result.startswith("Error") or "failed" in result.lower():
                    break
            return "\n".join(results)
        else:
            return f"Error: Unknown composed type '{comp_type}'"

    #: Roll audit.log once it exceeds this. One generation of history is kept
    #: (audit.log.1). Unbounded growth was the status quo: 5.7 MB and climbing,
    #: which is both a disk and a blast-radius problem for anything that leaks
    #: into it.
    _AUDIT_MAX_BYTES = 8 * 1024 * 1024

    @staticmethod
    def _audit_origin() -> str:
        """``test`` when running under pytest, else ``live``.

        Test fixtures were writing into the real ``.ryu/audit.log`` (34
        ``no_such_tool`` + 13 ``bash_exec_typo`` entries are pure fixture
        pollution). Any usage analytics built on this log would otherwise
        train on ryu's own test suite. Tagging is cheaper and more honest than
        trying to stop every test from touching the store.
        """
        return "test" if "pytest" in sys.modules else "live"

    @staticmethod
    def _upgrade_legacy_signal(result: Any) -> Any:
        """Promote a plugin's raw sentinel string to a typed ControlResult."""
        from .core import ControlResult, _legacy_signal_from_text

        if not isinstance(result, str) or isinstance(result, ControlResult):
            return result
        sig = _legacy_signal_from_text(result)
        if sig is None:
            return result
        return ControlResult(result, sig.action, sig.payload)

    def _rotate_audit_log(self, audit_path: Path) -> None:
        """Roll the log when oversized. Best-effort; never blocks a write."""
        try:
            if audit_path.exists() and audit_path.stat().st_size > self._AUDIT_MAX_BYTES:
                audit_path.replace(audit_path.with_suffix(".log.1"))
        except OSError:
            log.debug("audit log rotation failed", exc_info=True)

    def _audit_log(self, tool_name: str, tool_input: dict[str, Any], result: str) -> None:
        audit_path = self.config.data_root / "audit.log"
        try:
            # Redact at WRITE time: a read-time filter would still leave the
            # plaintext credential on disk. Both the tool input (which carries
            # e.g. a `git push https://<PAT>@...` command line) and the result
            # preview (which can echo it back) go through the redactor.
            entry = {
                "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "session": self._audit_session_id,
                "origin": self._audit_origin(),
                "tool": tool_name,
                "input": redact_obj(tool_input),
                "result_len": len(result),
                "result_preview": redact(result[:500]) if result else "",
                "error": result.startswith("Error") if result else False,
            }
            self._rotate_audit_log(audit_path)
            with open(audit_path, "a") as f:
                f.write(json.dumps(entry) + "\n")
            # Owner-only: the log is a transcript of everything the agent did.
            try:
                audit_path.chmod(0o600)
            except OSError:
                pass
        except Exception:
            log.debug("Failed to write audit log entry", exc_info=True)

    @staticmethod
    def _append_changelog(cwd: Path, version: int, message: str) -> None:
        changelog = cwd / "CHANGELOG.md"
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M")
        entry = f"- **[{version}]** ({ts}) {message}\n"
        try:
            if changelog.exists():
                existing = changelog.read_text()
                if existing.startswith("# "):
                    first_nl = existing.index("\n") + 1
                    updated = existing[:first_nl] + entry + existing[first_nl:]
                else:
                    updated = entry + existing
            else:
                updated = "# Changelog\n" + entry
            changelog.write_text(updated)
        except Exception:
            log.debug("Failed to append changelog entry", exc_info=True)

    # ── argument validation (pre-dispatch) ────────────────────────────
    def _did_you_mean(self, name: str, *, limit: int = 3) -> list[str]:
        """Return close tool-name matches for a typo'd/unknown tool name."""
        candidates = list(self._handlers) + [
            t.get("name") for t in self.config.tools if t.get("name")
        ]
        candidates = sorted({c for c in candidates if c})
        return difflib.get_close_matches(name, candidates, n=limit, cutoff=0.5)

    @staticmethod
    def _type_ok(value: Any, json_type: str) -> bool:
        """Loose JSON-schema type check (mirrors what backends coerce)."""
        if json_type == "string":
            return isinstance(value, str)
        if json_type == "integer":
            return isinstance(value, int) and not isinstance(value, bool)
        if json_type == "number":
            return isinstance(value, (int, float)) and not isinstance(value, bool)
        if json_type == "boolean":
            return isinstance(value, bool)
        if json_type == "array":
            return isinstance(value, list)
        if json_type == "object":
            return isinstance(value, dict)
        return True  # unknown/unspecified type → accept

    def _validate_args(self, name: str, tool_def: dict, inp: dict) -> str | None:
        """Validate ``inp`` against a tool's input_schema.

        Returns an actionable error string on failure, or ``None`` if valid.
        Catches the most common tool-use mistakes (missing required field,
        wrong type, unknown/typo'd argument) *before* dispatch so the model
        gets a precise, correctable message instead of a stack trace.
        """
        schema = tool_def.get("input_schema") or {}
        props = schema.get("properties") or {}
        required = schema.get("required") or []

        if not isinstance(inp, dict):
            return f"Error: tool '{name}' expects an object of arguments, got {type(inp).__name__}"

        # Missing required fields.
        missing = [r for r in required if r not in inp or inp.get(r) in (None, "")]
        if missing:
            req_list = ", ".join(f"'{r}'" for r in missing)
            return (
                f"Error: tool '{name}' missing required argument(s): {req_list}. "
                f"Required: {required}. Provided: {sorted(inp)}."
            )

        # Unknown arguments (only flag when the schema defines properties and
        # does not allow arbitrary extras). 'previous_result' is injected by
        # the sequence tool and is always permitted.
        if props and schema.get("additionalProperties") is not True:
            allowed = set(props) | {"previous_result"}
            unknown = [k for k in inp if k not in allowed]
            if unknown:
                hints = difflib.get_close_matches(unknown[0], list(props), n=1, cutoff=0.5)
                hint = f" Did you mean '{hints[0]}'?" if hints else ""
                return (
                    f"Error: tool '{name}' got unexpected argument(s): "
                    f"{', '.join(unknown)}.{hint} Valid arguments: {sorted(props)}."
                )

        # Type mismatches on provided fields.
        for key, val in inp.items():
            spec = props.get(key)
            if not isinstance(spec, dict):
                continue
            jtype = spec.get("type")
            if jtype and not self._type_ok(val, jtype):
                return (
                    f"Error: tool '{name}' argument '{key}' should be {jtype}, "
                    f"got {type(val).__name__}."
                )
        return None

    # ── main dispatch ─────────────────────────────────────────────────
    def exec_tool(self, tool_use: dict[str, Any]) -> str:
        name = tool_use.get("name")
        inp = tool_use.get("input", {}) or {}

        if not isinstance(name, str) or not name:
            return f"Error: tool call missing a valid 'name' (got {name!r})"

        # ── Track session stats (improvement #9) ────────────────────
        self._session_tool_total += 1
        self._session_tool_counts[name] = self._session_tool_counts.get(name, 0) + 1

        tool_def = self._get_tool_def(name)

        # ── Unknown tool → did-you-mean suggestion ──────────────────
        if tool_def is None and name not in self._handlers:
            suggestions = self._did_you_mean(name)
            hint = f" Did you mean: {', '.join(suggestions)}?" if suggestions else ""
            result = f"Error: Unknown tool '{name}'.{hint}"
            self._session_tool_errors += 1
            self._last_error_call = (name, dict(inp))
            self._audit_log(name, inp, result)
            return result

        # ── Pre-dispatch argument validation ────────────────────────
        if tool_def is not None and "composed" not in tool_def:
            err = self._validate_args(name, tool_def, inp)
            if err is not None:
                self._session_tool_errors += 1
                self._last_error_call = (name, dict(inp))
                self._audit_log(name, inp, err)
                return err

        # ── Permission gate (yolo mode short-circuits to None) ──────
        denial = self.permissions.gate(name, inp, tool_def)
        if denial is not None:
            self._session_tool_errors += 1
            self._last_error_call = (name, dict(inp))
            self._audit_log(name, inp, denial)
            return denial

        # ── Sandbox path policy (off mode short-circuits to None) ────
        denial = self.sandbox.gate(name, inp)
        if denial is not None:
            self._session_tool_errors += 1
            self._last_error_call = (name, dict(inp))
            self._audit_log(name, inp, denial)
            return denial

        if tool_def and "composed" in tool_def:
            result = self._exec_composed_tool(tool_def, inp)
            if isinstance(result, str) and result.startswith("Error"):
                self._session_tool_errors += 1
            self._audit_log(name, inp, result)
            return result

        try:
            handler = self._handlers.get(name)
            if handler is None:
                result = f"Error: Unknown tool '{name}'"
            else:
                result = handler(inp)
                # Back-compat: a third-party plugin may still return a raw
                # sentinel string per the pre-v297 contract. Honour it HERE —
                # scoped to plugin handlers only — rather than pattern-matching
                # every tool's output, which is the injection hole v297 closed.
                if name in (getattr(self.config, "plugin_handlers", None) or {}):
                    result = self._upgrade_legacy_signal(result)

            # Track errors on logical error returns (non-exception path)
            if isinstance(result, str) and result.startswith("Error"):
                self._session_tool_errors += 1
                self._last_error_call = (name, dict(inp))
            self._audit_log(name, inp, result)
            return result

        except subprocess.TimeoutExpired:
            result = "Error: Command timed out"
            self._session_tool_errors += 1
            self._last_error_call = (name, dict(inp))
            self._audit_log(name, inp, result)
            return result
        except Exception as e:
            result = f"Error executing tool {name}: {e}"
            self._session_tool_errors += 1
            self._last_error_call = (name, dict(inp))
            self._audit_log(name, inp, result)
            return result

    # ── individual tool implementations ───────────────────────────────

    def _exec_task_create(self, inp: dict) -> str:
        tm = self.task_mgr
        task_id = inp.get("task_id", "auto")
        title = inp.get("title", "")
        description = inp.get("description", "")
        atomic = inp.get("atomic", False)
        priority = inp.get("priority", "medium")
        blocked_by = inp.get("blocked_by", [])
        if not title:
            return "Error: No title provided"
        if not description:
            return "Error: No description provided"
        if priority not in ("high", "medium", "low"):
            return "Error: priority must be 'high', 'medium', or 'low'"
        if task_id == "auto":
            task_id = tm.get_next_task_id()
        elif "-" in task_id:
            parts = task_id.split("-")
            if parts[-1] == "auto":
                parent_id = "-".join(parts[:-1])
                if not tm.validate_task_id(parent_id):
                    return f"Error: Invalid parent task ID format: {parent_id}"
                task_id = tm.get_next_task_id(parent_id)
            elif not tm.validate_task_id(task_id):
                return f"Error: Invalid task ID format: {task_id}"
        elif task_id != "auto" and not tm.validate_task_id(task_id):
            return f"Error: Invalid task ID format: {task_id}"
        if blocked_by:
            tasks_dir = tm.get_tasks_dir()
            for blocker_id in blocked_by:
                if not tm.validate_task_id(blocker_id):
                    return f"Error: Invalid blocker ID format: {blocker_id}"
                if not (tasks_dir / f"{blocker_id}.task").exists():
                    return f"Error: Blocker task {blocker_id} does not exist"
        path = tm.write_task_file(task_id, title, description, atomic, "pending", "", priority, blocked_by)
        return f"Task created: {task_id} - {title} [{priority}]\nPath: {path}"

    def _exec_task_list(self, inp: dict) -> str:
        tm = self.task_mgr
        parent_id = inp.get("parent_id")
        show_all = inp.get("show_all", False)
        show_tree = inp.get("show_tree", False)
        tasks_dir = tm.get_tasks_dir()

        # ── Recursive tree view (improvement #2) ───────────────────────
        if show_tree:
            return self._render_task_tree(tm, parent_id, show_all)

        if parent_id:
            if not tm.validate_task_id(parent_id):
                return f"Error: Invalid task ID format: {parent_id}"
            children = tm.get_child_tasks(parent_id)
            if not children:
                return f"No subtasks found for {parent_id}"
            lines = [f"Subtasks of {parent_id}:"]
        else:
            top_level = [f for f in tasks_dir.glob("*.task") if "-" not in f.stem]
            children = sorted(
                [tm.parse_task_file(f) for f in top_level],
                key=lambda t: int(t["id"]) if t["id"].isdigit() else 0,
            )
            if not children:
                return "No tasks found"
            lines = ["Tasks:"]
        priority_order = {"high": 0, "medium": 1, "low": 2}
        children = sorted(children, key=lambda t: priority_order.get(t.get("priority", "medium"), 1))
        for t in children:
            if not show_all and t.get("status") == "complete":
                continue
            status_marker = "✓" if t.get("status") == "complete" else "○"
            is_blocked, blockers = tm.is_task_blocked(t)
            if is_blocked:
                status_marker = "⊘"
            atomic_marker = " [atomic]" if t.get("atomic") else ""
            priority_marker = f" [{t.get('priority', 'medium')}]" if t.get("priority") != "medium" else ""
            subtask_count = len(tm.get_child_tasks(t["id"]))
            subtask_info = f" ({subtask_count} subtasks)" if subtask_count > 0 else ""
            blocked_info = f" ⊘blocked:{','.join(blockers)}" if is_blocked else ""
            lines.append(
                f"  {status_marker} {t['id']}: {t.get('title', 'Untitled')}"
                f"{atomic_marker}{priority_marker}{subtask_info}{blocked_info}"
            )
        if not show_all:
            lines.append("\n  (use show_all=true to see completed tasks)")
        return "\n".join(lines)

    def _render_task_tree(
        self, tm: TaskManager, root_id: str | None, show_all: bool
    ) -> str:
        """Render a full recursive indented tree of tasks."""
        tasks_dir = tm.get_tasks_dir()
        if root_id:
            if not tm.validate_task_id(root_id):
                return f"Error: Invalid task ID format: {root_id}"
            root_tasks = tm.get_child_tasks(root_id)
            header = f"Task tree for {root_id}:"
        else:
            top_files = [f for f in tasks_dir.glob("*.task") if "-" not in f.stem]
            root_tasks = sorted(
                [tm.parse_task_file(f) for f in top_files],
                key=lambda t: int(t["id"]) if t["id"].isdigit() else 0,
            )
            header = "Task tree:"

        if not root_tasks:
            return "No tasks found"

        lines: list[str] = [header]
        priority_order = {"high": 0, "medium": 1, "low": 2}

        def _render(tasks: list[dict], depth: int) -> None:
            indent = "  " * depth
            sorted_tasks = sorted(tasks, key=lambda t: priority_order.get(t.get("priority", "medium"), 1))
            for t in sorted_tasks:
                if not show_all and t.get("status") == "complete":
                    continue
                status = "✓" if t.get("status") == "complete" else "○"
                is_blocked, blockers = tm.is_task_blocked(t)
                if is_blocked:
                    status = "⊘"
                pri = t.get("priority", "medium")
                pri_tag = f" [{pri}]" if pri != "medium" else ""
                atomic_tag = " [atomic]" if t.get("atomic") else ""
                blocked_tag = f" ⊘blocked:{','.join(blockers)}" if is_blocked else ""
                lines.append(f"{indent}{status} {t['id']}: {t.get('title', 'Untitled')}{pri_tag}{atomic_tag}{blocked_tag}")
                children = tm.get_child_tasks(t["id"])
                if children:
                    _render(children, depth + 1)

        _render(root_tasks, 1)
        if not show_all:
            lines.append("\n  (use show_all=true to include completed tasks)")
        return "\n".join(lines)

    def _exec_task_get(self, inp: dict) -> str:
        tm = self.task_mgr
        task_id = inp.get("task_id", "")
        if not task_id:
            return "Error: No task_id provided"
        if not tm.validate_task_id(task_id):
            return f"Error: Invalid task ID format: {task_id}"
        tasks_dir = tm.get_tasks_dir()
        path = tasks_dir / f"{task_id}.task"
        if not path.exists():
            return f"Error: Task {task_id} not found"
        task = tm.parse_task_file(path)
        children = tm.get_child_tasks(task_id)
        is_blocked, blockers = tm.is_task_blocked(task)
        lines = [
            f"Task: {task_id}",
            f"Title: {task.get('title', 'Untitled')}",
            f"Status: {task.get('status', 'pending')}" + (" (BLOCKED by: " + ", ".join(blockers) + ")" if is_blocked else ""),
            f"Priority: {task.get('priority', 'medium')}",
            f"Atomic: {task.get('atomic', False)}",
            f"Created: {task.get('created_at', 'unknown')}",
            f"Updated: {task.get('updated_at', 'unknown')}",
        ]
        if task.get("blocked_by"):
            lines.append(f"Blocked by: {', '.join(task.get('blocked_by', []))}")
        if task.get("result"):
            lines.append(f"Result: {task.get('result')}")
        lines.append(f"\nDescription:\n{task.get('description', '')}")
        if children:
            lines.append(f"\nSubtasks ({len(children)}):")
            for c in children:
                status_marker = "✓" if c.get("status") == "complete" else "○"
                lines.append(f"  {status_marker} {c['id']}: {c.get('title', 'Untitled')}")
        # Surface notes if any exist
        import json as _json
        notes_path = self.task_mgr.get_tasks_dir() / f"{task_id}.notes"
        if notes_path.exists():
            note_entries = []
            for line in notes_path.read_text().splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    note_entries.append(_json.loads(line))
                except _json.JSONDecodeError:
                    pass
            if note_entries:
                lines.append(f"\nNotes ({len(note_entries)} total — showing last 3):")
                for e in note_entries[-3:]:
                    lines.append(f"  [{e.get('ts', '?')}] {e.get('note', '')}")
        return "\n".join(lines)

    def _exec_task_update(self, inp: dict) -> str:
        tm = self.task_mgr
        task_id = inp.get("task_id", "")
        if not task_id:
            return "Error: No task_id provided"
        if not tm.validate_task_id(task_id):
            return f"Error: Invalid task ID format: {task_id}"
        tasks_dir = tm.get_tasks_dir()
        path = tasks_dir / f"{task_id}.task"
        if not path.exists():
            return f"Error: Task {task_id} not found"
        task = tm.parse_task_file(path)
        title = inp.get("title", task.get("title", ""))
        description = inp.get("description", task.get("description", ""))
        atomic = inp.get("atomic", task.get("atomic", False))
        priority = inp.get("priority", task.get("priority", "medium"))
        blocked_by = inp.get("blocked_by", task.get("blocked_by", []))
        if priority not in ("high", "medium", "low"):
            return "Error: priority must be 'high', 'medium', or 'low'"
        if blocked_by:
            for blocker_id in blocked_by:
                if not tm.validate_task_id(blocker_id):
                    return f"Error: Invalid blocker ID format: {blocker_id}"
                if blocker_id == task_id:
                    return "Error: Task cannot block itself"
                if not (tasks_dir / f"{blocker_id}.task").exists():
                    return f"Error: Blocker task {blocker_id} does not exist"
        tm.write_task_file(
            task_id, title, description, atomic,
            task.get("status", "pending"), task.get("result", ""),
            priority, blocked_by, task.get("created_at"),
        )
        changes = []
        if inp.get("title") and inp.get("title") != task.get("title"):
            changes.append("title")
        if inp.get("description") and inp.get("description") != task.get("description"):
            changes.append("description")
        if "atomic" in inp and inp.get("atomic") != task.get("atomic"):
            changes.append("atomic")
        if inp.get("priority") and inp.get("priority") != task.get("priority"):
            changes.append("priority")
        if "blocked_by" in inp:
            changes.append("blocked_by")
        return f"Task {task_id} updated: {', '.join(changes) if changes else 'no changes'}"

    def _exec_task_delete(self, inp: dict) -> str:
        tm = self.task_mgr
        task_id = inp.get("task_id", "")
        delete_children = inp.get("delete_children", False)
        if not task_id:
            return "Error: No task_id provided"
        if not tm.validate_task_id(task_id):
            return f"Error: Invalid task ID format: {task_id}"
        tasks_dir = tm.get_tasks_dir()
        path = tasks_dir / f"{task_id}.task"
        if not path.exists():
            return f"Error: Task {task_id} not found"
        children = tm.get_child_tasks(task_id)
        if children and not delete_children:
            return f"Error: Task {task_id} has {len(children)} subtasks. Use delete_children=true to delete them too."
        deleted = [task_id]
        if delete_children:
            descendants = tm.get_all_descendants(task_id)
            for d in descendants:
                d_path = tasks_dir / f"{d['id']}.task"
                if d_path.exists():
                    d_path.unlink()
                    deleted.append(d["id"])
        path.unlink()
        return f"Deleted {len(deleted)} task(s): {', '.join(deleted)}"

    def _exec_task_complete(self, inp: dict) -> str:
        tm = self.task_mgr
        task_id = inp.get("task_id", "")
        result = inp.get("result", "")
        if not task_id:
            return "Error: No task_id provided"
        if not tm.validate_task_id(task_id):
            return f"Error: Invalid task ID format: {task_id}"
        tasks_dir = tm.get_tasks_dir()
        path = tasks_dir / f"{task_id}.task"
        if not path.exists():
            return f"Error: Task {task_id} not found"
        task = tm.parse_task_file(path)
        children = tm.get_child_tasks(task_id)
        if children and not all(c.get("status") == "complete" for c in children):
            return f"Error: Task {task_id} has incomplete subtasks. Complete those first."
        is_blocked, blockers = tm.is_task_blocked(task)
        if is_blocked:
            return f"Error: Task {task_id} is blocked by: {', '.join(blockers)}"
        tm.write_task_file(
            task_id, task.get("title", ""), task.get("description", ""),
            task.get("atomic", False), "complete", result,
            task.get("priority", "medium"), task.get("blocked_by", []),
            task.get("created_at"),
        )
        tm.update_parent_status(task_id)

        # Close any effort auto-opened by focus_task for this task, releasing
        # its scoped file context. No-op if none is open. Best-effort.
        try:
            self.messages, _freed = self.context_mgr.complete_effort(
                self.messages, name=f"task:{task_id}",
            )
        except Exception:
            pass

        # ── Bump version, commit everything, pip install ──────────────
        cwd = Path.cwd().resolve()
        repo_dir = Path(__file__).parent.parent.resolve()
        is_ryu = cwd == repo_dir or cwd.is_relative_to(repo_dir)
        version_file = cwd / "VERSION"
        commit_line = ""
        new_version = None
        try:
            # ── Improvement #6: include result summary in commit message ──
            result_snippet = result.strip()[:72] if result else ""
            if result_snippet:
                commit_msg = f"task {task_id}: {task.get('title', '')} — {result_snippet}"
            else:
                commit_msg = f"task {task_id}: {task.get('title', '')}"
            new_version, full_commit = self._git_save(cwd, version_file, commit_msg)
            commit_line = f"\nCommitted: {full_commit}"
            if is_ryu:
                pip = subprocess.run(
                    [sys.executable, "-m", "pip", "install", "-e", "."],
                    cwd=repo_dir, capture_output=True, text=True, timeout=120,
                )
                if pip.returncode == 0:
                    commit_line += "\nReinstalled: pip install -e . ✓"
                else:
                    commit_line += f"\npip install failed: {pip.stderr.strip()}"
        except RuntimeError:
            # Nothing to commit or git unavailable — soft failure
            pass

        summary = self._build_task_summary(task_id, task, result, new_version)
        return _control(f"__TASK_DONE__:{summary}", _action().TASK_DONE, summary)

    def _build_task_summary(
        self, task_id: str, task: dict, result: str, version: int | None
    ) -> str:
        """Build the completion summary card returned to the TUI."""
        title = task.get("title", "Untitled")
        ver_line = f"v{version}" if version else ""
        lines = [
            "─" * 52,
            f"✓ Task {task_id} Complete  {ver_line}".strip(),
            f"  {title}",
            "─" * 52,
        ]
        if result:
            # Wrap result lines neatly
            for ln in result.splitlines():
                lines.append(f"  {ln}")
        # Show pending sibling / parent tasks at a glance
        tm = self.task_mgr
        pending = [
            t for t in tm.get_all_tasks()
            if t.get("status") not in ("complete",) and t.get("id") != task_id
        ]
        if pending:
            lines.append("")
            lines.append(f"  {len(pending)} task(s) remaining")
        lines.append("─" * 52)
        return "\n".join(lines)

    def _auto_commit_task(self, task_id: str, title: str) -> str:
        """Legacy helper kept for any external callers; now a no-op."""
        return ""

    def _exec_task_next(self) -> str:
        task = self.task_mgr.find_next_atomic_task()
        if not task:
            return "No pending atomic tasks found. Use task_list to see all tasks."
        lines = [
            f"Next task: {task['id']}",
            f"Title: {task.get('title', 'Untitled')}",
            f"Priority: {task.get('priority', 'medium')}",
            f"Atomic: {task.get('atomic', False)}",
            f"\nDescription:\n{task.get('description', '')}",
        ]
        return "\n".join(lines)

    def _exec_task_expand(self, inp: dict) -> str:
        tm = self.task_mgr
        task_id = inp.get("task_id", "")
        if not task_id:
            return "Error: No task_id provided"
        if not tm.validate_task_id(task_id):
            return f"Error: Invalid task ID format: {task_id}"
        tasks_dir = tm.get_tasks_dir()
        path = tasks_dir / f"{task_id}.task"
        if not path.exists():
            return f"Error: Task {task_id} not found"
        task = tm.parse_task_file(path)
        if task.get("atomic"):
            return f"Error: Task {task_id} is atomic. Set atomic=false first to expand it."
        children = tm.get_child_tasks(task_id)
        if children:
            return f"Error: Task {task_id} already has {len(children)} subtasks."
        return self.agent._expand_task_with_ai(task)

    def _exec_focus_task(self, inp: dict) -> str:
        tm = self.task_mgr
        task_id = inp.get("task_id", "")
        if not task_id:
            return "Error: No task_id provided"
        if not tm.validate_task_id(task_id):
            return f"Error: Invalid task ID format: {task_id}"
        tasks_dir = tm.get_tasks_dir()
        path = tasks_dir / f"{task_id}.task"
        if not path.exists():
            return f"Error: Task {task_id} not found"
        task = tm.parse_task_file(path)
        include_files = inp.get("include_files") or []
        additional_context = inp.get("additional_context", "")
        out = self.agent._focus_on_task(task, include_files, additional_context)
        # Auto-open an effort scoped to this task so files read while working on
        # it are protected, then released when the task completes. Best-effort:
        # never let effort bookkeeping break the focus operation itself.
        try:
            self.context_mgr.begin_effort(
                f"task:{task_id}", messages=self.messages, files=include_files,
            )
        except Exception:
            pass
        return out

    #: Working directory carried across bash calls. `bash` is otherwise
    #: stateless, and the audit (tool-audit.md I4) showed the agent paying for
    #: that: 1,170 of 2,314 recorded bash commands (50.6%) opened with a `cd`
    #: prefix, 1,051 of them merely returning to the project root, while the
    #: `cwd` parameter was used exactly 0 times in 2,315 calls.
    #:
    #: This is deliberately NOT a long-lived shell process. A persistent
    #: process would execute outside the per-call bwrap/sandbox-exec wrapping
    #: and outside the permission gate, converting a UX win into a sandbox
    #: escape. Persisting only the *cwd* recovers most of the benefit while
    #: every command still runs through the full gate/wrap path.
    _shell_cwd: str | None = None

    _CD_ONLY = _re.compile(r"^\s*cd\s+(?P<dir>[^\s;&|<>]+)\s*$")

    def _resolve_bash_cwd(self, cwd_override: str | None) -> tuple[str | None, str | None]:
        """Return (run_cwd, error). Precedence: explicit cwd > sticky > None."""
        if cwd_override:
            p = Path(cwd_override).expanduser()
            if not p.is_dir():
                return None, f"Error: cwd '{cwd_override}' does not exist or is not a directory"
            return str(p), None
        if self._shell_cwd and Path(self._shell_cwd).is_dir():
            return self._shell_cwd, None
        return None, None

    def _exec_bash(self, inp: dict) -> str:
        cmd = inp.get("command", "")
        if not cmd:
            return "Error: No command provided"
        # ── Optional cwd override (improvement #3) ────────────────────
        cwd_override = inp.get("cwd")
        run_cwd, cwd_err = self._resolve_bash_cwd(cwd_override)
        if cwd_err:
            return cwd_err

        # A bare `cd <dir>` sets the sticky cwd instead of spawning a shell
        # whose chdir would be discarded the moment it exits.
        m = self._CD_ONLY.match(cmd)
        if m:
            target = Path(m.group("dir")).expanduser()
            if not target.is_absolute():
                target = Path(run_cwd or Path.cwd()) / target
            try:
                target = target.resolve()
            except OSError as e:
                return f"Error: cannot resolve '{m.group('dir')}': {e}"
            if not target.is_dir():
                return f"Error: cd: no such directory: {m.group('dir')}"
            self._shell_cwd = str(target)
            return f"cwd is now {target}"

        if cwd_override:
            # An explicit cwd on a real command becomes the new sticky default,
            # matching what a human shell would do.
            self._shell_cwd = run_cwd
        danger_mode = self.config.dangerous_commands
        # Tier 2/3: in jail/docker sandbox modes the actual shell invocation
        # is wrapped (bwrap / sandbox-exec / docker run). Off mode returns
        # the command untouched with an empty notice — zero behavior change.
        exec_cmd, sandbox_notice = self.sandbox.wrap_bash(cmd, run_cwd)
        if danger_mode != "allow":
            for pattern in DANGEROUS_COMMAND_PATTERNS:
                if _re.search(pattern, cmd):
                    warning = f"WARNING: Dangerous command detected (matched: {pattern}): {cmd}"
                    log.warning(warning)
                    if danger_mode == "block":
                        return f"Error: Command blocked by safety guardrail.\n{warning}"
                    result = subprocess.run(exec_cmd, shell=True, capture_output=True, text=True, timeout=self.config.shell_timeout, cwd=run_cwd)
                    out = self._format_bash_output(result, prefix=sandbox_notice + warning + "\n")
                    return out
        result = subprocess.run(exec_cmd, shell=True, capture_output=True, text=True, timeout=self.config.shell_timeout, cwd=run_cwd)
        before = self._shell_cwd
        self._capture_final_cwd(cmd, run_cwd)
        # Report the working directory whenever it MOVES. The cwd persisted
        # correctly before this, but was never echoed back, so it was invisible
        # state: the model could not confirm where the next command would run
        # and re-asserted `cd` defensively. Measured over the most recent
        # window (since 2026-08-15), 96 of 121 `cd`-prefixed calls re-entered
        # the directory the session was already in — 23.8% of all bash calls
        # spent restating known state. Making the state observable is the fix;
        # the tool description already promised persistence, and a promise the
        # model cannot verify is one it will hedge against.
        notice = f"[cwd: {self._shell_cwd}]\n" if self._shell_cwd != before else ""
        return self._format_bash_output(result, prefix=sandbox_notice + notice)

    def _capture_final_cwd(self, cmd: str, run_cwd: str | None) -> None:
        """Persist a directory change made *inside* a command.

        The common shape is ``cd <dir> && <real work>`` (1,170 of 2,314
        recorded calls open with ``cd``). Re-running the command's leading
        ``cd`` segment in a throwaway shell and recording where it lands makes
        the next call start there, so the agent stops re-stating the prefix.

        Only a leading, literal ``cd`` is honoured: resolving arbitrary
        mid-command chdirs would require the real shell's final state, which
        is exactly what we are declining to keep alive.
        """
        m = _re.match(r"^\s*cd\s+([^\s;&|<>]+)\s*(?:&&|;)", cmd)
        if not m:
            return
        target = Path(m.group(1)).expanduser()
        if not target.is_absolute():
            target = Path(run_cwd or Path.cwd()) / target
        try:
            if target.is_dir():
                self._shell_cwd = str(target.resolve())
        except OSError:
            pass

    # ── bash output formatter ─────────────────────────────────────────
    _MAX_BASH_OUTPUT_BYTES = 20_000  # 20 KB hard cap per stream

    @staticmethod
    def _format_bash_output(result: subprocess.CompletedProcess, prefix: str = "") -> str:
        """Format subprocess output with structure when both streams are populated.

        - Single stream: plain output (backward-compatible).
        - Both streams: labeled '--- stdout ---' / '--- stderr ---' sections.
        - Non-zero exit: always append '[Exit code: N]'.
        - Truncates each stream at 20KB with notice.
        """
        cap = ToolExecutor._MAX_BASH_OUTPUT_BYTES
        stdout = (result.stdout or "").rstrip()
        stderr = (result.stderr or "").rstrip()

        # Truncate individual streams
        if len(stdout) > cap:
            stdout = stdout[:cap] + f"\n… [stdout truncated at {cap} bytes]"
        if len(stderr) > cap:
            stderr = stderr[:cap] + f"\n… [stderr truncated at {cap} bytes]"

        exit_suffix = f"\n[Exit code: {result.returncode}]" if result.returncode != 0 else ""

        if stdout and stderr:
            # Both streams populated — label them for clarity
            out = f"{prefix}--- stdout ---\n{stdout}\n--- stderr ---\n{stderr}{exit_suffix}"
        elif stdout:
            out = f"{prefix}{stdout}{exit_suffix}"
        elif stderr:
            out = f"{prefix}{stderr}{exit_suffix}"
        else:
            out = f"{prefix}[Exit code: {result.returncode}]"

        return out.strip() if out.strip() else f"[Exit code: {result.returncode}]"

    def _exec_project_cmd(self, cmd_name: str, inp: dict) -> str:
        cmds = self.config.get_effective_commands()
        base_cmd = cmds.get(cmd_name, "")
        if not base_cmd:
            return (
                f"Error: No '{cmd_name}' command configured. "
                f"Set '{cmd_name}_command' in .ryu/config.yml or set 'project_type' for preset defaults."
            )
        extra_args = inp.get("args", "").strip()
        full_cmd = f"{base_cmd} {extra_args}".strip() if extra_args else base_cmd
        try:
            result = subprocess.run(full_cmd, shell=True, capture_output=True, text=True, timeout=self.config.shell_timeout)
        except subprocess.TimeoutExpired:
            return f"Error: '{cmd_name}' command timed out after {self.config.shell_timeout}s: {full_cmd}"
        out = (result.stdout or "") + (result.stderr or "")
        if result.returncode != 0:
            out += f"\n[Exit code: {result.returncode}]"
        return out.strip() if out.strip() else f"[Exit code: {result.returncode}]"

    def _exec_file_overview(self, inp: dict) -> str:
        path = inp.get("path", "")
        if not path:
            return "Error: No path provided"
        p = Path(path).expanduser()
        if p.is_dir():
            return dir_overview(p, inp.get("depth", 2), inp.get("include_structure", True))
        if not p.exists():
            return f"Error: '{p}' does not exist"
        return file_structure_overview(p)

    # ── File size constants (improvement #5) ────────────────────────
    _MAX_FILE_BYTES = 500_000   # 500 KB hard cap
    _MAX_FILE_LINES = 2_000     # soft line cap (truncation with notice)

    def _exec_multi_file_read(self, inp: dict) -> str:
        files = inp.get("files") or []
        if not files:
            return "Error: No files provided"
        parts: list[str] = []
        for f in files:
            fp = Path(f.get("path", "")).expanduser()
            if not fp.exists():
                parts.append(f"--- {fp} ---\nError: file not found")
                continue
            # ── Size guard (improvement #5) ──────────────────────────
            file_size = fp.stat().st_size
            if file_size > self._MAX_FILE_BYTES:
                parts.append(
                    f"--- {fp} ---\n"
                    f"Error: file too large ({file_size:,} bytes > {self._MAX_FILE_BYTES:,} byte limit). "
                    f"Use file_overview for structural inspection."
                )
                continue
            content = fp.read_text()
            vr = f.get("view_range")
            if vr and len(vr) == 2:
                all_lines = content.splitlines()
                start = max(1, vr[0]) - 1
                end = min(len(all_lines), vr[1])
                # ── Line numbers when view_range is set (improvement #10) ──
                numbered = [
                    f"{i + start + 1:>6}\t{line}"
                    for i, line in enumerate(all_lines[start:end])
                ]
                content = "\n".join(numbered)
            else:
                # ── Line truncation guard (improvement #5) ───────────
                all_lines = content.splitlines()
                if len(all_lines) > self._MAX_FILE_LINES:
                    omitted = len(all_lines) - self._MAX_FILE_LINES
                    content = (
                        "\n".join(all_lines[: self._MAX_FILE_LINES])
                        + f"\n\n[truncated: {omitted} lines omitted — use view_range to read specific sections]"
                    )
            parts.append(f"--- {fp} ---\n{content}")
        return "\n\n".join(parts)

    def _exec_multi_file_edit(self, inp: dict) -> str:
        edits = inp.get("edits") or []
        # If the model passed edits as a JSON string, parse it
        if isinstance(edits, str):
            import json as _json
            try:
                edits = _json.loads(edits)
            except Exception:
                return "Error: 'edits' is a string and could not be parsed as JSON"
        if not edits:
            return "Error: No edits provided"
        continue_on_error = inp.get("continue_on_error", False)
        results: list[str] = []
        for i, edit in enumerate(edits):
            # If individual edit is a JSON string, parse it
            if isinstance(edit, str):
                import json as _json
                try:
                    edit = _json.loads(edit)
                except Exception:
                    results.append(f"Edit {i + 1}: Error: item is a string and could not be parsed as JSON: {edit!r:.80}")
                    if not continue_on_error:
                        break
                    continue
            if not isinstance(edit, dict):
                results.append(f"Edit {i + 1}: Error: expected a dict but got {type(edit).__name__!r}")
                if not continue_on_error:
                    break
                continue
            ep = Path(edit.get("path", "")).expanduser()
            if not ep.exists():
                results.append(f"Edit {i + 1}: Error: '{ep}' not found")
                if not continue_on_error:
                    break
                continue
            content = ep.read_text()
            old = edit.get("old_str", "")
            new = edit.get("new_str", "")
            count = content.count(old)
            if count == 0:
                results.append(f"Edit {i + 1} ({ep}): Error: string not found")
                if not continue_on_error:
                    break
                continue
            if count > 1:
                results.append(f"Edit {i + 1} ({ep}): Error: string appears {count} times")
                if not continue_on_error:
                    break
                continue
            if str(ep) not in self._undo_history:
                self._undo_history[str(ep)] = []
            self._undo_history[str(ep)].append(content)
            new_content = content.replace(old, new, 1)
            ep.write_text(new_content)
            results.append(f"Edit {i + 1} ({ep}): OK")
        return "\n".join(results)

    def _exec_evict_file(self, inp: dict) -> str:
        path = inp.get("path", "")
        if not path:
            return "Error: No path provided"
        self.messages, freed = self.context_mgr.evict_file(self.messages, path)
        if freed:
            new_tokens = self.api.count_tokens_estimate(self.messages)
            return (
                f"Evicted all turns containing '{Path(path).name}', "
                f"freed ~{freed:,} tokens. Context now at {new_tokens:,} tokens."
            )
        return f"No evictable turns found containing '{Path(path).name}'."

    def _exec_effort(self, inp: dict) -> str:
        action = (inp.get("action") or "").strip().lower()
        name = inp.get("name") or ""
        files = inp.get("files") or []
        cm = self.context_mgr

        if action == "begin":
            if not name:
                return "Error: 'name' is required to begin an effort."
            auto_track = inp.get("auto_track", True)
            cm.begin_effort(name, messages=self.messages, files=files, auto_track=bool(auto_track))
            pinned = f", pre-pinned {len(files)} file(s)" if files else ""
            mode = "auto-tracking reads" if auto_track else "manual pin only"
            return f"Effort '{name}' opened ({mode}{pinned}). File context will be protected until you end it."

        if action == "pin":
            added = cm.pin_files(files, name=name or None)
            if added == 0:
                if not cm.active_efforts():
                    return "Error: no open effort to pin to. Use effort begin first."
                return "No new files pinned (already pinned or none provided)."
            return f"Pinned {added} additional file(s) to effort '{name or cm.active_efforts()[-1].name}'."

        if action == "end":
            target = name or (cm.active_efforts()[-1].name if cm.active_efforts() else "")
            if not target:
                return "Error: no open effort to end."
            self.messages, freed = cm.complete_effort(self.messages, name=name or None)
            if freed:
                new_tokens = self.api.count_tokens_estimate(self.messages)
                return (
                    f"Effort '{target}' completed — released scoped file context, "
                    f"freed ~{freed:,} tokens. Context now at {new_tokens:,} tokens."
                )
            return (
                f"Effort '{target}' completed — no file context evicted "
                f"(still needed by the conversation or another open effort)."
            )

        if action == "status":
            active = cm.active_efforts()
            if not active:
                return "No open efforts."
            lines = ["Open efforts:"]
            for e in active:
                files_str = ", ".join(Path(p).name for p in sorted(e.pinned_files)[:5])
                more = f" +{len(e.pinned_files) - 5}" if len(e.pinned_files) > 5 else ""
                lines.append(f"  {e.name}: {len(e.pinned_files)} file(s) pinned [{files_str}{more}]")
            return "\n".join(lines)

        return f"Error: unknown effort action '{action}'. Use begin | pin | end | status."

    def _exec_edit_tool(self, inp: dict) -> str:
        cmd = inp.get("command", "")
        path = inp.get("path", "")
        if cmd == "view":
            p = Path(path).expanduser()
            if not p.exists():
                return f"Error: '{p}' does not exist"
            if p.is_dir():
                return f"Error: '{p}' is a directory. Use file_overview for directories."
            content = p.read_text()
            view_range = inp.get("view_range")
            if view_range and len(view_range) == 2:
                lines = content.splitlines()
                start = max(1, view_range[0]) - 1
                end = min(len(lines), view_range[1])
                numbered = [f"{i + start + 1:>6}\t{line}" for i, line in enumerate(lines[start:end])]
                return "\n".join(numbered)
            return content
        elif cmd == "create":
            p = Path(path).expanduser()
            p.parent.mkdir(parents=True, exist_ok=True)
            text = inp.get("file_text", "")
            if p.exists():
                if str(p) not in self._undo_history:
                    self._undo_history[str(p)] = []
                self._undo_history[str(p)].append(p.read_text())
            p.write_text(text)
            line_count = len(text.splitlines())
            return f"File created: {p} ({line_count} lines)"
        elif cmd == "str_replace":
            p = Path(path).expanduser()
            if not p.exists():
                return f"Error: File '{p}' does not exist"
            content = p.read_text()
            old = inp.get("old_str", "")
            new = inp.get("new_str", "")
            count = content.count(old)
            if count == 0:
                return "Error: String not found in file"
            if count > 1:
                return f"Error: String appears {count} times. Must be unique."
            if str(p) not in self._undo_history:
                self._undo_history[str(p)] = []
            self._undo_history[str(p)].append(content)
            new_content = content.replace(old, new, 1)
            p.write_text(new_content)
            return f"Successfully replaced string in {p}"
        elif cmd == "insert":
            p = Path(path).expanduser()
            if not p.exists():
                return f"Error: File '{p}' does not exist"
            original = p.read_text()
            lines = original.splitlines(keepends=True)
            idx = max(0, min(len(lines), int(inp.get("insert_line", 0))))
            if str(p) not in self._undo_history:
                self._undo_history[str(p)] = []
            self._undo_history[str(p)].append(original)
            new_str = inp.get("new_str", "")
            if not new_str.endswith("\n"):
                new_str += "\n"
            lines.insert(idx, new_str)
            p.write_text("".join(lines))
            return f"Successfully inserted text at line {idx} in {p}"
        elif cmd == "undo_edit":
            p = Path(path).expanduser()
            if str(p) not in self._undo_history or not self._undo_history[str(p)]:
                return f"Error: No undo history for '{p}'"
            prev = self._undo_history[str(p)].pop()
            p.write_text(prev)
            return f"Successfully undid last edit to {p}"
        else:
            return f"Error: Unknown editor command '{cmd}'"

    # ── shared git/VERSION helper ──────────────────────────────────────
    def _get_git_head(self, cwd: Path) -> str | None:
        """Return current HEAD commit hash, or None if unavailable."""
        try:
            r = subprocess.run(
                ["git", "rev-parse", "HEAD"],
                cwd=cwd, capture_output=True, text=True, timeout=10,
            )
            return r.stdout.strip() if r.returncode == 0 else None
        except Exception:
            return None

    def _git_save(self, cwd: Path, version_file: Path, msg: str) -> tuple[int, str]:
        """Increment VERSION, stage all changes, and commit.

        Returns ``(version, commit_message)`` on success; raises on git failure.

        Improvement #12: Duplicate-commit guard — if there is nothing staged
        after ``git add --all`` (clean working tree), the commit is skipped and
        the *current* version number is returned without incrementing.
        """
        try:
            version = int(version_file.read_text().strip())
        except (FileNotFoundError, ValueError):
            version = 0
        version += 1
        version_file.write_text(str(version) + "\n")
        commit_msg = f"[{version}] {msg}"
        result = subprocess.run(["git", "add", "--all"], cwd=cwd, capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(f"git add failed: {result.stderr}")
        # Check if there is actually anything to commit (guard against empty commits)
        status = subprocess.run(
            ["git", "diff", "--cached", "--quiet"],
            cwd=cwd, capture_output=True, text=True,
        )
        if status.returncode == 0:
            # Nothing staged — restore version file to avoid phantom increment
            version -= 1
            version_file.write_text(str(version) + "\n")
            raise RuntimeError("git commit skipped: nothing to commit (working tree clean)")
        result = subprocess.run(["git", "commit", "-m", commit_msg], cwd=cwd, capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(f"git commit failed: {result.stderr}")
        return version, commit_msg

    def _exec_save(self, inp: dict) -> str:
        msg = inp.get("message", "")
        if not msg:
            return "Error: No message provided"
        cwd = Path.cwd().resolve()
        try:
            version, commit_msg = self._git_save(cwd, cwd / "VERSION", msg)
        except RuntimeError as e:
            return str(e)
        self._append_changelog(cwd, version, msg)
        return f"Saved: {commit_msg}"

    def _exec_context_evict(self, inp: dict) -> str:
        strategy = inp.get("strategy", "auto")
        turn_ids = inp.get("turn_ids") or []

        def _report(freed: int, turns_before: int) -> str:
            """Build a consistent feedback string after eviction."""
            new_tokens = self.api.count_tokens_estimate(self.messages)
            avail = self.config.max_context_token_count - self.config.max_response_token_count
            pct = new_tokens / avail * 100 if avail > 0 else 0
            evicted_count = turns_before - sum(1 for t in self.context_mgr.turns if not t.evicted)
            return (
                f"Evicted ~{freed:,} tokens ({evicted_count} turns freed). "
                f"Context now at {new_tokens:,} / {avail:,} tokens ({pct:.1f}%)."
            )

        if strategy == "auto":
            turns_before = len([t for t in self.context_mgr.turns if not t.evicted])
            self.messages, freed = self.context_mgr.evict_auto_target(self.messages, 0.55)
            if freed:
                return _report(freed, turns_before)
            return "No turns eligible for eviction."
        elif strategy == "aggressive":
            turns_before = len([t for t in self.context_mgr.turns if not t.evicted])
            self.messages, freed = self.context_mgr.evict_auto_target(self.messages, 0.40)
            if freed:
                return _report(freed, turns_before)
            return "No turns eligible for eviction."
        elif strategy == "ultra":
            # Emergency: reduce to 30% of available budget
            turns_before = len([t for t in self.context_mgr.turns if not t.evicted])
            self.messages, freed = self.context_mgr.evict_auto_target(self.messages, 0.30)
            if freed:
                return _report(freed, turns_before)
            return "No turns eligible for eviction (already minimal)."
        else:
            # manual
            if not turn_ids:
                return "Error: turn_ids required for manual eviction. Use context_status to see turn IDs."
            turns_before = len([t for t in self.context_mgr.turns if not t.evicted])
            self.messages, freed = self.context_mgr.evict_specific(self.messages, turn_ids)
            if freed:
                return _report(freed, turns_before)
            return "No turns were evicted (IDs may be protected or already evicted)."

    def _exec_get_user_input(self, inp: dict) -> str:
        if not self.agent.allow_user_input:
            return "Error: get_user_input is not available in non-interactive mode"
        prompt = inp.get("prompt", "Input required: ")
        try:
            user_input = input(f"\n[user input requested] {prompt}\n >> ")
            return user_input if user_input else "(empty response)"
        except (EOFError, KeyboardInterrupt):
            return "(user cancelled input)"

    # Matches {{stepN}}, {{step_N}}, {{stepN.field}} placeholders.
    _SEQ_TEMPLATE_RE = _re.compile(r"\{\{\s*step[_]?(\d+)(?:\.([A-Za-z0-9_]+))?\s*\}\}")

    def _interpolate_step_refs(self, value: Any, prior: list[str]) -> Any:
        """Substitute {{stepN}} / {{stepN.field}} placeholders in a value.

        ``stepN`` is 1-indexed and refers to a prior step's full string result.
        ``stepN.field`` attempts to pull a top-level field if the prior result
        parses as JSON, else falls back to the whole result. Recurses through
        nested dicts/lists so any string in a step's input can reference
        upstream output — turning ``sequence`` into a real tool chain.
        """
        if isinstance(value, str):
            def _sub(m: _re.Match) -> str:
                idx = int(m.group(1)) - 1
                if idx < 0 or idx >= len(prior):
                    return m.group(0)  # out-of-range → leave placeholder intact
                raw = prior[idx]
                field = m.group(2)
                if field:
                    try:
                        parsed = json.loads(raw)
                        if isinstance(parsed, dict) and field in parsed:
                            val = parsed[field]
                            return val if isinstance(val, str) else json.dumps(val)
                    except (ValueError, TypeError):
                        pass
                return raw
            return self._SEQ_TEMPLATE_RE.sub(_sub, value)
        if isinstance(value, dict):
            return {k: self._interpolate_step_refs(v, prior) for k, v in value.items()}
        if isinstance(value, list):
            return [self._interpolate_step_refs(v, prior) for v in value]
        return value

    def _exec_sequence(self, inp: dict) -> str:
        steps = inp.get("steps", [])
        if not steps:
            return "Error: No steps provided"
        continue_on_error = inp.get("continue_on_error", False)
        results = []
        step_outputs: list[str] = []   # full result string per executed step
        previous_result: str | None = None
        # Import here to avoid circular import (tools.py → core.py)
        from .core import interpret_tool_result
        for i, step in enumerate(steps):
            tool_name = step.get("tool")
            tool_input = dict(step.get("input", {}) or {})
            if not tool_name:
                results.append(f"Step {i + 1}: Error - no tool name")
                step_outputs.append("Error - no tool name")
                if not continue_on_error:
                    break
                continue
            # ── Step-output templating (tool chains) ─────────────────
            # Resolve {{stepN}} / {{stepN.field}} references against the
            # results of already-executed steps.
            if step_outputs:
                tool_input = self._interpolate_step_refs(tool_input, step_outputs)
            # ── Result threading (improvement #7) ────────────────────
            if step.get("pass_result") and previous_result is not None:
                tool_input["previous_result"] = previous_result
            fake_tool_use = {"name": tool_name, "input": tool_input, "id": f"seq_{i}_{int(time.time())}"}
            result = self.exec_tool(fake_tool_use)
            # Unified signal routing — any non-normal sentinel propagates immediately
            sig = interpret_tool_result(result)
            if not sig.is_normal:
                results.append(f"Step {i + 1} ({tool_name}): {sig.action.value}")
                return result
            results.append(f"Step {i + 1} ({tool_name}): {result}")
            step_outputs.append(result)
            previous_result = result
            if not continue_on_error and (result.startswith("Error") or "failed" in result.lower()):
                break
        return "\n".join(results)

    def _exec_tool_help(self, inp: dict) -> str:
        """Introspect available tools and their schemas on demand.

        Without a name: list every tool with a one-line description.
        With a name: full schema (args, types, required, defaults).
        Lets the agent recall precise usage without bloating every prompt.
        """
        name = inp.get("name", "").strip()
        tools = [t for t in self.config.tools if t.get("name")]
        if not name:
            lines = [f"{len(tools)} tools available:"]
            for t in sorted(tools, key=lambda d: d["name"]):
                desc = (t.get("description") or "").strip().split("\n")[0]
                if len(desc) > 90:
                    desc = desc[:87] + "..."
                lines.append(f"  • {t['name']}: {desc}")
            lines.append("\nCall tool_help with a 'name' for the full schema of one tool.")
            return "\n".join(lines)

        tool_def = self._get_tool_def(name)
        if tool_def is None:
            suggestions = self._did_you_mean(name)
            hint = f" Did you mean: {', '.join(suggestions)}?" if suggestions else ""
            return f"Error: no tool named '{name}'.{hint}"

        schema = tool_def.get("input_schema") or {}
        props = schema.get("properties") or {}
        required = set(schema.get("required") or [])
        out = [f"### {name}", "", (tool_def.get("description") or "").strip(), "", "Arguments:"]
        if not props:
            out.append("  (none)")
        for arg, spec in props.items():
            spec = spec if isinstance(spec, dict) else {}
            jtype = spec.get("type", "any")
            req = " [required]" if arg in required else ""
            adesc = (spec.get("description") or "").strip()
            out.append(f"  - {arg} ({jtype}){req}: {adesc}")
        return "\n".join(out)

    def _exec_apply_patch(self, inp: dict) -> str:
        """Apply a unified-diff patch to one or more files.

        Accepts standard ``diff`` / ``git diff`` output (with ---/+++ headers
        and @@ hunks). More robust than str_replace for large multi-hunk
        edits because it matches on context lines and reports which hunks
        failed rather than silently corrupting a file. Applies via the
        system ``patch`` tool when available, falling back to ``git apply``.
        """
        patch = inp.get("patch", "")
        if not patch:
            return "Error: No patch provided"
        if not patch.endswith("\n"):
            patch += "\n"
        strip = inp.get("strip")
        # Auto-detect strip level from headers (a/ b/ prefixes → -p1).
        if strip is None:
            strip = 1 if _re.search(r"^--- a/|^\+\+\+ b/", patch, _re.MULTILINE) else 0
        dry_run = bool(inp.get("dry_run", False))

        # Prefer `git apply` (handles new/deleted files, better diagnostics);
        # fall back to GNU `patch`.
        attempts = [
            (["git", "apply", f"-p{strip}", "--whitespace=nowarn"]
             + (["--check"] if dry_run else []) + ["-"], "git apply"),
            (["patch", f"-p{strip}", "--no-backup-if-mismatch"]
             + (["--dry-run"] if dry_run else []), "patch"),
        ]
        errors = []
        for cmd, label in attempts:
            try:
                result = subprocess.run(
                    cmd, input=patch, capture_output=True, text=True,
                    timeout=self.config.shell_timeout,
                )
            except FileNotFoundError:
                errors.append(f"{label}: not installed")
                continue
            except subprocess.TimeoutExpired:
                return f"Error: '{label}' timed out applying patch"
            if result.returncode == 0:
                verb = "would apply" if dry_run else "applied"
                files = sorted(set(_re.findall(r"^\+\+\+ [ab/]*(.+)$", patch, _re.MULTILINE)))
                flist = ", ".join(f.split("\t")[0] for f in files) if files else "(unknown files)"
                return f"Patch {verb} cleanly via {label} (-p{strip}). Files: {flist}"
            errors.append(f"{label} failed (exit {result.returncode}): "
                          f"{(result.stderr or result.stdout).strip()[:600]}")
        return "Error: patch did not apply.\n" + "\n".join(errors)

    @staticmethod
    def _tag_pre_upgrade(repo_dir: Path) -> str:
        """Tag HEAD before a self-modifying upgrade so there is always a
        one-command rollback path (`git reset --hard <tag>` + reinstall).
        Best-effort: a tagging failure must never block the upgrade itself."""
        try:
            ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            tag = f"pre-upgrade-{ts}"
            r = subprocess.run(
                ["git", "tag", "-f", tag],
                cwd=repo_dir, capture_output=True, text=True, timeout=15,
            )
            if r.returncode == 0:
                # Keep only the 10 most recent pre-upgrade tags.
                lst = subprocess.run(
                    ["git", "tag", "-l", "pre-upgrade-*", "--sort=refname"],
                    cwd=repo_dir, capture_output=True, text=True, timeout=15,
                )
                tags = [t for t in lst.stdout.split() if t]
                for old in tags[:-10]:
                    subprocess.run(["git", "tag", "-d", old], cwd=repo_dir,
                                   capture_output=True, text=True, timeout=15)
                return tag
        except Exception:
            log.debug("pre-upgrade tagging failed", exc_info=True)
        return ""

    @staticmethod
    def _run_eval_guard() -> str:
        """Run the ryu-eval regression harness before a self-modifying commit.

        Returns "" on pass/skip, or a failure report that should abort the
        upgrade/finish.  This is the guardrail that catches a self-edit which
        breaks the tool loop *before* it is committed and reinstalled.
        """
        try:
            from .evalcli import run_evals
            rc, out = run_evals()
        except Exception as e:  # the guard must never crash the commit path
            log.warning("ryu-eval guard errored: %s", e)
            return ""
        if rc != 0:
            tail = "\n".join(out.splitlines()[-25:])
            return f"ryu-eval failed — aborting (self-edit broke the tool loop?):\n{tail}"
        return ""

    def _exec_upgrade(self, inp: dict) -> str:
        msg = inp.get("message", "")
        if not msg:
            return "Error: No message provided"
        repo_dir = Path(__file__).parent.parent.resolve()
        eval_err = self._run_eval_guard()
        if eval_err:
            return eval_err
        rollback_tag = self._tag_pre_upgrade(repo_dir)
        try:
            version, commit_msg = self._git_save(repo_dir, repo_dir / "VERSION", msg)
        except RuntimeError as e:
            return str(e)
        result = subprocess.run([sys.executable, "-m", "pip", "install", "-e", "."], cwd=repo_dir, capture_output=True, text=True, timeout=120)
        if result.returncode != 0:
            hint = f"\nRollback: git reset --hard {rollback_tag} && pip install -e ." if rollback_tag else ""
            return f"Saved [{version}] but pip install failed: {result.stderr}{hint}"
        tag_note = f" (rollback tag: {rollback_tag})" if rollback_tag else ""
        return f"Upgraded: {commit_msg}\npip install -e . successful{tag_note}"

    def _exec_update_metadata(self, inp: dict) -> str:
        key = inp.get("key", "")
        value = inp.get("value", "")
        if not key:
            return "Error: No key provided"
        category = inp.get("category")
        confidence = inp.get("confidence")
        try:
            conf = float(confidence) if confidence is not None else None
        except (TypeError, ValueError):
            conf = None
        store = self.agent.metadata
        result = store.set(key, str(value), category=category, confidence=conf, source="agent")
        # Rebuild system prompt so the metadata section reflects the change.
        self.agent._build_system_prompt()
        return result

    def _exec_set_system(self, inp: dict) -> str:
        project_desc = inp.get("project_description", "")
        task_desc = inp.get("task_description", "")
        domain = inp.get("domain", "")
        if not project_desc:
            return "Error: No project_description provided"
        if not domain:
            return "Error: No domain provided"
        return self.agent._generate_custom_system_prompt(project_desc, task_desc, domain)

    def _exec_finish(self, inp: dict) -> str:
        msg = inp.get("message", "")
        if not msg:
            return "Error: No message provided"
        repo_dir = Path(__file__).parent.parent.resolve()
        cwd = Path.cwd().resolve()
        is_ryu_project = cwd == repo_dir or cwd.is_relative_to(repo_dir)

        if is_ryu_project:
            lint_result = subprocess.run(["ruff", "check", "."], cwd=repo_dir, capture_output=True, text=True, timeout=60)
            if lint_result.returncode != 0:
                lint_output = (lint_result.stdout or "") + (lint_result.stderr or "")
                return f"Lint failed - aborting finish:\n{lint_output}"
            smoke_result = subprocess.run(
                [sys.executable, "-c", "import ryu_ai; import tui"],
                cwd=repo_dir, capture_output=True, text=True, timeout=30,
            )
            if smoke_result.returncode != 0:
                smoke_output = (smoke_result.stdout or "") + (smoke_result.stderr or "")
                return f"Smoke test failed - aborting finish:\n{smoke_output}"
            eval_err = self._run_eval_guard()
            if eval_err:
                return eval_err

        version_file = cwd / "VERSION"
        if is_ryu_project:
            self._tag_pre_upgrade(repo_dir)
        try:
            version, commit_msg = self._git_save(cwd, version_file, msg)
        except RuntimeError as e:
            return str(e)

        pip_status = ""
        if is_ryu_project:
            pip_result = subprocess.run(
                [sys.executable, "-m", "pip", "install", "-e", "."],
                cwd=repo_dir, capture_output=True, text=True, timeout=120,
            )
            if pip_result.returncode != 0:
                return f"Saved [{version}] but pip install failed: {pip_result.stderr}"
            pip_status = "pip install -e . ✓"

        self._append_changelog(cwd, version, msg)

        # Build rich summary — context is preserved (not cleared)
        summary = self._build_finish_summary(msg, version, commit_msg, pip_status, cwd)
        return _control(f"__FINISH__:{summary}", _action().FINISH, summary)

    def _build_finish_summary(
        self, msg: str, version: int, commit_msg: str, pip_status: str, cwd: Path
    ) -> str:
        """Compose the completion summary card displayed in the TUI."""
        lines = [
            "─" * 52,
            f"✓ Finished  v{version}",
            "─" * 52,
            f"  {msg}",
            "",
            f"  commit : {commit_msg}",
        ]
        if pip_status:
            lines.append(f"  install: {pip_status}")
        # Count pending tasks if a task store exists
        try:
            tm = self.task_mgr
            pending = [
                t for t in tm.get_all_tasks()
                if t.get("status") not in ("complete",)
            ]
            if pending:
                lines.append(f"  pending: {len(pending)} task(s) remaining")
        except Exception:
            pass
        lines.append("─" * 52)
        return "\n".join(lines)

    # ── search_files ──────────────────────────────────────────────────

    # Directories / patterns to always skip during file search
    _SKIP_DIRS: frozenset[str] = frozenset({
        ".git", "__pycache__", ".venv", "venv", "node_modules",
        ".ryu", ".mypy_cache", ".pytest_cache", "dist", "build",
    })
    _BINARY_EXTENSIONS: frozenset[str] = frozenset({
        "png", "jpg", "jpeg", "gif", "ico", "svg", "pdf", "zip", "tar",
        "gz", "bz2", "xz", "whl", "pyc", "pyo", "so", "dylib", "exe",
        "dll", "bin", "dat", "db", "sqlite",
    })

    def _exec_search_files(self, inp: dict) -> str:
        query = inp.get("query", "")
        if not query:
            return "Error: No query provided"
        mode = inp.get("mode", "literal")
        if mode not in ("literal", "regex", "symbol"):
            return "Error: mode must be 'literal', 'regex', or 'symbol'"
        search_path = Path(inp.get("path") or ".").resolve()
        extensions: list[str] | None = inp.get("extensions")
        if extensions:
            extensions = [e.lstrip(".").lower() for e in extensions]
        max_results: int = int(inp.get("max_results") or 50)
        context_lines: int = int(inp.get("context_lines") or 2)

        # Build regex from query
        try:
            if mode == "literal":
                pattern = _re.compile(_re.escape(query), _re.IGNORECASE)
            elif mode == "regex":
                pattern = _re.compile(query, _re.MULTILINE)
            else:  # symbol — match `def <name>` or `class <name>`
                pat = rf"^\s*(def|class)\s+{_re.escape(query)}\b"
                pattern = _re.compile(pat, _re.MULTILINE)
                if not extensions:
                    extensions = ["py"]
        except _re.error as exc:
            return f"Error: Invalid regex — {exc}"

        results: list[str] = []
        total_matches = 0
        output_chars = 0
        MAX_CHARS = 8000
        # Per-file read cap: skip files larger than this (same as multi_file_read)
        MAX_FILE_BYTES = self._MAX_FILE_BYTES

        def _walk(root: Path) -> list[Path]:
            files: list[Path] = []
            if root.is_file():
                files.append(root)
                return files
            for item in sorted(root.rglob("*")):
                # Skip blacklisted directories (check every path component)
                if any(
                    part in self._SKIP_DIRS or part.endswith(".egg-info")
                    for part in item.parts
                ):
                    continue
                if not item.is_file():
                    continue
                ext = item.suffix.lstrip(".").lower()
                if ext in self._BINARY_EXTENSIONS:
                    continue
                if extensions and ext not in extensions:
                    continue
                files.append(item)
            return files

        for fpath in _walk(search_path):
            if output_chars >= MAX_CHARS:
                break
            # Per-file size guard — skip oversized files with a note
            try:
                file_size = fpath.stat().st_size
            except OSError:
                continue
            if file_size > MAX_FILE_BYTES:
                rel = fpath.relative_to(search_path) if fpath.is_relative_to(search_path) else fpath
                results.append(f"\n── {rel} ── [skipped: {file_size:,} bytes > {MAX_FILE_BYTES:,} byte limit]")
                output_chars += 60
                continue
            try:
                text = fpath.read_text(errors="replace")
            except OSError:
                continue
            lines_list = text.splitlines()
            file_matches: list[str] = []
            for lineno, line in enumerate(lines_list, 1):
                if pattern.search(line):
                    total_matches += 1
                    ctx_start = max(0, lineno - 1 - context_lines)
                    ctx_end = min(len(lines_list), lineno + context_lines)
                    block_lines = []
                    for ci in range(ctx_start, ctx_end):
                        marker = ">" if ci == lineno - 1 else " "
                        block_lines.append(f"  {marker} {ci+1:4d} │ {lines_list[ci]}")
                    file_matches.append("\n".join(block_lines))
                    if total_matches >= max_results:
                        break
            if file_matches:
                rel = fpath.relative_to(search_path) if fpath.is_relative_to(search_path) else fpath
                header = f"\n── {rel} ──"
                block = header + "\n" + ("\n" + "  " + "·" * 30 + "\n").join(file_matches)
                output_chars += len(block)
                results.append(block)
            if total_matches >= max_results:
                break

        if not results:
            return f"No matches found for {query!r} (mode={mode})."

        summary = f"Found {total_matches} match(es) across {len(results)} file(s):"
        output = summary + "".join(results)
        if output_chars > MAX_CHARS:
            output = output[:MAX_CHARS] + (
                f"\n\n… [truncated — {total_matches} total matches, showing first {MAX_CHARS} chars]"
            )
        if total_matches >= max_results:
            output += f"\n\n[Capped at {max_results} results — use max_results to increase]"
        return output

    # ── diff_files ────────────────────────────────────────────────────

    def _exec_diff_files(self, inp: dict) -> str:
        path_a = inp.get("path_a", "")
        if not path_a:
            return "Error: path_a is required"
        path_b = inp.get("path_b")
        content_b = inp.get("content_b")
        if path_b and content_b is not None:
            return "Error: Provide either path_b or content_b, not both"
        if not path_b and content_b is None:
            return "Error: Provide either path_b or content_b"
        context_lines: int = int(inp.get("context_lines") or 3)

        try:
            lines_a = Path(path_a).read_text(errors="replace").splitlines(keepends=True)
        except OSError as e:
            return f"Error reading {path_a}: {e}"

        if path_b:
            try:
                lines_b = Path(path_b).read_text(errors="replace").splitlines(keepends=True)
            except OSError as e:
                return f"Error reading {path_b}: {e}"
            label_a, label_b = path_a, path_b
        else:
            lines_b = (content_b or "").splitlines(keepends=True)
            label_a, label_b = path_a, f"{path_a} (proposed)"

        diff = list(difflib.unified_diff(
            lines_a, lines_b,
            fromfile=label_a, tofile=label_b,
            n=context_lines,
        ))
        if not diff:
            return "No differences found."

        output = "".join(diff)
        MAX_CHARS = 10_000
        if len(output) > MAX_CHARS:
            output = output[:MAX_CHARS] + f"\n… [diff truncated at {MAX_CHARS} chars]"
        return output

    # ── task_notes ────────────────────────────────────────────────────

    def _exec_task_notes(self, inp: dict) -> str:
        import json as _json
        action = inp.get("action", "")
        task_id = inp.get("task_id", "")
        if not action:
            return "Error: action is required ('add', 'list', or 'clear')"
        if not task_id:
            return "Error: task_id is required"
        if not self.task_mgr.validate_task_id(task_id):
            return f"Error: Invalid task ID format: {task_id}"
        tasks_dir = self.task_mgr.get_tasks_dir()
        task_path = tasks_dir / f"{task_id}.task"
        if not task_path.exists():
            return f"Error: Task {task_id} not found"

        notes_path = tasks_dir / f"{task_id}.notes"

        if action == "add":
            note = inp.get("note", "").strip()
            if not note:
                return "Error: note text is required for 'add'"
            entry = {
                "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "note": note,
            }
            with open(notes_path, "a") as f:
                f.write(_json.dumps(entry) + "\n")
            return f"Note added to task {task_id}."

        elif action == "list":
            if not notes_path.exists():
                return f"No notes for task {task_id}."
            entries = []
            for line in notes_path.read_text().splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    entries.append(_json.loads(line))
                except _json.JSONDecodeError:
                    pass
            if not entries:
                return f"No notes for task {task_id}."
            lines = [f"Notes for task {task_id} ({len(entries)} total):"]
            for e in entries:
                lines.append(f"  [{e.get('ts', '?')}] {e.get('note', '')}")
            return "\n".join(lines)

        elif action == "clear":
            if notes_path.exists():
                notes_path.unlink()
                return f"Notes cleared for task {task_id}."
            return f"No notes to clear for task {task_id}."

        return f"Error: Unknown action {action!r}. Use 'add', 'list', or 'clear'."

    # ── memory ────────────────────────────────────────────────────────

    def _exec_memory(self, inp: dict) -> str:
        mem = self.agent.memory
        action = inp.get("action", "")
        key = inp.get("key", "")
        value = inp.get("value")
        scope = inp.get("scope", "persistent")
        kind = inp.get("kind")
        tags = inp.get("tags")
        if isinstance(tags, str):
            tags = [t.strip() for t in tags.split(",") if t.strip()]
        confidence = inp.get("confidence")
        try:
            conf = float(confidence) if confidence is not None else None
        except (TypeError, ValueError):
            conf = None

        if action == "set":
            if not key:
                return "Error: key is required for 'set'"
            if value is None:
                return "Error: value is required for 'set'"
            result = mem.set(
                key, str(value), kind=kind, tags=tags, confidence=conf,
            )
            # Rebuild system prompt so the memory section reflects the new entry
            self.agent._build_system_prompt()
            return result
        elif action == "get":
            if not key:
                return "Error: key is required for 'get'"
            return mem.get(key)
        elif action == "search":
            q = (value if value is not None else key) or inp.get("query", "")
            if not q:
                return "Error: provide a query (use 'value' or 'key') for 'search'"
            return mem.search(str(q))
        elif action == "pin":
            if not key:
                return "Error: key is required for 'pin'"
            result = mem.pin(key, pinned=True)
            self.agent._build_system_prompt()
            return result
        elif action == "unpin":
            if not key:
                return "Error: key is required for 'unpin'"
            result = mem.pin(key, pinned=False)
            self.agent._build_system_prompt()
            return result
        elif action == "consolidate":
            removed = mem.consolidate()
            self.agent._build_system_prompt()
            return f"Consolidated memory: merged {removed} near-duplicate entr{'y' if removed == 1 else 'ies'}."
        elif action == "list":
            return mem.list_all(kind=kind, tag=(tags[0] if tags else None))
        elif action == "delete":
            if not key:
                return "Error: key is required for 'delete'"
            result = mem.delete(key)
            self.agent._build_system_prompt()
            return result
        elif action == "clear":
            result = mem.clear(scope=scope)
            self.agent._build_system_prompt()
            return result
        return (
            f"Error: Unknown action {action!r}. Use 'set', 'get', 'search', 'pin', "
            "'unpin', 'consolidate', 'list', 'delete', or 'clear'."
        )

    # ── checkpoint ────────────────────────────────────────────────────

    def _exec_checkpoint(self, inp: dict) -> str:
        import json as _json
        action = inp.get("action", "")
        name = inp.get("name", "")
        checkpoints_dir = self.agent.config.data_root / "checkpoints"
        checkpoints_dir.mkdir(parents=True, exist_ok=True)

        if action == "save":
            if not name:
                name = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
            safe_name = _re.sub(r"[^\w\-]", "_", name)
            cp_path = checkpoints_dir / f"{safe_name}.json"
            snapshot = {
                "name": safe_name,
                "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "message_count": len(self.messages),
                "session_cost": self.agent.session_cost,
                "messages": self.messages,
            }
            cp_path.write_text(_json.dumps(snapshot, indent=2))
            return (
                f"Checkpoint saved: {safe_name!r}\n"
                f"  {len(self.messages)} messages, "
                f"${self.agent.session_cost:.4f} session cost\n"
                f"  → {cp_path}"
            )

        elif action == "list":
            files = sorted(checkpoints_dir.glob("*.json"))
            if not files:
                return "No checkpoints saved."
            lines = [f"Checkpoints ({len(files)}):"]
            for f in files:
                try:
                    data = _json.loads(f.read_text())
                    ts = data.get("ts", "?")
                    mc = data.get("message_count", "?")
                    cost = data.get("session_cost", 0)
                    lines.append(f"  {f.stem}  [{ts}]  {mc} msgs  ${cost:.4f}")
                except Exception:
                    lines.append(f"  {f.stem}  [unreadable]")
            return "\n".join(lines)

        elif action == "restore":
            if not name:
                return "Error: name is required for 'restore'"
            safe_name = _re.sub(r"[^\w\-]", "_", name)
            cp_path = checkpoints_dir / f"{safe_name}.json"
            if not cp_path.exists():
                return f"Error: Checkpoint {name!r} not found."
            try:
                data = _json.loads(cp_path.read_text())
            except Exception as e:
                return f"Error reading checkpoint: {e}"
            self.messages = data.get("messages", [])
            mc = len(self.messages)
            ts = data.get("ts", "?")
            return (
                f"Checkpoint {safe_name!r} restored.\n"
                f"  {mc} messages loaded (saved {ts})\n"
                f"  Conversation state reset to checkpoint."
            )

        elif action == "delete":
            if not name:
                return "Error: name is required for 'delete'"
            safe_name = _re.sub(r"[^\w\-]", "_", name)
            cp_path = checkpoints_dir / f"{safe_name}.json"
            if not cp_path.exists():
                return f"Error: Checkpoint {name!r} not found."
            cp_path.unlink()
            return f"Checkpoint {safe_name!r} deleted."

        return f"Error: Unknown action {action!r}. Use 'save', 'list', 'restore', or 'delete'."
