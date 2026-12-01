"""Tool execution engine — dispatches model tool_use calls to implementations."""

from __future__ import annotations

import contextvars
import difflib
import hashlib
import json
import logging
import os
import re as _re
import select
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter as _Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

import httpx

from .config import DANGEROUS_COMMAND_PATTERNS
from .file_overview import dir_overview, file_structure_overview
from .locking import file_lock
from .redact import redact, redact_obj
from .tasks import PARKED_STATUSES, TaskConflict, TaskFileEncodingError, TaskManager, is_actionable


def _run_group(cmd: str, *, timeout: float | None, cwd: Any = None) -> subprocess.CompletedProcess:
    """``subprocess.run(cmd, shell=True, capture_output=True, text=True)`` that
    kills the whole process group on timeout.

    ``subprocess.run`` only kills ``/bin/sh``; its children are reparented and
    keep running. A fresh session makes the shell a group leader, so one
    ``killpg`` takes the grandchildren with it.
    """
    with subprocess.Popen(
        cmd,
        shell=True,
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    ) as proc:
        try:
            out, err = proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except OSError:
                proc.kill()
            try:
                out, err = proc.communicate(timeout=5)
            except subprocess.TimeoutExpired:
                out, err = "", ""
            assert timeout is not None  # communicate() only times out with one
            raise subprocess.TimeoutExpired(cmd, timeout, output=out, stderr=err) from None
    return subprocess.CompletedProcess(cmd, proc.returncode, out, err)


def _action() -> Any:
    """Lazy handle on ``core.ToolAction`` (core imports tools -> circular)."""
    from .core import ToolAction

    return ToolAction


class NothingToCommit(RuntimeError):
    """``_git_save`` found a clean tree: no commit, and not a failure."""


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

_LINT_TARGET_SUFFIXES = (
    "/",
    ".py",
    ".pyi",
    ".js",
    ".jsx",
    ".ts",
    ".tsx",
    ".go",
    ".rs",
    ".java",
    ".c",
    ".cc",
    ".cpp",
    ".h",
    ".hpp",
)


def _is_path_target(token: str) -> bool:
    """True when *token* is a lint target (``.``, ``./...``, ``src/app.py``).

    Deliberately narrow: subcommand words (``clippy``, ``checkstyle:check``) and
    flag values (``100`` in ``--max-line-length 100``) must survive, because
    dropping them would rewrite ``cargo clippy`` into ``cargo src/``.
    """
    if token in (".", "..", "*"):
        return True
    if token.startswith(("./", "../")):
        return True
    if token.startswith("-"):
        return False
    return token.endswith(_LINT_TARGET_SUFFIXES)


class ToolExecutor:
    """Executes tool calls on behalf of a Ryu agent instance."""

    _TOOL_ALIASES: dict[str, str] = {
        "read": "multi_file_read",
        "read_file": "multi_file_read",
        "view": "multi_file_read",
        "edit": "multi_file_edit",
        "edit_file": "multi_file_edit",
        "write": "multi_file_edit",
        "create": "multi_file_edit",
        "grep": "search_files",
        "glob": "search_files",
        "rg": "search_files",
        "ls": "file_overview",
        "tree": "file_overview",
        "list_dir": "file_overview",
        "shell": "bash",
        "exec": "bash",
        "run_command": "bash",
        "search": "search_files",
        "save": "finish",
    }

    _CSV_ARRAY_ARGS: frozenset[tuple[str, str]] = frozenset({("memory", "tags")})

    PARALLEL_SAFE: frozenset[str] = frozenset(
        {
            "multi_file_read",
            "file_overview",
            "search_files",
            "git",
            "memory_list",
            "memory_get",
            "task_list",
            "task_get",
            "agent_list",
            "agent_get",
            "drive_status",
        }
    )
    """Read-only tools with no shared mutable state and no interactivity.

    A run of consecutive calls to these may execute concurrently: none emits a
    loop-control signal, none mutates files, tasks, or context, and none blocks
    on the user (``get_user_input`` is deliberately excluded despite its ``read``
    capability). Order of *results* is preserved regardless of completion order.
    """

    #: Tools that mutate live loop state or require interactive control and
    #: therefore must execute synchronously.
    _SYNC_ONLY_TOOLS: frozenset[str] = frozenset(
        {
            "job",
            "clear_context",
            "compact",
            "finish",
            "get_user_input",
            "set_system",
        }
    )

    _lock: threading.Lock = threading.Lock()
    _prefetch: dict[str, str] = {}

    def __init__(self, agent: Ryu) -> None:
        self.agent = agent
        #: Decided once, when the executor is built, not at each write: a guard
        #: run later in the same process (pytest imported, or an in-process
        #: pytest setting PYTEST_CURRENT_TEST) must not relabel live calls.
        self._origin = self._audit_origin()
        self._task_mgr: TaskManager | None = None
        self._lock = threading.Lock()
        #: Files written through tools, per job owner (None = leader). A commit
        #: stages only its owner's files so a parallel worker's half-done edits
        #: never land in another scope's commit.
        self._scope_writes: dict[str | None, set[str]] = {}
        #: Dirty-path signatures per job owner, taken when its task scope opens,
        #: so shell-made edits since then can be attributed at commit time.
        self._scope_snaps: dict[str | None, dict[str, tuple]] = {}
        self._stage_note = ""
        self._prefetch = {}
        self._jobs: dict[str, dict[str, Any]] = {}
        self._job_seq: int = 0
        #: Finished background jobs whose result has not yet been handed to the
        #: model. Drained by the turn loops (core + agents) at the point where
        #: tool results are appended, and by the TUI when it is idle, so a job's
        #: completion arrives as a conversation event instead of waiting for the
        #: model to remember to poll ``job(action='status')``.
        self._job_completions: list[dict[str, Any]] = []
        self._job_monitor_thread: threading.Thread | None = None
        #: Socket shell tasks call (``ryu-notify``) to report their own outcome.
        #: Started on demand, alongside the monitor.
        self._notify_server: Any = None
        #: The agent that owns the tool calls executing on THIS thread. Background
        #: jobs record it so their completion notice can be delivered to the
        #: agent that spawned them instead of always to the leader. Thread-local
        #: because dispatch runs each subagent in its own worker thread.
        self._owner_local = threading.local()
        self._shell_cwds = {}
        #: tool_use_id -> stub text for a result the model has already seen.
        #: Filled when the result is appended, drained by ``apply_stubs`` one
        #: assistant turn later (see ``_apply_result_policy``). Guarded because
        #: concurrently dispatched subagents share this executor: a drain must
        #: remove only the ids it actually applied, or one agent's turn would
        #: discard stubs queued for a peer that has not read its result yet.
        self._stub_queue: dict[str, str] = {}
        self._stub_lock = threading.Lock()
        self._session_tool_counts: dict[str, int] = {}
        self._session_tool_errors: int = 0
        self._session_tool_total: int = 0
        self._last_error_call: tuple[str, dict] | None = None
        self._audit_session_id: str = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        self._tool_def_index: dict[str, dict] = {}
        self._tool_def_index_len: int = 0
        self._rebuild_tool_def_index()
        self._handlers: dict[str, Any] = self._build_handler_registry()
        self._handlers.update(getattr(self.config, "plugin_handlers", {}) or {})
        from .permissions import PermissionManager

        self.permissions = PermissionManager.from_config(self.config)
        from .sandbox import SandboxPolicy

        self._sandbox = SandboxPolicy.from_config(self.config, project_root=self.project_root)

    @property
    def sandbox(self):
        """The sandbox policy, bound to the *active session's* project.

        Derived on read rather than re-pointed by a session-switch callback.
        A callback has to be wired, and a missed wiring is silent: the policy
        keeps project A's write roots while the UI shows project B, so the
        session can write outside its own project. Binding here cannot be
        missed — every path that acts on the filesystem goes through this
        property.
        """
        policy = self._sandbox
        try:
            root = self.project_root
            if Path(policy.project_root) != root:
                policy.project_root = root
        except Exception:
            pass
        return policy

    @sandbox.setter
    def sandbox(self, value) -> None:
        self._sandbox = value

    def _rebuild_tool_def_index(self) -> None:
        """Build O(1) name→tool_def lookup from config.tools.

        Called at init and whenever the active project's tool set changes
        (see :meth:`bind_to_project`).
        """
        self._tool_def_index = {t.get("name"): t for t in self.config.tools if t.get("name")}
        self._tool_def_index_len = len(self.config.tools)

    def bind_to_project(self) -> None:
        """Re-point everything the executor captured from the boot project.

        ``config``, ``api`` and ``.ryu`` are per project (v411) and the agent
        rebinds them on a switch, but the executor is built once. State frozen
        at construction therefore keeps describing the project the process
        booted in: a session switched to a project whose ``tool_set`` offers
        more tools still resolves only the boot project's, and one switched to
        ``permission_mode: plan`` keeps the old mode — running the new
        project's work under the previous project's permission grant.

        ``sandbox``, ``fleet``, the sticky cwd and the task store already
        derive on read and need nothing here; these two hold real state.
        """
        try:
            from .permissions import PermissionManager

            self.permissions = PermissionManager.from_config(self.config)
        except Exception:  # noqa: BLE001 - a bad config must not break the switch
            log.warning("could not re-derive permissions for %s", self.project_root, exc_info=True)
        self._rebuild_tool_def_index()

    def _offered_capabilities(self) -> list[str]:
        """Capabilities whose specialist tool was actually in the active set.

        Without this, every bash call that does a specialist's job reads as a
        BYPASS, including the ones made from a toolset that never offered the
        tool. That conflates two different failures: a model that preferred
        the shell, and a harness that left it no choice. The first is fixed by
        a better description, the second by a bigger toolset.
        """
        from .toolstats import CAPABILITIES

        tools = getattr(self.config, "tools", None) or []
        names = {t.get("name") for t in tools if isinstance(t, dict) and t.get("name")}
        return sorted(
            cap for cap, spec in CAPABILITIES.items() if spec["tool"] and spec["tool"] in names
        )

    def _build_handler_registry(self) -> dict[str, Any]:
        return {
            "task_create": self._exec_task_create,
            "task_list": self._exec_task_list,
            "task_get": self._exec_task_get,
            "task_update": self._exec_task_update,
            "task_delete": self._exec_task_delete,
            "task_complete": self._exec_task_complete,
            "bash": self._exec_bash,
            "job": self._exec_job,
            "build": lambda inp: self._exec_project_cmd("build", inp),
            "run": lambda inp: self._exec_project_cmd("run", inp),
            "test": self._exec_test,
            "lint": self._exec_lint,
            "git": self._exec_git,
            "file_overview": self._exec_file_overview,
            "multi_file_read": self._exec_multi_file_read,
            "multi_file_edit": self._exec_multi_file_edit,
            "clear_context": self._exec_clear_context,
            "get_user_input": self._exec_get_user_input,
            "compact": self._exec_compact,
            "sequence": self._exec_sequence,
            "set_system": self._exec_set_system,
            "finish": self._exec_finish,
            "search_files": self._exec_search_files,
            "fetch_result": self._exec_fetch_result,
            "memory": self._exec_memory,
            "memory_list": self._exec_memory_list,
            "memory_get": self._exec_memory_get,
            "update_metadata": self._exec_update_metadata,
            "projects": self._exec_projects,
            "orchestrate": self._exec_orchestrate,
            "image_generate": self._exec_image_generate,
            "agent_create": lambda inp: self._exec_agent_tool("agent_create", inp),
            "agent_dispatch": lambda inp: self._exec_agent_tool("agent_dispatch", inp),
            "agent_collect": lambda inp: self._exec_agent_tool("agent_collect", inp),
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

        A handler whose definition lives in ``config.all_tools`` but not in the
        active ``config.tools`` is not a mismatch: the tool set deliberately
        withheld it from this session.  ``get_user_input`` is exempt outright
        when the agent is non-interactive -- ``Ryu.__init__`` strips it from
        both lists while leaving the handler registered.  Only a handler with
        no definition anywhere is orphaned.
        """
        warnings: list[str] = []
        warnings.extend(getattr(self.config, "plugin_errors", []) or [])
        active = [t for t in (getattr(self.config, "tools", None) or []) if isinstance(t, dict)]
        available = [t for t in (getattr(self.config, "all_tools", None) or []) if isinstance(t, dict)]
        declared = {n for t in active if (n := t.get("name"))}
        known = declared | {n for t in available if (n := t.get("name"))}
        composed = {n for t in active if (n := t.get("name")) and "composed" in t}
        handled = set(self._handlers)
        if getattr(self.agent, "allow_user_input", True) is False:
            handled.discard("get_user_input")

        for name in sorted(declared - handled - composed):
            warnings.append(f"tool '{name}' declared in tools.json has no handler")
        for name in sorted(handled - known):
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

    @property
    def fleet(self):
        """The orchestration ledger for the *active session's* project.

        Derived on read rather than cached: ``data_root`` is per project now
        (v411), so the ledger file moves with the session. Deriving means the
        ledger cannot be left pointing at a project the session has left —
        the same reason the sandbox and sticky cwd are bound here rather than
        re-pointed by a switch callback. ``FleetLedger`` holds no in-memory
        state (every mutation re-reads under a lock), so a fresh wrapper per
        access costs one small file read and nothing else.
        """
        from .fleet import FleetLedger

        root = getattr(self.config, "data_root", None)
        return FleetLedger(Path(root) if root is not None else self.project_root / ".ryu")

    @property
    def project_root(self) -> Path:
        """The active session's project directory.

        Every filesystem-facing tool resolves against this rather than the
        process cwd, so a session pointed at another project acts there for
        real — bash, save, finish, search display paths and project metadata.
        """
        root = getattr(self.agent, "project_root", None)
        return Path(root) if root is not None else Path.cwd()

    @property
    def task_mgr(self) -> TaskManager:
        """Task store of the project THIS CALL belongs to, not the terminal's.

        A cached manager rebound on switch was wrong under concurrent turns:
        a turn pinned to project B rebinds the executor globally, so project
        A's in-flight ``task_create`` landed in B's store. ``project_root`` is
        turn-scoped (ContextVar), so deriving per call keeps each turn in its
        own store and the steady state is still a dict-free attribute read.
        """
        root = self.project_root
        mgr = getattr(self, "_task_mgr", None)
        if mgr is None or (mgr.root or Path.cwd()) != root:
            mgr = TaskManager(root)
            self._task_mgr = mgr
        return mgr

    @task_mgr.setter
    def task_mgr(self, value: TaskManager) -> None:
        self._task_mgr = value

    @staticmethod
    def _trunc_call_arg(s: Any, n: int, full: bool) -> str:
        text = str(s)
        if full or len(text) <= n:
            return text
        return text[: n - 3] + "..."

    _CALL_FORMATTERS: dict[str, Any] = {
        "task_create": lambda i, f, t: (
            f"task_create: {i.get('task_id', 'auto')} - {t(i.get('title', ''), 40, f)}"
            + (f" [{i.get('priority', 'medium')}]" if i.get("priority", "medium") != "medium" else "")
        ),
        "task_list": lambda i, f, t: (
            f"task_list: {i.get('parent_id', '') or '(top)'}"
            + (" (all)" if i.get("show_all", False) else "")
        ),
        "task_get": lambda i, f, t: f"task_get: {i.get('task_id', '')}",
        "task_update": lambda i, f, t: f"task_update: {i.get('task_id', '')}",
        "task_delete": lambda i, f, t: f"task_delete: {i.get('task_id', '')}",
        "task_complete": lambda i, f, t: f"task_complete: {i.get('task_id', '')}",
        "bash": lambda i, f, t: f"bash: {t(i.get('command', ''), 80, f)}",
        "job": lambda i, f, t: (
            f"job: {i.get('action') or ('status' if i.get('id') else 'list')} {i.get('id', '')}".rstrip()
        ),
        "build": lambda i, f, t: (
            "build"
            + (f"[{i.get('target')}]" if i.get("target") else "")
            + f": {t(i.get('args', ''), 60, f)}"
        ),
        "run": lambda i, f, t: (
            "run"
            + (f"[{i.get('target')}]" if i.get("target") else "")
            + f": {t(i.get('args', ''), 60, f)}"
        ),
        "test": lambda i, f, t: (
            "test"
            + (f"[{i.get('target')}]" if i.get("target") else "")
            + f": {t(i.get('args', ''), 60, f)}"
        ),
        "lint": lambda i, f, t: (
            "lint"
            + (f"[{i.get('target')}]" if i.get("target") else "")
            + (" --fix" if i.get("fix") else "")
            + (f": {t(i.get('paths', ''), 50, f)}" if i.get("paths") else "")
        ),
        "git": lambda i, f, t: (
            f"git: {i.get('subcommand', '')}"
            + (f" {t(str(i.get('args', '')), 50, f)}" if i.get("args") else "")
            + (f" -m {t(str(i.get('message', '')), 40, f)!r}" if i.get("message") else "")
            + (
                f" ({len(i['files'])} file(s))"
                if isinstance(i.get("files"), list) and i["files"]
                else ""
            )
        ).strip(),
        "file_overview": lambda i, f, t: f"file_overview: {t(i.get('path', ''), 60, f)}",
        "multi_file_read": lambda i, f, t: f"multi_file_read: {len(i.get('files', []))} files",
        "multi_file_edit": lambda i, f, t: f"multi_file_edit: {len(i.get('edits', []))} edits",
        "clear_context": lambda i, f, t: "clear_context",
        "get_user_input": lambda i, f, t: f"get_user_input: {t(i.get('prompt', ''), 50, f)}",
        "compact": lambda i, f, t: f"compact: {t(i.get('summary', ''), 50, f)}",
        "sequence": lambda i, f, t: (
            "sequence: "
            + " -> ".join(
                (s.get("tool") or ("switch" if "switch" in s else "?")) if isinstance(s, dict) else "?"
                for s in i.get("steps", [])
            )
        ),
        "finish": lambda i, f, t: f"finish: {t(i.get('message', ''), 50, f)}",
        "set_system": lambda i, f, t: f"set_system: {t(i.get('domain', ''), 30, f)}",
        "search_files": lambda i, f, t: f"search_files: {t(i.get('query', ''), 50, f)} [{i.get('mode', 'literal')}]",
        "fetch_result": lambda i, f, t: f"fetch_result: {t(i.get('id', ''), 32, f)}",
        "memory": lambda i, f, t: f"memory: {i.get('action', '')} {i.get('key', '')}",
        "memory_list": lambda i, f, t: f"memory_list: {i.get('query') or i.get('kind') or i.get('tag') or 'all'}",
        "memory_get": lambda i, f, t: f"memory_get: {i.get('key') or ', '.join(i.get('keys') or [])}",
        "update_metadata": lambda i, f, t: f"update_metadata: {i.get('action', 'set')} {i.get('key', '')}".rstrip(),
        "orchestrate": lambda i, f, t: (
            f"orchestrate: {i.get('action', 'list')} {t(i.get('workflow', ''), 40, f)}".rstrip()
        ),
        "image_generate": lambda i, f, t: (
            f"image_generate: {t(i.get('prompt', ''), 60, f)}"
            f" [{i.get('provider') or 'auto'}"
            + (f", {i['count']}x" if i.get("count") else "")
            + "]"
        ),
        "agent_create": lambda i, f, t: f"agent_create: {t(i.get('name', ''), 40, f)}",
        "agent_dispatch": lambda i, f, t: (
            f"agent_dispatch: {len(i.get('dispatches', []))} task(s) → {', '.join(d.get('agent_id', '?') for d in i.get('dispatches', [])[:5])}"
        ),
        "agent_send": lambda i, f, t: f"agent_send: {i.get('agent_id', '')} — {t(i.get('message', ''), 40, f)}",
        "agent_collect": lambda i, f, t: f"agent_collect: {i.get('agent_id') or 'all'}",
        "agent_list": lambda i, f, t: "agent_list",
        "agent_get": lambda i, f, t: f"agent_get: {i.get('agent_id', '')}",
        "advisory": lambda i, f, t: (
            f"advisory: {t(i.get('text', ''), 48, f)}" if i.get("text") else "advisory: read board"
        ),
        "drive_start": lambda i, f, t: f"drive_start: {t(i.get('goal', ''), 48, f)}",
        "drive_status": lambda i, f, t: f"drive_status: {i.get('drive_id', 'all')}",
        "drive_close": lambda i, f, t: f"drive_close: {i.get('drive_id', '')}",
        "projects": lambda i, f, t: (
            f"projects: {i.get('action', 'list')}"
            + (
                " → " + ", ".join(str(p) for p in i.get("projects") or [i.get("project", "?")][:4])
                if i.get("action") == "dispatch"
                else ""
            )
        ),
    }

    def format_tool_call(self, name: str, inp: dict, full: bool = False) -> str:
        formatter = self._CALL_FORMATTERS.get(name)
        formatted = formatter(inp, full, self._trunc_call_arg) if formatter else f"{name}"
        if inp.get("async"):
            formatted += " [async]"
        return formatted

    @staticmethod
    def truncate_output(text: str, max_len: int) -> str:
        text = text.replace("\n", " ").strip()
        if len(text) <= max_len:
            return text
        return text[: max_len - 3] + "..."

    def _get_tool_def(self, name: str) -> dict[str, Any] | None:
        """O(1) lookup via pre-built index; lazily rebuilds if tools list grew."""
        if len(self.config.tools) != self._tool_def_index_len:
            self._rebuild_tool_def_index()
        return self._tool_def_index.get(name)

    def _exec_composed_tool(self, tool_def: dict[str, Any], inp: dict[str, Any]) -> str:
        composed = tool_def.get("composed", {})
        comp_type = composed.get("type")
        if comp_type == "sequence":
            def _map_steps(raw_steps: list[dict[str, Any]]) -> list[dict[str, Any]]:
                mapped: list[dict[str, Any]] = []
                for step in raw_steps:
                    if not isinstance(step, dict):
                        continue
                    s = dict(step)
                    if "input_map" in s or "tool" in s:
                        input_map = s.pop("input_map", {}) or {}
                        tool_input = {
                            k: inp.get(v) for k, v in input_map.items() if inp.get(v) is not None
                        }
                        if s.get("input"):
                            tool_input.update(s.get("input") or {})
                        s["input"] = tool_input
                    for branch_key in ("on_success", "on_true", "on_failure", "on_false"):
                        if isinstance(s.get(branch_key), list):
                            s[branch_key] = _map_steps(s[branch_key])
                    if isinstance(s.get("switch"), dict):
                        sw = dict(s["switch"])
                        if isinstance(sw.get("cases"), dict):
                            sw["cases"] = {
                                ck: _map_steps(cv) if isinstance(cv, list) else cv
                                for ck, cv in sw["cases"].items()
                            }
                        if isinstance(sw.get("default"), list):
                            sw["default"] = _map_steps(sw["default"])
                        s["switch"] = sw
                    mapped.append(s)
                return mapped

            steps = _map_steps(composed.get("steps", []) or [])
            return self._exec_sequence(
                {
                    "steps": steps,
                    "continue_on_error": bool(composed.get("continue_on_error", False)),
                }
            )
        else:
            return f"Error: Unknown composed type '{comp_type}'"

    _AUDIT_MAX_BYTES = 8 * 1024 * 1024

    @staticmethod
    def _audit_origin() -> str:
        """``test`` when running under pytest, else ``live``.

        Test fixtures were writing into the real ``.ryu/audit.log`` (34
        ``no_such_tool`` + 13 ``bash_exec_typo`` entries are pure fixture
        pollution). Any usage analytics built on this log would otherwise
        train on ryu's own test suite. Tagging is cheaper and more honest than
        trying to stop every test from touching the store.

        Keyed on ``PYTEST_CURRENT_TEST``, not ``"pytest" in sys.modules``: the
        eval guard imports pytest into the live process (evalcli.py:46), after
        which every live call was tagged ``test`` for the rest of the session.
        """
        return "test" if "PYTEST_CURRENT_TEST" in os.environ else "live"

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

    def _audit_session(self) -> str:
        """The trace file's session id, so effectiveness can join audit and trace."""
        try:
            path = getattr(getattr(self.agent, "tracer", None), "path", None)
        except Exception:
            path = None
        if path is not None:
            return Path(path).stem.removeprefix("session_")
        return self._audit_session_id

    def _audit_log(self, tool_name: str, tool_input: dict[str, Any], result: str) -> None:
        audit_path = self.config.data_root / "audit.log"
        try:
            entry = {
                "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "session": self._audit_session(),
                "origin": getattr(self, "_origin", None) or self._audit_origin(),
                "tool": tool_name,
                "input": redact_obj(tool_input),
                "result_len": len(result),
                "result_preview": redact(result)[:500] if result else "",
                "error": result.startswith("Error") if result else False,
                "cap": self._offered_capabilities(),
            }
            # The lock spans rotation and append. Rotating outside it can move
            # the file out from under a sibling's open handle, and two
            # processes rotating at once can each roll a different file.
            with file_lock(audit_path), self._lock:
                self._rotate_audit_log(audit_path)
                with open(audit_path, "a") as f:
                    f.write(json.dumps(entry) + "\n")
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

    #: Chat-template control tokens a model can leak into the function-name
    #: slot. One such name reached the audit log verbatim:
    #: ``multi_file_read<|channel|>analysis``.
    _TEMPLATE_NOISE = _re.compile(r"<\|.*", _re.DOTALL)

    @classmethod
    def _sanitise_tool_name(cls, name: str) -> str:
        """Reduce a model-emitted name to a dispatchable tool id.

        Tool names are ``[a-z0-9_]``. Anything from the first ``<|`` control
        token onwards is template noise, never part of the name, and dispatching
        on it produced a ``no_such_tool`` plus a ``difflib`` guess.
        """
        return cls._TEMPLATE_NOISE.sub("", name).strip()

    def _did_you_mean(self, name: str, *, limit: int = 3) -> list[str]:
        """Return close tool-name matches for a typo'd/unknown tool name."""
        candidates = list(self._handlers) + [t.get("name") for t in self.config.tools if t.get("name")]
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
        return True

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

        missing = [r for r in required if r not in inp or inp.get(r) in (None, "")]
        if missing:
            req_list = ", ".join(f"'{r}'" for r in missing)
            return (
                f"Error: tool '{name}' missing required argument(s): {req_list}. "
                f"Required: {required}. Provided: {sorted(inp)}."
            )

        if props and schema.get("additionalProperties") is not True:
            allowed = set(props) | {"previous_result", "async"}
            unknown = [k for k in inp if k not in allowed]
            if unknown:
                hints = difflib.get_close_matches(unknown[0], list(props), n=1, cutoff=0.5)
                hint = f" Did you mean '{hints[0]}'?" if hints else ""
                return (
                    f"Error: tool '{name}' got unexpected argument(s): "
                    f"{', '.join(unknown)}.{hint} Valid arguments: {sorted(props)}."
                )

        for key, val in inp.items():
            if key == "async" and key not in props:
                if not self._type_ok(val, "boolean"):
                    return (
                        f"Error: tool '{name}' argument 'async' should be boolean, "
                        f"got {type(val).__name__}."
                    )
                continue
            spec = props.get(key)
            if not isinstance(spec, dict):
                continue
            if (name, key) in self._CSV_ARRAY_ARGS and isinstance(val, str):
                # The description advertises a comma string and the handler splits
                # it; keep the coercion rule in code so tools.json stays pure JSON Schema.
                continue
            jtype = spec.get("type")
            if jtype and not self._type_ok(val, jtype):
                return f"Error: tool '{name}' argument '{key}' should be {jtype}, got {type(val).__name__}."
            enum = spec.get("enum")
            if isinstance(enum, list) and enum and val not in enum:
                near = difflib.get_close_matches(str(val), [str(e) for e in enum], n=1, cutoff=0.5)
                hint = f" Did you mean '{near[0]}'?" if near else ""
                return (
                    f"Error: tool '{name}' argument '{key}' got invalid value {val!r}.{hint} "
                    f"Allowed: {enum}."
                )
            item_err = self._validate_items(name, key, spec, val)
            if item_err is not None:
                return item_err
        return None

    @classmethod
    def _validate_items(cls, name: str, key: str, spec: dict, val: Any) -> str | None:
        """Validate one level into an array whose ``items`` is an object schema.

        Recorded failure mode: three ``multi_file_edit`` calls omitted ``path``
        inside ``edits`` items and reached the handler, which only found out
        when ``Path("")`` resolved to the cwd (``[Errno 21] Is a directory:
        '.'``). The top-level schema was satisfied — nothing ever looked at the
        item shape. Checking it before dispatch turns a confusing I/O error
        into a message that names the offending element.
        """
        items = spec.get("items")
        if not isinstance(items, dict) or not isinstance(val, list):
            return None
        required = items.get("required") or []
        props = items.get("properties") or {}
        if not required and not props:
            return None
        for i, item in enumerate(val):
            if not isinstance(item, dict):
                return (
                    f"Error: tool '{name}' argument '{key}[{i}]' should be an object, "
                    f"got {type(item).__name__}."
                )
            missing = [r for r in required if r not in item or item.get(r) in (None, "")]
            if missing:
                return (
                    f"Error: tool '{name}' argument '{key}[{i}]' missing required key(s): "
                    f"{', '.join(repr(m) for m in missing)}. Each item needs: {required}."
                )
            unknown = [k for k in item if k not in props]
            if unknown:
                hints = difflib.get_close_matches(unknown[0], list(props), n=1, cutoff=0.5)
                hint = f" Did you mean '{hints[0]}'?" if hints else ""
                return (
                    f"Error: tool '{name}' argument '{key}[{i}]' has unknown key(s): "
                    f"{', '.join(unknown)}.{hint} Valid keys: {sorted(props)}."
                )
        return None

    def exec_tool(self, tool_use: dict[str, Any]) -> str:
        name = tool_use.get("name")
        inp = tool_use.get("input", {})
        if not isinstance(inp, dict):
            return "Error: tool input must be an object"

        tid = tool_use.get("id")
        if tid and tid in getattr(self, "_prefetch", {}):
            return self._prefetch.pop(tid)

        if not isinstance(name, str) or not name:
            return f"Error: tool call missing a valid 'name' (got {name!r})"
        cleaned = self._sanitise_tool_name(name)
        if not cleaned:
            return f"Error: tool call missing a valid 'name' (got {name!r})"
        if cleaned != name:
            log.warning("tool name %r carried template noise; dispatching as %r", name, cleaned)
            name = cleaned

        self._session_tool_total += 1
        with self._lock:
            self._session_tool_counts[name] = self._session_tool_counts.get(name, 0) + 1

        tool_def = self._get_tool_def(name)

        if tool_def is None and name not in self._handlers:
            alias = self._TOOL_ALIASES.get(name)
            if alias and (self._get_tool_def(alias) is not None or alias in self._handlers):
                log.debug("Tool alias: %s -> %s", name, alias)
                if name == "evict_file" and isinstance(inp, dict) and "path" in inp and "files" not in inp:
                    evict_path = inp["path"]
                    inp = {k: v for k, v in inp.items() if k != "path"}
                    if evict_path:
                        inp["files"] = [evict_path]
                name = alias
                tool_def = self._get_tool_def(name)

        if tool_def is None and name not in self._handlers:
            suggestions = self._did_you_mean(name)
            hint = f" Did you mean: {', '.join(suggestions)}?" if suggestions else ""
            result = f"Error: Unknown tool '{name}'.{hint}"
            self._session_tool_errors += 1
            self._last_error_call = (name, dict(inp))
            self._audit_log(name, inp, result)
            return result

        if tool_def is not None and "composed" not in tool_def:
            err = self._validate_args(name, tool_def, inp)
            if err is not None:
                self._session_tool_errors += 1
                self._last_error_call = (name, dict(inp))
                self._audit_log(name, inp, err)
                return err

        from .sandbox import policy_write_denial

        sb = self.sandbox
        denial = policy_write_denial(name, inp, sb.data_root, sb.project_root) or self.permissions.gate(
            name, inp, tool_def
        )
        if denial is not None:
            self._session_tool_errors += 1
            self._last_error_call = (name, dict(inp))
            self._audit_log(name, inp, denial)
            return denial

        denial = self.sandbox.gate(name, inp)
        if denial is not None:
            self._session_tool_errors += 1
            self._last_error_call = (name, dict(inp))
            self._audit_log(name, inp, denial)
            return denial

        want_async = bool(inp.get("async"))
        schema_props = ((tool_def or {}).get("input_schema") or {}).get("properties") or {}
        call_inp = (
            {k: v for k, v in inp.items() if k != "async"}
            if "async" in inp and "async" not in schema_props
            else inp
        )

        if want_async:
            if name in self._SYNC_ONLY_TOOLS:
                result = f"Error: tool '{name}' cannot run asynchronously."
                self._session_tool_errors += 1
                self._last_error_call = (name, dict(inp))
                self._audit_log(name, inp, result)
                return result
            if name == "bash":
                call_inp = dict(call_inp)
                call_inp["background"] = True
            elif name == "agent_dispatch":
                call_inp = dict(call_inp)
                call_inp.setdefault("background", True)
            else:
                result = self._spawn_tool_job(name, dict(call_inp), tool_def)
                if isinstance(result, str) and result.startswith("Error"):
                    self._session_tool_errors += 1
                    self._last_error_call = (name, dict(inp))
                self._audit_log(name, inp, result)
                return result

        if tool_def and "composed" in tool_def:
            result = self._exec_composed_tool(tool_def, call_inp)
            if isinstance(result, str) and result.startswith("Error"):
                self._session_tool_errors += 1
            self._audit_log(name, inp, result)
            return result

        try:
            handler = self._handlers.get(name)
            if handler is None:
                result = f"Error: Unknown tool '{name}'"
            else:
                result = handler(call_inp)
                if name in (getattr(self.config, "plugin_handlers", None) or {}):
                    result = self._upgrade_legacy_signal(result)
                self._record_scope_writes(name, call_inp)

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

    def _is_parallel_safe(self, resolved: Any, tu_inp: Any) -> bool:
        if resolved not in self.PARALLEL_SAFE:
            return False
        if resolved == "git":
            from .permissions import is_git_readonly

            return is_git_readonly(tu_inp if isinstance(tu_inp, dict) else {})
        return True

    def prefetch_readonly(self, tool_uses: list[dict[str, Any]]) -> None:
        """Warm the cache for a run of independent read-only calls.

        The loop executes tool_uses strictly in order. When the model batches
        several reads (multi_file_read, file_overview, search_files, git, …) in
        one turn — 186 recorded turns did, up to 4 calls — those pay N serial
        round-trips for one logical step. This runs the leading run of
        PARALLEL_SAFE calls concurrently and stashes results by tool-use id;
        ``exec_tool`` returns the cached result when the loop reaches it, so
        result ORDER is preserved and every downstream signal/emit path is
        untouched.

        Only a leading run of eligible calls is prefetched, and only when no
        permission prompt could block: in gated mode a read tool never needs
        approval, but ``get_user_input`` is excluded outright (it is read-capable
        yet blocks on the user). Mutating ``git`` calls are likewise excluded.
        Anything not prefetched executes normally.
        """
        run: list[dict[str, Any]] = []
        for tu in tool_uses:
            name = tu.get("name")
            tu_inp = tu.get("input") or {}
            if isinstance(tu_inp, dict) and tu_inp.get("async"):
                break
            resolved = self._TOOL_ALIASES.get(name, name) if isinstance(name, str) else name
            if self._is_parallel_safe(resolved, tu_inp):
                run.append(tu)
            else:
                break
        if len(run) < 2:
            return

        def _one(tu: dict[str, Any]) -> tuple[str, str]:
            tid = tu.get("id") or f"_pf_{id(tu)}"
            return tid, self.exec_tool(tu)

        import contextvars
        from concurrent.futures import ThreadPoolExecutor

        workers = min(len(run), 8)
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="ryu-prefetch") as pool:
            futures = [pool.submit(contextvars.copy_context().run, _one, tu) for tu in run]
            for fut in futures:
                tid, out = fut.result()
                self._prefetch[tid] = out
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
        alloc_parent: str | None = None
        allocate = task_id == "auto"
        if not allocate and "-" in task_id:
            parts = task_id.split("-")
            if parts[-1] == "auto":
                parent_id = "-".join(parts[:-1])
                if not tm.validate_task_id(parent_id):
                    return f"Error: Invalid parent task ID format: {parent_id}"
                alloc_parent = parent_id
                allocate = True
            elif not tm.validate_task_id(task_id):
                return f"Error: Invalid task ID format: {task_id}"
        elif not allocate and not tm.validate_task_id(task_id):
            return f"Error: Invalid task ID format: {task_id}"
        if blocked_by:
            tasks_dir = tm.get_tasks_dir()
            for blocker_id in blocked_by:
                if not tm.validate_task_id(blocker_id):
                    return f"Error: Invalid blocker ID format: {blocker_id}"
                if not (tasks_dir / f"{blocker_id}.task").exists():
                    return f"Error: Blocker task {blocker_id} does not exist"
        task_fields = {"atomic": atomic, "priority": priority, "blocked_by": blocked_by}
        if allocate:
            task_id, path = tm.create_task(title, description, alloc_parent, **task_fields)
        else:
            path = tm.get_tasks_dir() / f"{task_id}.task"
            with file_lock(path):
                if path.exists():
                    return f"Error: task {task_id} already exists; use task_update to change it"
                path = tm.write_task_file(task_id, title, description, **task_fields)
        files = inp.get("files") or []
        # Creating a task is planning, not starting it: a scope opens only when
        # the caller names files or explicitly asks to auto-track. Defaulting to
        # auto_track pinned every later read under a task the creator was only
        # filing for someone else (task 97 captured an unrelated memo's reads).
        auto_track = inp.get("auto_track") is True
        ctx_line = ""
        if (files or auto_track) and hasattr(self, "_scope_snaps"):
            owner = self.current_job_owner()
            if owner not in self._scope_snaps:
                snap = self._scope_snapshot(self.project_root.resolve())
                if snap is not None:
                    with self._lock:
                        self._scope_snaps.setdefault(owner, snap)
        if self.context_mgr is not None and (files or auto_track):
            try:
                self.context_mgr.begin_effort(
                    f"task:{task_id}",
                    messages=self.messages,
                    files=files,
                    auto_track=bool(auto_track),
                )
                pinned_note = f", pre-pinned {len(files)} file(s)" if files else ""
                mode = "auto-tracking reads" if auto_track else "manual pin only"
                ctx_line = f"\nContext scope: task:{task_id} ({mode}{pinned_note})"
            except Exception:
                pass
        return f"Task created: {task_id} - {title} [{priority}]\nPath: {path}{ctx_line}"

    def _exec_task_list(self, inp: dict) -> str:
        tm = self.task_mgr
        parent_id = inp.get("parent_id")
        show_all = inp.get("show_all", False)
        show_tree = inp.get("show_tree", False)
        tasks_dir = tm.get_tasks_dir()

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
            parked_info = f" [{t['status']}]" if t.get("status") in PARKED_STATUSES else ""
            lines.append(
                f"  {status_marker} {t['id']}: {t.get('title', 'Untitled')}"
                f"{atomic_marker}{priority_marker}{subtask_info}{blocked_info}{parked_info}"
            )
        if not show_all:
            lines.append("\n  (use show_all=true to see completed tasks)")
        return "\n".join(lines)

    def _render_task_tree(self, tm: TaskManager, root_id: str | None, show_all: bool) -> str:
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
                parked_tag = f" [{t['status']}]" if t.get("status") in PARKED_STATUSES else ""
                lines.append(
                    f"{indent}{status} {t['id']}: {t.get('title', 'Untitled')}{pri_tag}{atomic_tag}{blocked_tag}{parked_tag}"
                )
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
            f"Status: {task.get('status', 'pending')}"
            + (" (BLOCKED by: " + ", ".join(blockers) + ")" if is_blocked else ""),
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
        field_changes = {
            k: inp[k] for k in ("title", "description", "atomic", "priority", "blocked_by") if k in inp
        }
        try:
            if field_changes and tm.update_task(task_id, **field_changes) is None:
                return f"Error: Task {task_id} not found"
        except TaskFileEncodingError as e:
            return f"Error: {e}"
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

        pin_files = inp.get("pin_files") or []
        if pin_files and self.context_mgr is not None:
            try:
                effort_name = f"task:{task_id}"
                added = self.context_mgr.pin_files(pin_files, name=effort_name)
                if added == 0 and not any(e.name == effort_name for e in self.context_mgr.active_efforts()):
                    self.context_mgr.begin_effort(
                        effort_name, messages=self.messages, files=pin_files, auto_track=False
                    )
                    added = len(pin_files)
                if added:
                    changes.append(f"pinned {added} file(s)")
            except Exception:
                pass

        note = (inp.get("note") or "").strip()
        if note:
            import json as _json

            notes_path = tasks_dir / f"{task_id}.notes"
            entry = {
                "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "note": note,
            }
            with open(notes_path, "a") as f:
                f.write(_json.dumps(entry) + "\n")
            changes.append("note")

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
        descendants = tm.get_all_descendants(task_id) if delete_children else []
        with file_lock(tasks_dir / "next_id"):
            tm.raise_marks([task_id] + [d["id"] for d in descendants])
            for d in descendants:
                d_path = tasks_dir / f"{d['id']}.task"
                if d_path.exists():
                    d_path.unlink()
                    deleted.append(d["id"])
                (tasks_dir / f"{d['id']}.notes").unlink(missing_ok=True)
            path.unlink()
            (tasks_dir / f"{task_id}.notes").unlink(missing_ok=True)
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
        if task.get("status") == "complete":
            return f"Error: Task {task_id} is already complete; nothing committed. Use task_update(note=...) to amend its record."
        children = tm.get_child_tasks(task_id)
        if children and not all(c.get("status") == "complete" for c in children):
            return f"Error: Task {task_id} has incomplete subtasks. Complete those first."
        is_blocked, blockers = tm.is_task_blocked(task)
        if is_blocked:
            return f"Error: Task {task_id} is blocked by: {', '.join(blockers)}"

        cwd = self.project_root.resolve()
        repo_dir = self._repo_root()
        is_ryu = cwd == repo_dir or cwd.is_relative_to(repo_dir)
        if is_ryu:
            preflight_err = self._preflight_self_edit(repo_dir)
            if preflight_err:
                return preflight_err

        blocked = self._verify_diff(cwd, f"{task.get('title', '')}\n\n{task.get('description', '')}")
        if blocked:
            return blocked
        if is_ryu and not self._tree_clean(cwd):
            type_err = self._type_check(repo_dir)
            if type_err:
                return type_err.replace("aborting finish", f"task {task_id} not closed", 1)

        try:
            if tm.update_task(task_id, expect_status=task.get("status"), status="complete", result=result) is None:
                return f"Error: Task {task_id} not found"
        except TaskConflict as e:
            return (
                f"Error: Task {task_id} changed to {e.task.get('status')!r} by another writer during this call; "
                "its record is preserved and nothing was committed."
            )
        except TaskFileEncodingError as e:
            return f"Error: {e}; nothing committed."
        tm.update_parent_status(task_id)

        if self.context_mgr is not None:
            try:
                self.context_mgr.complete_effort(name=f"task:{task_id}")
            except Exception:
                pass

        version_file = cwd / "VERSION"
        commit_line = ""
        new_version = None
        clean = self._tree_clean(cwd)
        rollback_tag = self._tag_pre_upgrade(repo_dir) if is_ryu and not clean else ""
        try:
            if clean:
                raise NothingToCommit("git commit skipped: nothing to commit (working tree clean)")
            result_snippet = result.strip()[:72] if result else ""
            if result_snippet:
                commit_msg = f"task {task_id}: {task.get('title', '')} — {result_snippet}"
            else:
                commit_msg = f"task {task_id}: {task.get('title', '')}"
            # Same changelog contract as finish: every version-bumping commit gets
            # its entry. Without it, task-landed work left VERSION 30 ahead of
            # CHANGELOG.md (499 vs 529).
            new_version, full_commit = self._scoped_save(cwd, version_file, commit_msg)
            commit_line = f"\nCommitted: {full_commit}"
            if getattr(self, "_stage_note", ""):
                commit_line += f"\n{self._stage_note}"
            if is_ryu:
                # A third self-install path, and it had the same flaw as finish
                # and upgrade: `returncode == 0` was taken as proof the package
                # works, without ever importing it. Same guard, same rollback.
                install_err = self._install_and_verify(repo_dir, rollback_tag)
                if install_err:
                    commit_line += f"\nInstalled package did not verify — rolled back:\n{install_err}"
                else:
                    commit_line += "\nReinstalled: pip install -e . ✓ (installed package verified)"
        except NothingToCommit:
            if rollback_tag:
                subprocess.run(["git", "tag", "-d", rollback_tag], cwd=repo_dir, capture_output=True, text=True)
            commit_line = "\nNo commit: nothing to commit (working tree clean)"
        except RuntimeError as e:
            commit_line = f"\nNo commit — save failed: {e}"

        summary = self._build_task_summary(task_id, task, result, new_version, commit_line)
        return _control(f"__TASK_DONE__:{summary}", _action().TASK_DONE, summary)

    def _build_task_summary(
        self, task_id: str, task: dict, result: str, version: int | None, commit_line: str = ""
    ) -> str:
        """Build the completion summary card returned to the TUI.

        *commit_line* carries the commit/install outcome. It used to be computed
        and then dropped on the floor, so `task_complete` never told the model
        what it had committed or that the reinstall had failed -- including on
        the ryu repo, where that reinstall is what puts the new code live.
        """
        title = task.get("title", "Untitled")
        ver_line = f"v{version}" if version else ""
        lines = [
            "─" * 52,
            f"✓ Task {task_id} Complete  {ver_line}".strip(),
            f"  {title}",
            "─" * 52,
        ]
        if result:
            for ln in result.splitlines():
                lines.append(f"  {ln}")
        for extra in (commit_line or "").splitlines():
            if extra.strip():
                lines.append(f"  {extra.strip()}")
        tm = self.task_mgr
        pending = [t for t in tm.get_all_tasks() if is_actionable(t) and t.get("id") != task_id]
        if pending:
            lines.append("")
            lines.append(f"  {len(pending)} task(s) remaining")
        lines.append("─" * 52)
        return "\n".join(lines)

    #: Sticky shell directory per job owner (None = leader) -> (path, project
    #: root it was captured under). Keyed by owner because concurrently
    #: dispatched subagents share this executor: one worker's ``cd`` must not
    #: move the leader's or a peer's next bare command. The root is kept so a
    #: session switch is detected on read instead of via a clearing callback.
    #: Not pruned when an agent's loop ends: ``agent_send`` resumes a finished
    #: agent and its ``cd`` must still hold. Bounded by the number of agents
    #: dispatched through this executor, two short strings each.
    #: Built in ``__init__``; the ``None`` default only covers executors made
    #: with ``__new__`` (tests), whose lazy creation is serialised by the lock.
    _shell_cwds: dict[str | None, tuple[str, str]] | None = None
    _shell_cwds_lock = threading.Lock()

    @property
    def _shell_cwd(self) -> str | None:
        entry = (self._shell_cwds or {}).get(self.current_job_owner())
        return entry[0] if entry else None

    @property
    def _shell_cwd_root(self) -> str | None:
        entry = (self._shell_cwds or {}).get(self.current_job_owner())
        return entry[1] if entry else None

    def forget_sticky_cwd(self) -> None:
        """Drop the remembered shell directory of the current agent."""
        owner = self.current_job_owner()
        with self._shell_cwds_lock:
            if self._shell_cwds:
                self._shell_cwds.pop(owner, None)

    def _sticky_cwd(self) -> str | None:
        """The remembered shell directory, if it belongs to the current project.

        A ``cd`` outside the project is legitimate and is kept. What must not
        survive is a ``cd`` captured in a *different* project: replaying it
        would run this session's first bare command in the project it just
        left.  Tracked by root rather than by path containment so an honest
        out-of-tree ``cd`` is not thrown away.
        """
        if not self._shell_cwd:
            return None
        if self._shell_cwd_root != str(self.project_root):
            self.forget_sticky_cwd()
            return None
        if not Path(self._shell_cwd).is_dir():
            self.forget_sticky_cwd()
            return None
        return self._shell_cwd

    def _set_sticky_cwd(self, path: str | None) -> None:
        if not path:
            self.forget_sticky_cwd()
            return
        entry = (path, str(self.project_root))
        owner = self.current_job_owner()
        with self._shell_cwds_lock:
            if self._shell_cwds is None:
                self._shell_cwds = {}
            self._shell_cwds[owner] = entry

    _CD_ONLY = _re.compile(r"^\s*cd\s+(?P<dir>[^\s;&|<>]+)\s*$")

    def _resolve_bash_cwd(self, cwd_override: str | None) -> tuple[str | None, str | None]:
        """Return (run_cwd, error). Precedence: explicit cwd > sticky > project root."""
        if cwd_override:
            p = Path(cwd_override).expanduser()
            if not p.is_absolute():
                p = self.project_root / p
            if not p.is_dir():
                return None, f"Error: cwd '{cwd_override}' does not exist or is not a directory"
            return str(p), None
        sticky = self._sticky_cwd()
        if sticky:
            return sticky, None
        # Explicitly the session's project root, not None: None would let the
        # child inherit the process cwd, which is the project this terminal
        # booted in — wrong for any other session.
        return str(self.project_root), None

    def _resolve_user_path(self, path: str) -> Path:
        """Resolve a file-tool path against the session's project root.

        Never the process cwd: a terminal booted in $HOME would read and
        *create* files there while bash runs in the project. The project root
        (not the sticky bash cwd) is also what the sandbox gate checks.
        """
        p = Path(path).expanduser()
        if p.is_absolute():
            return p
        return self.project_root / p

    def _exec_bash(self, inp: dict) -> str:
        cmd = inp.get("command", "")
        if not cmd:
            return "Error: No command provided"
        cwd_override = inp.get("cwd")
        run_cwd, cwd_err = self._resolve_bash_cwd(cwd_override)
        if cwd_err:
            return cwd_err

        m = self._CD_ONLY.match(cmd)
        if m:
            target = Path(m.group("dir")).expanduser()
            if not target.is_absolute():
                target = Path(run_cwd or self.project_root) / target
            try:
                target = target.resolve()
            except OSError as e:
                return f"Error: cannot resolve '{m.group('dir')}': {e}"
            if not target.is_dir():
                return f"Error: cd: no such directory: {m.group('dir')}"
            self._set_sticky_cwd(str(target))
            return f"cwd is now {target}"

        if cwd_override:
            self._set_sticky_cwd(run_cwd)
        timeout = self._call_timeout(inp)
        danger_mode = self.config.dangerous_commands
        exec_cmd, sandbox_notice = self.sandbox.wrap_bash(cmd, run_cwd)
        if inp.get("background"):
            return self._spawn_background(
                cmd, exec_cmd, run_cwd, inp.get("timeout"), sandbox_notice, danger_mode
            )
        if danger_mode != "allow":
            for pattern in DANGEROUS_COMMAND_PATTERNS:
                if _re.search(pattern, cmd):
                    warning = f"WARNING: Dangerous command detected (matched: {pattern}): {cmd}"
                    log.warning(warning)
                    if danger_mode == "block":
                        return f"Error: Command blocked by safety guardrail.\n{warning}"
                    try:
                        result = _run_group(exec_cmd, timeout=timeout, cwd=run_cwd)
                    except subprocess.TimeoutExpired as exc:
                        return self._timeout_output(exc, timeout)
                    out = self._format_bash_output(
                        result, prefix=sandbox_notice + warning + "\n"
                    )
                    return out
        try:
            result = _run_group(exec_cmd, timeout=timeout, cwd=run_cwd)
        except subprocess.TimeoutExpired as exc:
            self._capture_final_cwd(cmd, run_cwd)
            return self._timeout_output(exc, timeout)
        before = self._shell_cwd
        self._capture_final_cwd(cmd, run_cwd)
        notice = f"[cwd: {self._shell_cwd}]\n" if self._shell_cwd != before else ""
        return self._format_bash_output(
            result, prefix=sandbox_notice + notice
        )

    _MAX_CALL_TIMEOUT = 3600

    def _call_timeout(self, inp: dict) -> int:
        """Resolve a per-call timeout from the tool input.

        A call that needs longer than the project default had no way to say so
        except by abandoning the tool for ``bash`` — and one recorded call
        tried ``bash(timeout=180000)`` anyway, which the arg validator rejected
        as an unknown argument (the value was milliseconds, the third unit
        ambiguity in this harness). Accept seconds, read an implausible
        millisecond value as such, and cap it so a typo cannot pin a worker for
        an hour.
        """
        raw = inp.get("timeout")
        if raw in (None, ""):
            return self.config.shell_timeout
        parsed = self._parse_timeout_raw(raw)
        return parsed if parsed is not None else self.config.shell_timeout

    @staticmethod
    def _parse_timeout_raw(raw: Any) -> int | None:
        """Normalise a caller-supplied timeout, or None when absent/invalid.

        Shared by the foreground budget and the background watchdog so the
        millisecond mix-up and the cap are read the same way in both places.
        """
        if raw in (None, ""):
            return None
        try:
            value = int(float(raw))
        except (TypeError, ValueError):
            return None
        if value <= 0:
            return None
        if value >= 10_000:
            value = value // 1000
        return max(1, min(value, ToolExecutor._MAX_CALL_TIMEOUT))

    @staticmethod
    def _coerce_text(value: Any) -> str:
        """Decode a captured stream from either a text or a killed process.

        ``subprocess.TimeoutExpired`` carries raw bytes even when the call used
        ``text=True`` (verified on CPython 3.14), so partial output needs an
        explicit decode before it can be shown to the model.
        """
        if value is None:
            return ""
        if isinstance(value, bytes):
            return value.decode("utf-8", errors="replace")
        return str(value)

    @classmethod
    def _timeout_partial(cls, exc: subprocess.TimeoutExpired) -> str:
        """Whatever the process managed to print before it was killed."""
        return cls._coerce_text(getattr(exc, "stdout", "")) + cls._coerce_text(
            getattr(exc, "stderr", "")
        )

    def _timeout_output(
        self, exc: subprocess.TimeoutExpired, timeout: int, detail: str = ""
    ) -> str:
        """Report a timeout WITHOUT throwing away the output produced so far.

        Recorded failure: 14 live calls returned the bare string ``Error:
        Command timed out``. For a long pytest run or a health check with a
        ``sleep``, that discards the only evidence the call produced — the
        model has to re-run the work to learn anything. Partial output plus an
        explicit ``[Killed after Ns]`` marker keeps those tokens useful.

        The ``Error:`` prefix is load-bearing: the loop counts failures by
        ``result.startswith("Error")`` (core.py), so a timeout that reported
        itself as plain text would silently stop counting as a failure.
        """
        partial = self._timeout_partial(exc).strip()
        head = (
            f"Error: timed out after {timeout}s (killed). "
            f"Output below is PARTIAL — narrow the work, or pass timeout=N. "
            "If the work must outlive this turn, re-run with background=true; its"
            " completion is delivered to you automatically."
            f"\n{detail}"
        ).rstrip()
        if not partial:
            return head + "\n(no output before the kill)"
        return head + "\n--- partial output ---\n" + partial

    _MAX_JOBS = 50
    _JOB_TAIL_LINES = 40

    def _job_dir(self) -> Path:
        d = Path(getattr(self.config, "data_root", Path.cwd() / ".ryu")) / "jobs"
        d.mkdir(parents=True, exist_ok=True)
        return d

    @staticmethod
    def _wrap_auto_notify(exec_cmd: str) -> str:
        """Wrap a detached shell command so it notifies the session on exit.

        Preserves the exact exit code of *exec_cmd*, never writes anything to
        the job's log, and stays silent when no notify socket is configured.
        """
        notify_bin = shutil.which("ryu-notify")
        notify_cmd = (
            shlex.quote(notify_bin)
            if notify_bin
            else f"{shlex.quote(sys.executable)} -m ryu_ai.notify"
        )
        return (
            f"(\n{exec_cmd}\n)\n"
            "__ryu_rc=$?\n"
            'if [ -n "${RYU_NOTIFY_SOCK:-}" ]; then\n'
            '  if [ "$__ryu_rc" -eq 0 ]; then __ryu_st=ok; else __ryu_st=failed; fi\n'
            f'  {notify_cmd} --auto --quiet --status "$__ryu_st" --text "exit $__ryu_rc" >/dev/null 2>&1 || true\n'
            "fi\n"
            'exit "$__ryu_rc"\n'
        )

    @staticmethod
    def _job_rc(rec: dict[str, Any]) -> int | None:
        """Exit code if the job has finished, or None if still running."""
        if rec.get("kind") == "tool":
            return rec.get("rc") if rec.get("done") or rec.get("killed") else None
        proc = rec.get("proc")
        if proc is None:
            return rec.get("rc")
        try:
            return proc.poll()
        except Exception:
            return rec.get("rc")

    def _spawn_tool_job(
        self,
        name: str,
        inp: dict[str, Any],
        tool_def: dict[str, Any] | None,
    ) -> str:
        """Run any tool asynchronously in a background thread and push completion."""
        with self._lock:
            self._job_seq += 1
            jid = f"job-{self._job_seq}"
        log_path = self._job_dir() / f"{jid}.log"
        try:
            log_path.write_text("")
        except OSError as e:
            return f"Error: cannot create job log '{log_path}': {e}"

        owner = self.current_job_owner()
        session = self.current_session_id()
        label = self.format_tool_call(name, inp)
        timeout = self._parse_timeout_raw(inp.get("timeout"))
        cancel_event = threading.Event()
        record: dict[str, Any] = {
            "id": jid,
            "kind": "tool",
            "tool": name,
            "cmd": label,
            "cwd": str(self._shell_cwd or self.project_root),
            "pid": None,
            "proc": None,
            "log": log_path,
            "started": time.monotonic(),
            "timeout": timeout,
            "killed": False,
            "inspected": False,
            "done": False,
            "rc": None,
            "notified": False,
            "result_id": None,
            "result_path": None,
            "cancel_event": cancel_event,
            "owner": owner,
            "session": session,
            "results_dir": self._results_dir_or_none(),
        }
        with self._lock:
            self._jobs[jid] = record
            self._prune_jobs()

        def _worker() -> None:
            self.set_job_owner(owner)
            try:
                if tool_def and "composed" in tool_def:
                    out = self._exec_composed_tool(tool_def, inp)
                else:
                    handler = self._handlers.get(name)
                    if handler is None:
                        out = f"Error: Unknown tool '{name}'"
                    else:
                        out = handler(inp)
                        if name in (getattr(self.config, "plugin_handlers", None) or {}):
                            out = self._upgrade_legacy_signal(out)
                text = str(out) if out is not None else ""
                rc = 1 if text.startswith("Error") else 0
            except subprocess.TimeoutExpired:
                text = "Error: Command timed out"
                rc = 1
            except Exception as exc:
                text = f"Error executing tool {name}: {exc}"
                rc = 1

            try:
                log_path.write_text(text)
            except OSError:
                pass

            rid: str | None = None
            rpath: str | None = None
            if text:
                rid, rpath = self.persist_result(text, name, results_dir=record.get("results_dir"))

            with self._lock:
                if record.get("killed") or record.get("notified"):
                    record["done"] = True
                    return
                record["done"] = True
                record["rc"] = rc
                record["result_id"] = rid
                record["result_path"] = rpath
                self._queue_tool_completion(record)

        import contextvars

        # Run inside a copy of the caller's context: a bare Thread starts with
        # an empty one, so the turn binding (session, project root) vanished
        # and an async tool in project B silently ran against project A.
        ctx = contextvars.copy_context()
        thread = threading.Thread(target=ctx.run, args=(_worker,), daemon=True, name=f"ryu-{jid}-{name}")
        record["thread"] = thread
        thread.start()
        if timeout:
            threading.Thread(
                target=contextvars.copy_context().run,
                args=(self._tool_job_watchdog, record, timeout),
                daemon=True,
                name=f"ryu-{jid}-watchdog",
            ).start()
        return (
            f"Started background {jid} (tool {name}): {label[:120]}\n"
            f"  log {log_path}\n"
            f"  {self._job_push_hint()}\n"
            f"  job(action='kill', id='{jid}') cancels it."
        )

    def _spawn_background(
        self,
        cmd: str,
        exec_cmd: str,
        run_cwd: str | None,
        timeout_raw: Any,
        sandbox_notice: str,
        danger_mode: str,
    ) -> str:
        """Start a command detached and return a job id immediately.

        Motivation is measured, not speculative: 14 recorded calls were killed
        by the foreground timeout and lost their output, and several of them had
        already defied the limit with ``timeout 900`` or a 100s ``sleep`` inside
        the command. Those workloads — full test suites, migrations, builds,
        servers — cannot be made short by a better tool description. What they
        need is to stop occupying the turn.

        The child is started in its own session (``start_new_session``) so a
        later ``kill`` reaches the whole process group rather than orphaning
        grandchildren, and its output goes to a log file the model can read
        incrementally with ``job``. The call itself returns in milliseconds;
        completion is pushed later by the monitor thread rather than polled.
        """
        if danger_mode != "allow":
            for pattern in DANGEROUS_COMMAND_PATTERNS:
                if _re.search(pattern, cmd):
                    warning = f"Dangerous command detected (matched: {pattern}): {cmd}"
                    log.warning("WARNING: %s", warning)
                    if danger_mode == "block":
                        return f"Error: Command blocked by safety guardrail.\n{warning}"

        with self._lock:
            self._job_seq += 1
            jid = f"job-{self._job_seq}"
        log_path = self._job_dir() / f"{jid}.log"
        try:
            fh = open(log_path, "w")
        except OSError as e:
            return f"Error: cannot create job log '{log_path}': {e}"
        wrapped_cmd = self._wrap_auto_notify(exec_cmd)
        try:
            proc = subprocess.Popen(
                wrapped_cmd,
                shell=True,
                stdout=fh,
                stderr=subprocess.STDOUT,
                cwd=run_cwd,
                start_new_session=True,
                text=True,
                env=self._job_env(jid),
            )
        except OSError as e:
            fh.close()
            return f"Error: failed to start background command: {e}"
        # The child owns a dup of the fd; holding it open here would keep the
        # log from ever looking complete.
        fh.close()

        timeout = self._parse_timeout_raw(timeout_raw)
        record: dict[str, Any] = {
            "id": jid,
            "kind": "bash",
            "cmd": cmd,
            "cwd": str(run_cwd or self.project_root),
            "pid": proc.pid,
            "proc": proc,
            "log": log_path,
            "started": time.monotonic(),
            "timeout": timeout,
            "killed": False,
            "inspected": False,
            #: Agent id that spawned this job, or None for the leader.
            "owner": self.current_job_owner(),
            #: Session (project) the spawn belonged to, so the completion is
            #: filed in that project's scrollback rather than whichever one the
            #: terminal happens to be showing when the process exits.
            "session": self.current_session_id(),
            "results_dir": self._results_dir_or_none(),
        }
        with self._lock:
            self._jobs[jid] = record
            self._prune_jobs()
        self._ensure_job_monitor()
        if timeout:
            threading.Thread(
                target=contextvars.copy_context().run,
                args=(self._job_watchdog, record, timeout),
                daemon=True,
                name=f"ryu-{jid}-watchdog",
            ).start()
        limit = f" (watchdog kills it after {timeout}s)" if timeout else ""
        # The foreground path prefixes its output with the sandbox notice; the
        # background path accepted the same string and dropped it, so a jail
        # degraded to file-tool-only confinement was invisible exactly where
        # the command runs unattended.
        notice = sandbox_notice or ""
        return (
            f"{notice}Started background {jid}{limit}: {cmd[:120]}\n"
            f"  pid {proc.pid}, cwd {record['cwd']}\n"
            f"  {self._job_push_hint()}\n"
            f"  job(action='kill', id='{jid}') stops it."
        )

    #: Set by a front-end that starts a turn when a job finishes (the TUI).
    #: Headless runs leave it False: there, the notice rides the next request.
    job_wakeup: bool = False

    def _job_push_hint(self) -> str:
        """How a job's result reaches the model — the reason it must not poll."""
        if self.job_wakeup:
            return (
                "Its result is pushed to you when it exits, as a new message even if your "
                "turn has ended. Do not poll it with `job` and do not sleep: keep working, "
                "or end your turn if nothing else needs doing."
            )
        return (
            "Its result is pushed into your next request when it exits. Do not poll it "
            "with `job` and do not sleep: keep working."
        )

    def _prune_jobs(self) -> None:
        """Forget the oldest FINISHED jobs once the table exceeds its bound."""
        while len(self._jobs) > self._MAX_JOBS:
            for jid, rec in list(self._jobs.items()):
                if self._job_rc(rec) is not None:
                    self._jobs.pop(jid, None)
                    self._close_pidfd(rec)
                    break
            else:
                return

    #: Ceiling on one blocking wait for a job to exit. The pidfd wakes the
    #: monitor the instant the kernel reports the exit, so this is only a
    #: safety net against a lost wakeup — it is not the polling interval it
    #: replaced.
    _JOB_WAIT_CEILING = 60.0

    def _job_env(self, jid: str) -> dict[str, str]:
        """Environment for a background job, so it can report its own outcome.

        ``ryu-notify`` reads these. Absent vars simply mean "not under ryu",
        which the client handles by exiting quietly.
        """
        from .notify import NOTIFY_JOB_ENV, NOTIFY_SOCK_ENV

        env = dict(os.environ)
        # Point at the socket actually being served. The server binds once, in
        # the project of the first spawn; deriving the path from the current
        # project instead sent every later project's jobs to a dead socket.
        self._ensure_notify_server()
        server = self._notify_server
        if server:
            env[NOTIFY_SOCK_ENV] = str(server.sock_path)
        else:
            env.pop(NOTIFY_SOCK_ENV, None)
        env[NOTIFY_JOB_ENV] = jid
        return env

    def _ensure_notify_server(self) -> None:
        """Serve ``ryu-notify`` so a task can push its own completion.

        Best-effort by design: a lost socket degrades to exit-code-only
        reporting, which is what every job had before, so no failure here may
        break spawning.
        """
        if self._notify_server is not None:
            return
        from .ipc import ControlServer
        from .notify import notify_socket_path

        data_root = Path(getattr(self.config, "data_root", Path.cwd() / ".ryu"))
        try:
            server = ControlServer(notify_socket_path(data_root), self._handle_notify)
            server.start()
        except Exception:  # noqa: BLE001 - never block a spawn on this
            log.debug("notify socket unavailable; jobs report by exit code only", exc_info=True)
            self._notify_server = False
            return
        self._notify_server = server

    def _handle_notify(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Record one self-report from a task (``ryu-notify``).

        Stored on the job record rather than queued directly: the notice for a
        job is rendered once, when it exits, and a self-report is part of that
        notice. A report for a job id this session does not know (a stale
        ``RYU_JOB_ID`` inherited into a subshell, or a job already pruned) is
        accepted and dropped — the sender cannot do anything about it, and
        failing would only make ``ryu-notify`` noisy in a build log.
        """
        jid = str(payload.get("job_id") or "")[:64]
        entry = {
            "status": str(payload.get("status") or "done")[:32],
            "text": str(payload.get("text") or "")[:2000],
            "auto": bool(payload.get("auto", False)),
            "pid": payload.get("pid"),
        }
        with self._lock:
            rec = self._jobs.get(jid)
            if rec is not None:
                rec.setdefault("self_reports", []).append(entry)
                if entry["auto"]:
                    rec["auto_notified"] = True
                self._wake_monitor()
                return {"ok": True, "stored": True}
        return {"ok": True, "stored": False, "reason": "unknown job id"}

    def _job_pidfd(self, rec: dict[str, Any]) -> int | None:
        """A pollable fd that becomes readable when this job's process exits."""
        fd = rec.get("pidfd")
        if fd is not None:
            return int(fd)
        try:
            fd = os.pidfd_open(int(rec["pid"]))
        except (AttributeError, OSError, TypeError, ValueError):
            return None
        rec["pidfd"] = fd
        return fd

    def _close_pidfd(self, rec: dict[str, Any]) -> None:
        fd = rec.pop("pidfd", None)
        if fd is None:
            return
        try:
            os.close(int(fd))
        except OSError:
            pass

    def _wait_for_exit(self, recs: list[dict[str, Any]]) -> None:
        """Block until at least one of *recs* exits (or the ceiling expires).

        ``select.poll`` on pidfds is what makes completion an event rather than
        a guess: the kernel wakes this thread on the exit, so there is no
        interval to tune and an idle monitor costs one blocked thread.
        """
        poller = select.poll()
        registered: list[int] = []
        wake = self._wake_fds()
        if wake is not None:
            poller.register(wake[0], select.POLLIN)
        for rec in recs:
            fd = self._job_pidfd(rec)
            if fd is None:
                continue
            try:
                poller.register(fd, select.POLLIN)
            except (OSError, ValueError):
                continue
            registered.append(fd)
        if not registered:
            # No pidfd available (old kernel, or the process was reaped): the
            # interval fallback is the only way to notice this job at all.
            time.sleep(self._JOB_POLL_INTERVAL)
            return
        try:
            poller.poll(int(self._JOB_WAIT_CEILING * 1000))
        finally:
            for fd in registered:
                try:
                    poller.unregister(fd)
                except (OSError, ValueError, KeyError):
                    pass
            if wake is not None:
                try:
                    while os.read(wake[0], 512):
                        pass
                except (BlockingIOError, OSError):
                    pass

    def _wake_fds(self) -> tuple[int, int] | None:
        """Self-pipe that interrupts the monitor's wait when a job is spawned.

        The wait only watches the pidfds that existed when it started, so a job
        spawned mid-wait would otherwise go unnoticed until another job exited
        or the ceiling expired — up to a minute late for a quick command.
        """
        fds = getattr(self, "_wake_pipe", None)
        if fds is None:
            try:
                r, w = os.pipe()
                os.set_blocking(r, False)
                os.set_blocking(w, False)
            except OSError:
                return None
            fds = self._wake_pipe = (r, w)
        return fds

    def _wake_monitor(self) -> None:
        fds = self._wake_fds()
        if fds is None:
            return
        try:
            os.write(fds[1], b"\0")
        except (BlockingIOError, OSError):
            pass

    #: Fallback interval, used only when a pidfd cannot be obtained for a job.
    #: The monitor no longer wakes on a timer otherwise.
    _JOB_POLL_INTERVAL = 0.25

    #: Trailing log lines attached to a completion notice. The point is to hand
    #: back a RESULT, not to page in the whole log — the full text stays on disk
    #: and ``job(action='logs')`` reads more.
    _JOB_NOTIFY_TAIL_LINES = 12

    def current_job_owner(self) -> str | None:
        """Agent id owning tool calls on this thread, or None for the leader."""
        return getattr(self._owner_local, "agent_id", None)

    def current_session_id(self) -> str:
        """Id of the session this tool call belongs to, or '' when unknown.

        The turn binding (not ``sessions.active``) is the right source: a turn
        pinned to project A keeps running while the user navigates to B, and
        the job it spawns must be reported to A.
        """
        try:
            sess = getattr(self.agent, "_state_session", None)
        except Exception:
            return ""
        return str(getattr(sess, "id", "") or "")

    def set_job_owner(self, agent_id: str | None) -> None:
        """Declare the agent executing tool calls on the current thread.

        Called by the orchestrator around a subagent's loop so background jobs
        it spawns are tagged and their completion notices are delivered back to
        *it* rather than always to the leader.
        """
        self._owner_local.agent_id = agent_id

    def _ensure_job_monitor(self) -> None:
        """Start the completion monitor and notify listener if not already running."""
        self._ensure_notify_server()
        with self._lock:
            t = self._job_monitor_thread
            if t is not None and t.is_alive():
                self._wake_monitor()
                return
            t = threading.Thread(target=self._job_monitor, daemon=True, name="ryu-job-monitor")
            self._job_monitor_thread = t
            t.start()

    def _queue_tool_completion(self, record: dict[str, Any]) -> None:
        """Push a finished tool job's notice. Caller holds ``self._lock``."""
        record["notified"] = True
        self._job_completions.append(
            {
                "id": record["id"],
                "kind": "tool",
                "tool": record.get("tool"),
                "cmd": record["cmd"],
                "rc": record["rc"],
                "elapsed": self._elapsed(record),
                "log": str(record["log"]),
                "result_id": record.get("result_id"),
                "owner": record.get("owner"),
                "session": record.get("session"),
                "text": self._job_completion_text(record),
            }
        )

    def _tool_job_watchdog(self, record: dict[str, Any], timeout: int) -> None:
        """Abandon a tool job that outlives its ``timeout`` and push a notice.

        A Python handler cannot be interrupted; the job is marked killed, its
        eventual result is discarded, and the model hears about it now.
        """
        thread = record.get("thread")
        if thread is not None:
            thread.join(timeout)
        with self._lock:
            if record.get("done") or record.get("notified"):
                return
            record["killed"] = True
            record["rc"] = -15
            ev = record.get("cancel_event")
            if ev is not None:
                ev.set()
            self._queue_tool_completion(record)

    def _job_monitor(self) -> None:
        """Queue a notice the moment a background job exits.

        This is what replaces polling. The spawner tells the model "you do not
        need to poll", so something must actively push; without this that
        promise is false and the model either polls in a loop or forgets the
        job entirely. Notices are queued here and drained into the conversation
        by the turn loops (see :meth:`job_completion_notice`).

        The wait itself is event-driven: pidfds go into one ``select.poll`` and
        this thread blocks until the kernel reports an exit. It used to sleep
        250ms between sweeps, which was the only observable form of polling
        left in the job path — and it woke for every job every quarter second to
        ask a question the kernel would have answered unprompted.
        """
        while True:
            try:
                busy = self._job_monitor_sweep()
            except Exception:
                log.warning("job monitor sweep failed", exc_info=True)
                time.sleep(0.5)
                continue
            if not busy:
                with self._lock:
                    # Re-check under the lock: a job can be spawned between the
                    # snapshot above and here, and exiting would leave it
                    # unwatched forever.
                    if any(
                        r.get("kind", "bash") != "tool" and self._job_rc(r) is None
                        for r in self._jobs.values()
                    ):
                        busy = True
                    else:
                        self._job_monitor_thread = None
                        return

    def _job_monitor_sweep(self) -> bool:
        """Wait for a bash job exit, queue notices; True while any still runs.

        ``notified`` is set only once the notice is queued, so a failure part
        way through retries on the next sweep instead of losing the notice.
        """
        with self._lock:
            recs = list(self._jobs.values())
        running = [r for r in recs if r.get("kind", "bash") != "tool" and not r.get("notified")]
        if running:
            self._wait_for_exit(running)
        with self._lock:
            recs = list(self._jobs.values())
        finished: list[dict[str, Any]] = []
        busy = False
        for rec in recs:
            if rec.get("kind") == "tool":
                continue
            rc = self._job_rc(rec)
            if rc is None:
                busy = True
                continue
            if rec.get("notified"):
                continue
            rec["rc"] = rc
            finished.append(rec)
        for rec in finished:
            try:
                log_text = rec["log"].read_text(errors="replace")
            except OSError:
                log_text = ""
            if log_text and len(log_text) > self._STUB_MIN_BYTES:
                rid, rpath = self.persist_result(log_text, "bash", results_dir=rec.get("results_dir"))
                rec["result_id"] = rid
                rec["result_path"] = rpath
            entry = {
                "id": rec["id"],
                "kind": "bash",
                "cmd": rec["cmd"],
                "rc": rec["rc"],
                "elapsed": self._elapsed(rec),
                "log": str(rec["log"]),
                "result_id": rec.get("result_id"),
                "owner": rec.get("owner"),
                "session": rec.get("session") or "",
                "text": self._job_completion_text(rec),
            }
            with self._lock:
                if rec.get("notified"):
                    continue
                self._job_completions.append(entry)
                rec["notified"] = True
            self._close_pidfd(rec)
        return busy

    def _job_completion_text(self, rec: dict[str, Any]) -> str:
        """One finished job rendered as a result the model can act on.

        A task that called ``ryu-notify`` reports its own outcome, which is
        richer than an exit code can be — "build ok, 3 warnings" says something
        ``exit 0`` cannot. The self-report is placed FIRST because it is the
        headline; the exit code and log tail follow as corroboration.
        """
        state = f"exit {rec.get('rc')}"
        if rec.get("killed"):
            if rec.get("timeout"):
                state += f" (killed by watchdog after {rec.get('timeout')}s)"
            else:
                state += " (terminated)"
        owner = rec.get("owner")
        by = f", started by agent {owner}" if owner else ""
        kind = rec.get("kind", "bash")
        cmd_line = (
            f"  tool {rec['cmd'][:160]}"
            if kind == "tool"
            else f"  $ {rec['cmd'][:160]}"
        )
        head = (
            f"[BACKGROUND JOB COMPLETE] {rec['id']} — {state}, {self._elapsed(rec)} elapsed{by}\n"
            f"{cmd_line}\n"
            f"  log {rec['log']}"
        )
        rid = rec.get("result_id")
        if rid:
            head += f"\n  result_id {rid} (call fetch_result(id='{rid}') for full output)"
        reports = [r for r in (rec.get("self_reports") or []) if not r.get("auto")]
        if reports:
            lines = []
            for r in reports[-3:]:
                text = r.get("text") or ""
                lines.append(
                    f"  [{r.get('status') or 'done'}] {text}"
                    if text
                    else f"  [{r.get('status') or 'done'}]"
                )
            head += "\n  reported by the task:\n" + "\n".join(lines)
        return head + "\n--- last output ---\n" + self._tail_text(rec["log"], self._JOB_NOTIFY_TAIL_LINES)

    def push_completion(self, text: str, *, session: str = "", owner: str | None = None, label: str = "report") -> None:
        """Queue an out-of-band completion (e.g. a dispatched project's report).

        Rides the same channel as background jobs, so the receiving session
        drains it at its next tool round, or — when idle — the TUI tick starts
        a turn there with it. No polling on either side.
        """
        with self._lock:
            self._job_seq += 1
            self._job_completions.append(
                {
                    "id": f"msg-{self._job_seq}",
                    "kind": "message",
                    "tool": label,
                    "cmd": label,
                    "rc": 0,
                    "owner": owner,
                    "session": session,
                    "text": text,
                }
            )

    def drain_job_completions(
        self, owner: str | None = None, session: str | None = None
    ) -> list[dict[str, Any]]:
        """Take the finished-job notices queued for *owner* since the last drain.

        ``owner`` is the agent id returned by :meth:`current_job_owner`; ``None``
        means the leader, so a subagent cannot consume the leader's results (or
        a peer's). A notice is only removed for the caller that owns it, which
        is why this filters instead of swapping the whole list.

        ``session`` narrows the lease to one project's conversation. Without it
        a turn on project A drained project B's completion and filed B's result
        into A's transcript. Notices with no recorded session (a job spawned
        before the tagging existed, or by a double) match everyone.

        Draining is what marks them the model's to read, so ``inspected`` is set
        here rather than at push time: a notice that is queued but not yet
        delivered must still show up in the per-turn "finished, output unread"
        digest, or a turn that ended before the next tool round would drop it
        silently.
        """

        def _mine(item: dict[str, Any]) -> bool:
            if item.get("owner") != owner:
                return False
            return not session or item.get("session") in (session, "", None)

        with self._lock:
            out = [item for item in self._job_completions if _mine(item)]
            if out:
                self._job_completions = [
                    item for item in self._job_completions if not _mine(item)
                ]
            for item in out:
                rec = self._jobs.get(item["id"])
                if rec is not None:
                    rec["inspected"] = True
        return out

    def peek_job_completions(self, owner: str | None = None) -> list[dict[str, Any]]:
        """Queued notices WITHOUT consuming them.

        Defaults to ALL owners because the human-facing UI shows every job;
        pass *owner* to scope it.
        """
        with self._lock:
            if owner is None:
                return list(self._job_completions)
            return [item for item in self._job_completions if item.get("owner") == owner]

    def job_completion_notice(self, owner: str | None = None, session: str | None = None) -> str:
        """Formatted notices for *owner*'s jobs that finished, or "".

        Defaults to the calling thread's owner, so a subagent loop and the
        leader loop can both call it with no arguments and each gets its own.
        *session* scopes it to one project's conversation; pass ``""`` to take
        everything (what a headless single-project run wants).
        """
        if owner is None:
            owner = self.current_job_owner()
        done = self.drain_job_completions(owner, session)
        if not done:
            return ""
        return "\n\n".join(item["text"] for item in done)

    def _job_watchdog(self, record: dict[str, Any], timeout: int) -> None:
        """Kill a background job that outlives its stated budget.

        Background work must not become an unbounded leak; without this a
        mistyped command would run until the session ends.
        """
        deadline = record["started"] + timeout
        proc = record["proc"]
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            try:
                if proc.poll() is not None:
                    return
            except Exception:
                return
            time.sleep(min(remaining, 1.0))
        try:
            if proc.poll() is None:
                record["killed"] = True
                self._kill_job(record)
        except Exception:
            log.debug("background watchdog kill failed", exc_info=True)

    def _kill_job(self, record: dict[str, Any]) -> bool:
        """Terminate a job (process group for bash; abandon a tool job). False if already done."""
        if record.get("kind") == "tool":
            with self._lock:
                if record.get("done") or record.get("notified"):
                    return False
                record["killed"] = True
                ev = record.get("cancel_event")
                if ev is not None:
                    ev.set()
                record["rc"] = -15
                record["notified"] = True
            return True
        proc = record["proc"]
        if proc.poll() is not None:
            return False
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        except (ProcessLookupError, PermissionError, OSError):
            try:
                proc.terminate()
            except Exception:
                return False
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except OSError:
                try:
                    proc.kill()
                except Exception:
                    pass
        return True

    @staticmethod
    def _tail_text(path: Path, lines: int) -> str:
        try:
            text = path.read_text(errors="replace")
        except OSError as e:
            return f"(log unreadable: {e})"
        rows = text.splitlines()
        if not rows:
            return "(no output yet)"
        if len(rows) > lines:
            return f"… [{len(rows) - lines} earlier line(s) omitted]\n" + "\n".join(rows[-lines:])
        return "\n".join(rows)

    @staticmethod
    def _elapsed(record: dict[str, Any]) -> str:
        secs = int(time.monotonic() - record["started"])
        return f"{secs // 60}m{secs % 60:02d}s" if secs >= 60 else f"{secs}s"

    def _jobs_status_line(self, max_shown: int = 3) -> str:
        """One-line background digest for the per-turn status tail.

        The ``job`` tool only helps a model that remembers to call it, and a
        RUNNING job is the only thing left that needs a decision — whether to
        keep waiting or do something else. Finished jobs need no prompting now
        that their results are pushed (see ``_job_monitor``); they appear here
        only while a notice is still queued for delivery, which is a brief
        window. Returns ``""`` when there is nothing to act on, so it costs no
        tokens in the common case.
        """
        with self._lock:
            recs = list(self._jobs.values())
        if not recs:
            return ""
        running: list[dict[str, Any]] = []
        unread: list[dict[str, Any]] = []
        for rec in recs:
            rc = self._job_rc(rec)
            if rc is None:
                running.append(rec)
            elif not rec.get("inspected"):
                unread.append(rec)
        if not running and not unread:
            return ""

        def _group(recs: list[dict[str, Any]], describe) -> str:
            shown = ", ".join(describe(r) for r in recs[:max_shown])
            extra = len(recs) - max_shown
            return shown + (f", +{extra} more" if extra > 0 else "")

        bits: list[str] = []
        hint = ""
        if running:
            bits.append(
                f"{len(running)} running ("
                + _group(running, lambda r: f"{r['id']} {self._elapsed(r)}")
                + ")"
            )
            hint = " — results are pushed when they exit; do not poll or re-run them."
        if unread:
            bits.append(
                f"{len(unread)} finished, result on its way ("
                + _group(unread, lambda r: f"{r['id']} exit {self._job_rc(r)}")
                + ")"
            )
            hint = hint or " — no need to poll; the result is delivered to you."
        return "Background jobs: " + "; ".join(bits) + hint

    def _exec_job(self, inp: dict) -> str:
        """Inspect or stop a background job (``bash(background=true)`` or any tool with ``async=true``)."""
        action = str(inp.get("action", "") or "").strip().lower()
        jid = str(inp.get("id", "") or "").strip()
        try:
            tail_lines = int(inp.get("lines", self._JOB_TAIL_LINES) or self._JOB_TAIL_LINES)
        except (TypeError, ValueError):
            tail_lines = self._JOB_TAIL_LINES
        tail_lines = max(1, min(tail_lines, 2000))

        if not action:
            action = "status" if jid else "list"

        if action == "list":
            with self._lock:
                recs = list(self._jobs.values())
            if not recs:
                return "No background jobs. Start one with bash(command=..., background=true) or pass async=true to any tool."
            rows = ["Background jobs:"]
            for rec in recs:
                rc = self._job_rc(rec)
                kind = rec.get("kind", "bash")
                state = "running" if rc is None else f"finished(exit {rc})"
                if rec.get("killed"):
                    state += " killed-by-watchdog" if rec.get("timeout") else " terminated"
                rows.append(f"  {rec['id']:<8} {kind:<5} {state:<26} {self._elapsed(rec):>8}  {rec['cmd'][:70]}")
            return "\n".join(rows)

        if not jid:
            return "Error: 'id' is required (action='list' shows the ids)."
        record = self._jobs.get(jid)
        if record is None:
            near = difflib.get_close_matches(jid, list(self._jobs), n=1, cutoff=0.5)
            hint = f" Did you mean '{near[0]}'?" if near else ""
            return f"Error: no job '{jid}'.{hint} Use action='list' to see running jobs."

        if action == "kill":
            rc = self._job_rc(record)
            if rc is None and self._kill_job(record):
                record["inspected"] = True
                if record.get("kind") == "tool":
                    return (
                        f"Job {jid}: abandoned. A running tool handler cannot be interrupted; "
                        "it may still finish its side effects, but its result will be discarded."
                    )
                return f"Job {jid}: terminated."
            rc = self._job_rc(record)
            record["inspected"] = True
            return f"Job {jid}: already finished (exit {rc}); nothing to kill."

        if action in ("status", "logs"):
            rc = self._job_rc(record)
            # Only a FINISHED job counts as inspected. Polling one that is still
            # running hands over nothing to read, and clearing the flag there
            # would silence the "finished, output unread" notice forever — the
            # model would poll once, walk away, and never learn it completed.
            if rc is not None:
                record["inspected"] = True
            state = "running" if rc is None else f"finished, exit {rc}"
            if record.get("killed"):
                if record.get("timeout"):
                    state += f" (killed by watchdog after {record['timeout']}s)"
                else:
                    state += " (terminated)"
            kind = record.get("kind", "bash")
            cmd_line = (
                f"  tool {record['cmd'][:160]}"
                if kind == "tool"
                else f"  $ {record['cmd'][:160]}"
            )
            head = (
                f"Job {jid}: {state}, {self._elapsed(record)} elapsed\n"
                f"{cmd_line}\n"
                f"  cwd {record['cwd']}  log {record['log']}"
            )
            if record.get("result_id"):
                head += f"\n  result_id {record['result_id']} (call fetch_result(id='{record['result_id']}'))"
            if rc is None:
                head += f"\n  Still running. {self._job_push_hint()}"
            return head + "\n--- log tail ---\n" + self._tail_text(record["log"], tail_lines)

        return f"Error: unknown job action {action!r}. Use list | status | logs | kill."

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
            target = Path(run_cwd or self.project_root) / target
        try:
            if target.is_dir():
                self._set_sticky_cwd(str(target.resolve()))
        except OSError:
            pass

    #: A single result larger than this is refused inline even for a
    #: persist=false tool: shipping megabytes of shell output in one API
    #: request is a transport failure, not a context decision. The full text is
    #: on disk either way, so the model pages it in with ``fetch_result``.
    _MAX_INLINE_RESULT_BYTES = 200_000

    #: A result at or below this size is left inline even for a non-persist
    #: tool: the stub would be larger than the text it replaces, and reviving
    #: it costs a round trip.
    #:
    #: Raised from 2_000 because 2_000 was measured on the wrong population. The
    #: old justification ("24% exceed 2KB and carry 78% of all result bytes")
    #: counted every call, but a result only becomes a fetch candidate if it is
    #: *just* over the line. Measured over the 500 results actually resident in
    #: .ryu/out/tool_results: median 3.0KB, 379 of 500 (76%) under 4KB.
    #:
    #: The trade is round trips against resident bytes, and they do not price
    #: alike. Stubbing those 379 cost one fetch_result round trip each — and a
    #: round trip re-sends the entire conversation, not just the 3KB it was
    #: fetching. Keeping them inline leaves 58% of the stored bytes resident,
    #: which is the cheaper side by a wide margin. At 4_000 the stub count drops
    #: 76%; the 24% that remain are the ones actually worth paging.
    _STUB_MIN_BYTES = 4_000

    #: Prefix on every stub, so a stubbed body can never be mistaken for a real
    #: tool result (notably by the read-residency scan).
    _STUB_MARK = "[ryu:result "

    #: Tools whose output is REFERENCE material the model keeps citing, so the
    #: default is to leave it in context: the file reads and a memory lookup.
    #: Everything else is high-volume and low-citation — its text is worth
    #: seeing once, not carrying for the rest of the session. An explicit
    #: ``persist`` overrides this either way.
    #:
    #: ``fetch_result`` is included despite not being a read: it exists solely to
    #: bring text back into context, so stubbing it again on the next turn would
    #: answer every revival with the stub the caller just escaped.
    _PERSIST_DEFAULT_TRUE = frozenset(
        {"multi_file_read", "file_overview", "memory_get", "fetch_result"}
    )

    #: Bytes of the original kept in a stub (head, tail). A bare pointer forced
    #: the model to fetch back results it had only skimmed; a short excerpt
    #: keeps the gist (the command's first lines, the exit code, the last error)
    #: while still dropping the bulk.
    _STUB_PREVIEW_HEAD = 1_200
    _STUB_PREVIEW_TAIL = 600

    @classmethod
    def _stub_preview(cls, text: str) -> str:
        head_n, tail_n = cls._STUB_PREVIEW_HEAD, cls._STUB_PREVIEW_TAIL
        if len(text) <= head_n + tail_n:
            return text
        head = text[:head_n]
        cut = head.rfind("\n")
        if cut > head_n // 2:
            head = head[:cut]
        tail = text[-tail_n:]
        cut = tail.find("\n")
        if 0 <= cut < tail_n // 2:
            tail = tail[cut + 1 :]
        omitted = len(text) - len(head) - len(tail)
        return f"{head}\n… [{omitted:,} bytes omitted] …\n{tail}"

    _RESULTS_DIRNAME = "tool_results"

    #: How many stored results to keep before the oldest are dropped.
    _RESULTS_KEEP = 500

    def _results_dir(self) -> Path:
        root = Path(getattr(self.config, "data_root", Path.cwd() / ".ryu"))
        d = root / "out" / self._RESULTS_DIRNAME
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _results_dir_or_none(self) -> Path | None:
        """Results dir of the spawning project, pinned into a job record so a
        completion filed after a project switch lands where its fetch looks."""
        try:
            return self._results_dir()
        except Exception:
            return None

    @staticmethod
    def _result_id(text: str) -> str:
        """A content-addressed id: a duplicate body reuses one file."""
        return hashlib.sha256(text.encode("utf-8", "replace")).hexdigest()[:16]

    def _prune_results(self, d: Path) -> None:
        """.ryu must not become a second audit log."""
        try:
            files = sorted(d.glob("*.txt"), key=lambda p: p.stat().st_mtime, reverse=True)
            for stale in files[self._RESULTS_KEEP :]:
                stale.unlink(missing_ok=True)
        except OSError:
            pass

    def persist_result(
        self, text: str, tool_name: str = "tool", results_dir: Path | None = None
    ) -> tuple[str, str]:
        """Store a full result under ``.ryu/out/tool_results/`` → ``(id, path)``."""
        rid = self._result_id(text)
        try:
            d = results_dir if results_dir is not None else self._results_dir()
            d.mkdir(parents=True, exist_ok=True)
            path = d / f"{rid}.txt"
            if not path.exists():
                path.write_text(redact(text))
                path.chmod(0o600)
                self._prune_results(d)
            return rid, str(path)
        except OSError:
            return rid, "(disk write failed)"

    def should_persist(self, tool_name: str, inp: dict) -> bool:
        """Keep this result inline for the rest of the session?

        An explicit ``persist`` in the tool call wins; otherwise the tool's
        class decides (reads are cited later, shell output is not).
        """
        explicit = inp.get("persist") if isinstance(inp, dict) else None
        if isinstance(explicit, bool):
            return explicit
        return tool_name in self._PERSIST_DEFAULT_TRUE

    def prepare_result(self, tool_name: str, inp: dict, tool_use_id: str, text: str) -> str:
        """Decide how a finished result enters the conversation.

        Returns the text to send inline. For a persist=false tool the full
        text is stored on disk and returned ONCE — the model must see what it
        just ran — and a stub is queued under *tool_use_id* for
        :meth:`apply_stubs` to swap in on the next assistant turn.

        Why not trim it now: eliding before the model has read it just turns
        one result into a fetch loop. Why not keep it: bash is 61% of all live
        result bytes and almost none of it is cited later.
        """
        if not text or not tool_use_id:
            return text
        if self.should_persist(tool_name, inp):
            return text
        if len(text) <= self._STUB_MIN_BYTES:
            return text
        rid, path = self.persist_result(text, tool_name)
        inline = text
        if len(text) > self._MAX_INLINE_RESULT_BYTES:
            inline = (
                text[: self._MAX_INLINE_RESULT_BYTES]
                + f"\n… [result is {len(text):,} bytes; showing the first "
                f"{self._MAX_INLINE_RESULT_BYTES:,}. Full text: {path}]"
            )
        with self._stub_lock:
            self._stub_queue[tool_use_id] = (
                f"{self._STUB_MARK}{rid}] {tool_name} result, {len(text):,} bytes — "
                f"excerpt below (full text: {path}; fetch_result(id='{rid}') to read it).]\n"
                f"{self._stub_preview(text)}"
            )
        return inline

    def apply_stubs(self, messages: list[dict[str, Any]]) -> int:
        """Replace results the model has already read with their stubs.

        Called once the assistant turn that consumed them has arrived, so the
        text is never removed before it has been seen. The stub replaces a
        message at the TAIL of the history, which is the only place a rewrite
        is affordable: it re-bills the one turn after it (already new work)
        while dropping the result's bytes from every turn that follows.
        """
        if not self._stub_queue:
            return 0
        applied = 0
        with self._stub_lock:
            # Pop only the ids present in THIS message list. A blanket
            # ``clear()`` was safe while only the leader wrote here; now that
            # parallel subagents share the executor it would discard stubs a
            # peer has not applied yet, leaving its oversized result resident.
            for msg in messages:
                content = msg.get("content")
                if not isinstance(content, list):
                    continue
                for block in content:
                    if not isinstance(block, dict) or block.get("type") != "tool_result":
                        continue
                    tid = block.get("tool_use_id")
                    if not isinstance(tid, str) or (stub := self._stub_queue.get(tid)) is None:
                        continue
                    block["content"] = stub
                    del self._stub_queue[tid]
                    applied += 1
        return applied

    def _exec_fetch_result(self, inp: dict) -> str:
        """Read back a result that was elided from the conversation."""
        rid = str(inp.get("id", "") or "").strip()
        if not rid:
            return "Error: No id provided (each stub names one, e.g. 'a1b2c3d4e5f60718')."
        safe = "".join(c for c in rid if c.isalnum() or c in "-_")
        if not safe:
            return f"Error: '{rid}' is not a valid result id."
        try:
            d = self._results_dir()
            matches = sorted(d.glob(f"{safe}*.txt"))
        except OSError as e:
            return f"Error: cannot read the result store: {e}"
        if not matches:
            recent = sorted(d.glob("*.txt"), key=lambda p: p.stat().st_mtime, reverse=True)[:5]
            hint = (" Recent ids: " + ", ".join(p.stem for p in recent) + ".") if recent else ""
            return f"Error: no stored result with id '{safe}'.{hint}"
        path = matches[0]
        try:
            text = path.read_text()
        except OSError as e:
            return f"Error: could not read stored result '{path.name}': {e}"
        return f"[ryu:result {path.stem}] full text, {len(text):,} bytes:\n{text}"

    def _format_bash_output(
        self, result: subprocess.CompletedProcess, prefix: str = ""
    ) -> str:
        """Format subprocess output in full.

        No head/tail elision. The result is delivered whole to the model and,
        for a non-persist tool, elided from history the turn after it is read
        (see :meth:`prepare_result`). Truncating here as well would throw away
        the interesting line — usually the last one for curl/grep/sed — while
        saving nothing, because those bytes are leaving the history anyway.
        """
        stdout = (result.stdout or "").rstrip()
        stderr = (result.stderr or "").rstrip()
        exit_suffix = f"\n[Exit code: {result.returncode}]" if result.returncode != 0 else ""

        if stdout and stderr:
            out = f"{prefix}--- stdout ---\n{stdout}\n--- stderr ---\n{stderr}{exit_suffix}"
        elif stdout:
            out = f"{prefix}{stdout}{exit_suffix}"
        elif stderr:
            out = f"{prefix}{stderr}{exit_suffix}"
        else:
            out = f"{prefix}[Exit code: {result.returncode}]"
        return out.strip() or f"[Exit code: {result.returncode}]"

    def _resolve_project_target(self, inp: dict) -> tuple[dict[str, str], Path, str | None]:
        """Resolve ``(effective_commands, work_dir, error)`` for root or a subproject target."""
        target = str(inp.get("target", "") or "").strip()
        root = self.project_root
        resolver = getattr(self.config, "resolve_commands", None)
        if callable(resolver):
            try:
                cmds, work_dir, _ptype = resolver(target=target, project_root=root)
            except KeyError:
                get_subs = getattr(self.config, "get_subprojects", None)
                subs = get_subs(root) if callable(get_subs) else {}
                avail = ", ".join(sorted(subs)) if subs else "(none)"
                return (
                    {},
                    root,
                    f"Error: Unknown subproject target '{target}'. Available targets: {avail}.",
                )
            if not work_dir.is_dir():
                return {}, work_dir, f"Error: Subproject directory does not exist: {work_dir}"
            return cmds, work_dir, None
        if target:
            return {}, root, f"Error: Unknown subproject target '{target}'. Available targets: (none)."
        return self.config.get_effective_commands(), root, None

    def _exec_project_cmd(self, cmd_name: str, inp: dict) -> str:
        cmds, work_dir, err = self._resolve_project_target(inp)
        if err:
            return err
        base_cmd = cmds.get(cmd_name, "")
        if not base_cmd:
            target = str(inp.get("target", "") or "").strip()
            scope = f" for target '{target}'" if target else ""
            return (
                f"Error: No '{cmd_name}' command configured{scope}. "
                f"Set '{cmd_name}_command' in .ryu/config.yml or set 'project_type' for preset defaults."
            )
        extra_args = str(inp.get("args", "") or "").strip()
        full_cmd = f"{base_cmd} {extra_args}".strip() if extra_args else base_cmd
        timeout = self._call_timeout(inp)
        exec_cmd, _notice = self.sandbox.wrap_bash(full_cmd, str(work_dir))
        try:
            result = _run_group(exec_cmd, timeout=timeout, cwd=str(work_dir))
        except subprocess.TimeoutExpired as exc:
            return self._timeout_output(exc, timeout, f"'{cmd_name}' command: {full_cmd}\n")
        out = (result.stdout or "") + (result.stderr or "")
        if result.returncode != 0:
            out += f"\n[Exit code: {result.returncode}]"
        return out.strip() if out.strip() else f"[Exit code: {result.returncode}]"

    _PYTEST_COUNT_RE = _re.compile(
        r"(?P<n>\d+)\s+(?P<kind>passed|failed|error|errors|skipped|xfailed|xpassed|deselected)"
    )
    _PYTEST_FAIL_RE = _re.compile(
        r"^(?:FAILED|ERROR)\s+(?P<test>\S+)(?:\s+-\s+(?P<msg>.*))?$"
        r"|^(?P<test2>\S+)::\S+\s+(?P<mark2>FAILED|ERROR)$"
    )
    _PYTEST_SUMMARY_RE = _re.compile(r"^=+\s*(?P<body>.*(?:passed|failed|error).*)\s*=+$")
    _PYTEST_SHORT_RE = _re.compile(r"^(?P<file>[^\s:][^:]*):(?P<line>\d+):\s*(?P<msg>.*)$")

    def _exec_test(self, inp: dict) -> str:
        """Run the configured test command and SUMMARISE it.

        The audit log shows 70 ``bash`` calls running ``pytest ... | grep/tail``
        — the model hand-rolling a summary because a full test log is tens of
        thousands of tokens it cannot afford to read. This is the same
        justification ``lint`` carries: atomic, and strictly more than the
        shell equivalent on an axis the model can perceive (SUMMARY). Raw
        output stays one flag away via ``verbose``.
        """
        cmds, work_dir, err = self._resolve_project_target(inp)
        if err:
            return err
        base_cmd = cmds.get("test", "")
        if not base_cmd:
            target = str(inp.get("target", "") or "").strip()
            scope = f" for target '{target}'" if target else ""
            return (
                f"Error: No 'test' command configured{scope}. "
                "Set 'test_command' in .ryu/config.yml or set 'project_type' for preset defaults."
            )
        extra_args = str(inp.get("args", "") or "").strip()
        full_cmd = self._normalise_pytest_quiet(self._build_test_command(base_cmd, extra_args, work_dir=work_dir))
        timeout = self._call_timeout(inp)
        exec_cmd, _notice = self.sandbox.wrap_bash(full_cmd, str(work_dir))
        try:
            result = _run_group(exec_cmd, timeout=timeout, cwd=str(work_dir))
        except subprocess.TimeoutExpired as exc:
            partial = self._timeout_partial(exc)
            if inp.get("verbose"):
                return self._timeout_output(exc, timeout)
            return self._format_test_summary(
                full_cmd, partial, -1, 10, timed_out_after=timeout
            )
        out = (result.stdout or "") + (result.stderr or "")
        if inp.get("verbose"):
            if result.returncode != 0:
                out += f"\n[Exit code: {result.returncode}]"
            return out.strip() if out.strip() else f"[Exit code: {result.returncode}]"
        try:
            max_failures = int(inp.get("max_failures", 10) or 10)
        except (TypeError, ValueError):
            max_failures = 10
        max_failures = max(1, min(max_failures, 100))
        return self._format_test_summary(full_cmd, out, result.returncode, max_failures)

    _PYTEST_QUIET_RE = _re.compile(r"^(?:-q+|--quiet)$")

    @classmethod
    def _normalise_pytest_quiet(cls, cmd: str) -> str:
        """Drop ``-q`` flags from a pytest command so its count line survives.

        A project's ``addopts = "-q"`` stacked with a command-line ``-q`` is
        ``-qq``, which suppresses the "N passed" line the summary is parsed
        from: ``test`` then said "No failures." with no counts, or "could not
        parse a test summary" on failure. The summary below is already the
        short form, so the flag buys nothing here.
        """
        tokens = cmd.split()
        if not any(t == "pytest" or t.endswith("/pytest") for t in tokens):
            return cmd
        kept = [t for t in tokens if not cls._PYTEST_QUIET_RE.match(t)]
        return cmd if len(kept) == len(tokens) else " ".join(kept)

    @staticmethod
    def _is_selector(token: str, base_dir: Path | None = None) -> bool:
        """True if *token* names a path (or pytest ``::`` node ID) on disk.

        Deliberately narrow. A bare ``python`` happens to exist in some checkouts
        (and in ``bin/``), and classifying the command head as a selector would
        delete the very program being run. A path separator, a file extension,
        or being a directory are the shapes a test selector actually takes.
        """
        if not token or token.startswith("-"):
            return False
        file_part = token.split("::", 1)[0]
        if not file_part:
            return False
        has_shape = "/" in file_part or "\\" in file_part or Path(file_part).suffix != ""
        try:
            raw = Path(file_part)
            path = (base_dir / raw) if (base_dir is not None and not raw.is_absolute()) else raw
            if not path.exists():
                return False
            return path.is_dir() or has_shape
        except (OSError, ValueError):
            return False

    def _build_test_command(self, base_cmd: str, extra_args: str, work_dir: Path | None = None) -> str:
        """Let paths in ``args`` SCOPE the run instead of being appended.

        Recorded failure: ``test`` with ``args='tests/test_project_init.py
        tests/test_commands.py -q'`` expanded to ``pytest tests/ -q
        tests/test_project_init.py tests/test_commands.py -q`` — the whole
        suite *plus* the two files — and timed out at 120s. The model believed
        it had run two files. Appending is right for flags; a selector the
        caller names must REPLACE the configured selector, which is also what
        the shell equivalent does.
        """
        if not extra_args:
            return base_cmd
        base_tokens = base_cmd.split()
        extra_tokens = extra_args.split()
        targets = [t for t in extra_tokens if self._is_selector(t, base_dir=work_dir)]
        if not targets:
            return f"{base_cmd} {extra_args}".strip()
        flags = [t for t in extra_tokens if t not in targets]
        # Index 0 is the program itself; never treat it as a selector.
        kept = [
            t
            for i, t in enumerate(base_tokens)
            if i == 0 or (not self._is_selector(t, base_dir=work_dir) and t not in flags)
        ]
        return " ".join([*kept, *targets, *flags])

    def _format_test_summary(
        self, cmd: str, out: str, returncode: int, max_failures: int, timed_out_after: int | None = None
    ) -> str:
        lines = out.splitlines()
        counts: list[str] = []
        seen_kinds: set[str] = set()
        for line in lines:
            m = self._PYTEST_SUMMARY_RE.match(line.strip())
            if not m:
                continue
            for cm in self._PYTEST_COUNT_RE.finditer(m.group("body")):
                kind = cm.group("kind")
                if kind not in seen_kinds:
                    seen_kinds.add(kind)
                    counts.append(f"{cm.group('n')} {kind}")
            if counts:
                break
        failures: list[str] = []
        for line in lines:
            fm = self._PYTEST_FAIL_RE.match(line.strip())
            if fm:
                if fm.group("test"):
                    msg = (fm.group("msg") or "").strip()
                    mark = line.strip().split()[0]
                    failures.append(f"{mark} {fm.group('test')}" + (f" — {msg}" if msg else ""))
                else:
                    failures.append(f"{fm.group('mark2')} {line.strip()}")
        if timed_out_after is not None:
            # The "Error:" prefix is how the loop counts a failed call; a
            # timeout that reported itself as ordinary output would vanish from
            # the error tally.
            header = (
                f"Error: test command timed out after {timed_out_after}s — "
                f"results below are PARTIAL\n$ {cmd}"
            )
        else:
            header = f"$ {cmd}"
        if counts:
            header += "\n" + ", ".join(counts) + (f"  [exit {returncode}]" if timed_out_after is None else "")
        elif returncode != 0 and timed_out_after is None:
            header += f"\n[exit {returncode}] — could not parse a test summary; use verbose=true for raw output"

        if not failures:
            if returncode == 0 and timed_out_after is None:
                return header + "\nNo failures."
            if timed_out_after is not None:
                tail = "\n".join(ln for ln in lines[-12:] if ln.strip())
                return header + ("\n" + tail if tail else "\n(no output before the kill)")
            tail = "\n".join(ln for ln in lines[-12:] if ln.strip())
            return header + ("\n" + tail if tail else "")

        shown = failures[:max_failures]
        body = [header, "", f"Failures ({len(failures)}):"]
        body += [f"  {f}" for f in shown]
        if len(failures) > len(shown):
            body.append(f"  ... {len(failures) - len(shown)} more (raise max_failures to see)")

        first = None
        for i, line in enumerate(lines):
            fm = self._PYTEST_FAIL_RE.match(line.strip())
            if not fm:
                continue
            raw_id = fm.group("test") or line.strip().split()[1] if len(line.strip().split()) > 1 else ""
            test_id = raw_id.split("::")[-1] if raw_id else ""
            if test_id:
                for j in range(i + 1, min(i + 30, len(lines))):
                    if test_id in lines[j] or "_____" in lines[j]:
                        first = i
                        break
            if first is not None:
                break
        if first is not None:
            traceback = "\n".join(lines[first : first + 25]).rstrip()
            if traceback:
                body += ["", "First failure detail:", traceback]
        return "\n".join(body)

    _LINT_LINE_RE = _re.compile(
        r"^(?P<path>[^\s:][^:]*):(?P<line>\d+)(?::(?P<col>\d+))?:?\s*(?P<rest>.*)$"
    )
    _LINT_RULE_RE = _re.compile(r"\b([A-Z]{1,5}\d{2,4})\b")
    _LINT_CODE_LINE_RE = _re.compile(r"^(?P<rule>[A-Z]{1,5}\d{2,4})\s*(?:\[\*\])?\s*(?P<msg>.*)$")
    _LINT_SUMMARY_RE = _re.compile(r"Found (\d+) (?:error|issue|problem|warning|finding)")

    _GIT_MESSAGE_SUBCOMMANDS: frozenset[str] = frozenset({"commit", "tag", "stash", "merge"})
    _GIT_STATUS_FORMAT_FLAGS: frozenset[str] = frozenset(
        {"--porcelain", "--short", "-s", "--long", "-z", "--ignored"}
    )
    _GIT_EXTRA_DANGEROUS_PATTERNS: tuple[str, ...] = (
        r"\bgit\s+clean\b.*\s-[^\s]*f",
        r"\bgit\s+clean\b.*--force\b",
        r"\bgit\s+reset\b.*--hard\b",
        r"\bgit\s+branch\b.*\s-D\b",
        r"\bgit\s+stash\s+(?:drop|clear)\b",
        r"\bgit\s+checkout\b(?:\s+[^\s]+)*\s+\.\s*$",
        r"\bgit\s+restore\b(?:\s+[^\s]+)*\s+\.\s*$",
    )

    def _exec_git(self, inp: dict) -> str:
        """Git inspection and structured mutation operations with guardrails.

        Read-only subcommands (status, diff, log, show, blame, describe,
        rev-parse, shortlog, and inspection forms of branch/stash/remote/tag)
        run with capability ``read``. Mutating subcommands (add, commit,
        checkout, switch, branch, stash, pull, fetch, push, merge, rebase,
        cherry-pick, restore, reset, mv, rm, revert, clean) are gated as
        ``exec`` by ``permissions.capability_of`` and checked against
        destructive-command guardrails.
        """
        from .permissions import GIT_ALL_SUBCOMMANDS

        sub = str(inp.get("subcommand", "") or "").strip().lower()
        if not sub:
            return "Error: 'subcommand' is required (e.g. status, diff, log, add, commit)."
        if sub not in GIT_ALL_SUBCOMMANDS:
            near = difflib.get_close_matches(sub, sorted(GIT_ALL_SUBCOMMANDS), n=1, cutoff=0.5)
            hint = f" Did you mean '{near[0]}'?" if near else ""
            return (
                f"Error: unsupported git subcommand '{sub}'.{hint} "
                f"Supported: {', '.join(sorted(GIT_ALL_SUBCOMMANDS))}."
            )

        extra = str(inp.get("args", "") or "").strip()
        if _re.search(r"[;&|`$><]|\$\(|&&|\|\|", extra):
            return "Error: 'args' must not contain shell metacharacters; pass plain git arguments."
        try:
            parsed_args = shlex.split(extra) if extra else []
        except ValueError as exc:
            return f"Error: invalid quoting in 'args': {exc}"

        message = inp.get("message")
        if message is not None and str(message) != "":
            if sub not in self._GIT_MESSAGE_SUBCOMMANDS:
                return (
                    f"Error: 'message' is only supported for "
                    f"{', '.join(sorted(self._GIT_MESSAGE_SUBCOMMANDS))}, not '{sub}'."
                )
            message_str = str(message)
        else:
            message_str = None

        raw_files = inp.get("files")
        file_list: list[str] = []
        if raw_files is not None:
            if isinstance(raw_files, str):
                raw_files = [raw_files]
            if not isinstance(raw_files, list) or not all(
                isinstance(f, str) and f.strip() for f in raw_files
            ):
                return "Error: 'files' must be a list of non-empty file path strings."
            file_list = [f.strip() for f in raw_files]

        try:
            max_lines = int(inp.get("max_lines", 120) or 120)
        except (TypeError, ValueError):
            max_lines = 120
        max_lines = max(1, min(max_lines, 2000))

        use_porcelain_summary = False
        cmd: list[str] = ["git", sub]
        if sub == "status":
            explicit_fmt = any(
                t in self._GIT_STATUS_FORMAT_FLAGS
                or t.startswith(("--porcelain=", "--ignored="))
                for t in parsed_args
            )
            if not explicit_fmt:
                cmd.extend(["--porcelain=v1", "--branch"])
                use_porcelain_summary = True

        if sub == "stash" and (message_str is not None or file_list):
            if not parsed_args or parsed_args[0].startswith("-"):
                cmd.append("push")

        cmd.extend(parsed_args)

        # Check destructive-op guardrails BEFORE attaching free-form -m message
        # text so a commit message mentioning "git reset --hard" never trips it.
        check_parts = list(cmd)
        if file_list:
            if "--" not in parsed_args and sub != "mv":
                check_parts.append("--")
            check_parts.extend(file_list)
        check_str = " ".join(check_parts)

        danger_warning = ""
        danger_mode = self.config.dangerous_commands
        if danger_mode != "allow":
            for pattern in (*DANGEROUS_COMMAND_PATTERNS, *self._GIT_EXTRA_DANGEROUS_PATTERNS):
                if _re.search(pattern, check_str):
                    warning = f"WARNING: Dangerous git operation detected (matched: {pattern}): {check_str}"
                    log.warning(warning)
                    if danger_mode == "block":
                        return f"Error: Command blocked by safety guardrail.\n{warning}"
                    danger_warning = warning + "\n"
                    break

        path_err = self._git_path_refusal(sub, parsed_args, file_list)
        if path_err:
            return path_err

        if message_str is not None:
            cmd.extend(["-m", message_str])
        if file_list:
            if "--" not in parsed_args and sub != "mv":
                cmd.append("--")
            cmd.extend(file_list)
        if sub in ("diff", "show", "log") and "--textconv" not in parsed_args:
            cmd.insert(2, "--no-textconv")
            cmd.insert(3, "--no-ext-diff")
        cmd[1:1] = [a for kv in self._GIT_NEUTRAL_CONFIG for a in ("-c", kv)]
        env = {k: v for k, v in os.environ.items() if k not in self._GIT_STRIPPED_ENV}
        env.update(GIT_CONFIG_NOSYSTEM="1", GIT_PAGER="cat", GIT_TERMINAL_PROMPT="0")

        try:
            r = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=self.config.shell_timeout,
                cwd=str(self.project_root),
                env=env,
            )
        except FileNotFoundError:
            return "Error: git is not installed."
        except subprocess.TimeoutExpired:
            return f"Error: git {sub} timed out after {self.config.shell_timeout}s."
        out = (r.stdout or "").rstrip()
        err = (r.stderr or "").rstrip()
        if r.returncode != 0 and not out:
            return f"{danger_warning}Error: git {sub} failed (exit {r.returncode}):\n{err[:2000]}"

        lines = out.splitlines()
        if sub == "status" and use_porcelain_summary:
            out = self._summarise_git_status(lines)
            lines = out.splitlines()
        if len(lines) > max_lines:
            shown = "\n".join(lines[:max_lines])
            out = f"{shown}\n… [{len(lines) - max_lines} more lines — raise max_lines or narrow args]"
        if r.returncode != 0:
            out += f"\n[Exit code: {r.returncode}]"
        if err and (r.returncode != 0 or not out.strip()):
            if out.strip():
                out += f"\n--- stderr ---\n{err[:1000]}"
            else:
                out = err[:2000]
        body = out.strip() if out.strip() else f"[git {sub}: ok]"
        return f"{danger_warning}{body}"

    # Repo config can name programs git runs on any call (fsmonitor on status,
    # pager, external diff, hooks, ssh, credential helpers). The agent can
    # write .git/config, so none of them may come from there.
    _GIT_NEUTRAL_CONFIG = (
        "core.fsmonitor=",
        "core.pager=cat",
        "core.sshCommand=ssh",
        "core.hooksPath=/dev/null",
        "diff.external=",
        "credential.helper=",
        "protocol.ext.allow=never",
        "core.askPass=",
        "sequence.editor=true",
        "core.editor=true",
    )
    _GIT_STRIPPED_ENV = frozenset(
        {"GIT_EXTERNAL_DIFF", "GIT_SSH", "GIT_SSH_COMMAND", "GIT_ASKPASS", "GIT_EDITOR", "GIT_CONFIG_PARAMETERS",
         "GIT_CONFIG_COUNT", "GIT_DIR", "GIT_WORK_TREE"}
    )  # fmt: skip

    def _git_path_refusal(self, sub: str, args: list[str], files: list[str]) -> str | None:
        """Refuse git calls that would read files outside the repository or on the secret denylist."""
        if sub == "diff" and "--no-index" in args:
            return "Error: 'git diff --no-index' is refused: it reads arbitrary files outside the repository. Use multi_file_read."
        root = Path(self.project_root).resolve()
        after_dashdash = args[args.index("--") + 1 :] if "--" in args else []
        secret_probes = list(files) + [a.split("=", 1)[1] if a.startswith("--") and "=" in a else a for a in args]
        secret_probes += [a.rsplit(":", 1)[1] for a in args if ":" in a and not a.startswith("-")]
        secret_probes += [a[2:] for a in args if len(a) > 2 and a[0] == "-" and a[1] != "-"]
        for raw in secret_probes:
            if raw and not raw.startswith("-"):
                p = Path(os.path.expanduser(raw))
                if not self.sandbox.read_allowed(str((p if p.is_absolute() else root / p).resolve())):
                    return f"Error: git path '{raw}' is on the secret denylist and is never read."
        candidates = list(files) + after_dashdash + [a for a in args if not a.startswith("-") and ("/" in a or a.startswith("~"))]
        for raw in candidates:
            if ":" in raw and not raw.startswith(("/", ".", "~")):
                continue
            p = Path(os.path.expanduser(raw))
            p = (p if p.is_absolute() else root / p).resolve()
            if p != root and root not in p.parents and ("/" in raw or raw.startswith("~")) and (
                raw in files or raw in after_dashdash or p.exists()
            ):
                return f"Error: git path '{raw}' is outside the repository ({root})."
        return None

    @staticmethod
    def _summarise_git_status(lines: list[str]) -> str:
        """Collapse a porcelain/long ``git status`` into a counted summary.

        A repo mid-refactor can emit hundreds of untracked paths; the model
        almost always wants the counts and the changed-file set, not every
        ``??`` line. Accepts both ``--porcelain=v1 --branch`` (``## main``)
        and long-form ``On branch main`` headers.
        """
        staged: list[str] = []
        unstaged: list[str] = []
        untracked = 0
        branch = ""
        for raw in lines:
            line = raw.rstrip()
            if line.startswith("## "):
                header = line[3:].strip()
                if header.startswith("No commits yet on "):
                    branch = header[len("No commits yet on ") :]
                elif header.startswith("Initial commit on "):
                    branch = header[len("Initial commit on ") :]
                else:
                    branch = header
                continue
            if line.startswith("On branch "):
                branch = line[len("On branch ") :]
                continue
            if line.startswith("??"):
                untracked += 1
                continue
            if len(line) >= 2 and line[:2].strip():
                code = line[:2]
                path = line[3:] if len(line) > 3 else ""
                if code[0] != " " and code[0] != "?":
                    staged.append(f"{code[0]} {path}")
                if len(code) > 1 and code[1] not in (" ", "?"):
                    unstaged.append(f"{code[1]} {path}")
        total = len(staged) + len(unstaged) + untracked
        if total == 0:
            return (f"On branch {branch}\nworking tree clean" if branch else "working tree clean")
        out = [f"On branch {branch}" if branch else "git status"]
        if staged:
            out.append(f"Staged ({len(staged)}):")
            out += [f"  {s}" for s in staged[:20]]
            if len(staged) > 20:
                out.append(f"  … {len(staged) - 20} more")
        if unstaged:
            out.append(f"Modified, unstaged ({len(unstaged)}):")
            out += [f"  {s}" for s in unstaged[:20]]
            if len(unstaged) > 20:
                out.append(f"  … {len(unstaged) - 20} more")
        if untracked:
            out.append(f"Untracked: {untracked} file(s)")
        return "\n".join(out)

    def _exec_lint(self, inp: dict) -> str:
        """Run the configured linter and SUMMARISE it.

        Justified by the specialist rule: atomic, and strictly more than the
        shell equivalent. The audit log shows 151 lint calls in 30 days and
        79.5% of them pipe into ``tail``/``grep``/``head`` — the model was
        hand-rolling summarisation because raw linter output is too long to
        read. This does the grouping, so the bypass has nothing left to buy.
        """
        cmds, work_dir, err = self._resolve_project_target(inp)
        if err:
            return err
        base = cmds.get("lint", "")
        if not base:
            target = str(inp.get("target", "") or "").strip()
            scope = f" for target '{target}'" if target else ""
            return (
                f"Error: No 'lint' command configured{scope}. Set 'lint_command' in "
                ".ryu/config.yml or set 'project_type' for preset defaults."
            )
        paths = str(inp.get("paths", "") or "").strip()
        try:
            max_findings = int(inp.get("max_findings", 25) or 25)
        except (TypeError, ValueError):
            max_findings = 25
        max_findings = max(1, min(max_findings, 200))

        fixed_note = ""
        before: int | None = None
        if inp.get("fix"):
            fix_cmd = cmds.get("lint_fix", "")
            if not fix_cmd:
                fixed_note = "[fix requested but no lint_fix_command configured]\n"
            else:
                # Count with the plain command, fix once, re-count below. Running
                # the *fix* command across ``paths`` twice both double-applied
                # and ignored ``paths`` on the "before" pass.
                before = self._lint_total(self._invoke_run_lint(base, paths, work_dir))
                self._invoke_run_lint(fix_cmd, paths, work_dir)

        out = self._invoke_run_lint(base, paths, work_dir)
        if out.strip().startswith("Error:"):
            return fixed_note + out.strip()
        findings = self._lint_findings(out)
        reported = self._lint_total(out)
        if before is not None:
            counted = reported if reported is not None else len(findings)
            healed = max(0, before - counted)
            fixed_note = f"Auto-fix applied ({healed} finding(s) resolved).\n"
        if reported == 0 or (reported is None and not findings):
            tail = [ln for ln in out.strip().splitlines() if ln.strip()]
            return f"{fixed_note}Lint clean — no findings.\n{tail[-1] if tail else 'no output'}".strip()
        if not findings:
            # The linter says there are findings but nothing matched the parser.
            # Never report "clean" on a summary that contradicts it.
            return (
                f"{fixed_note}Linter reported {reported} finding(s) but its output "
                f"could not be parsed; raw tail:\n{out.strip()[-1500:]}"
            ).strip()
        return fixed_note + self._format_lint(findings, max_findings)

    def _invoke_run_lint(self, base: str, paths: str, work_dir: Path) -> str:
        fn = self._run_lint
        if getattr(fn, "__func__", None) is ToolExecutor._run_lint:
            return fn(base, paths, cwd=work_dir)
        return fn(base, paths)

    def _run_lint(self, base: str, paths: str, *, cwd: Path | None = None) -> str:
        cmd = self._scoped_lint_cmd(base, paths)
        work_dir = cwd or self.project_root
        try:
            r = _run_group(
                self.sandbox.wrap_bash(cmd, str(work_dir))[0], timeout=self.config.shell_timeout, cwd=str(work_dir)
            )
        except subprocess.TimeoutExpired:
            return f"Error: lint timed out after {self.config.shell_timeout}s: {cmd}"
        return (r.stdout or "") + (r.stderr or "")

    @staticmethod
    def _scoped_lint_cmd(base: str, paths: str) -> str:
        """Replace the command's built-in target with ``paths``.

        Presets already name their target (``ruff check .``, ``npx eslint .``,
        ``go vet ./...``), so appending ``paths`` produced ``ruff check . b.py``
        — which lints everything and reports the given path twice. The caller's
        paths must *replace* the target, not extend it.
        """
        if not paths:
            return base
        tokens = shlex.split(base)
        kept = [t for t in tokens if not _is_path_target(t)]
        return " ".join([*kept, paths])

    def _lint_findings(self, output: str) -> list[tuple[str, str, str]]:
        """Parse findings from either ruff output shape.

        ``path:line[:col]: RULE message`` (concise format) and the default
        vertical format, where the location sits on its own ``--> path:line:col``
        line and the rule code opens the block above it. Matching only the
        concise shape read a real default-format run as clean, so the tool
        printed "Lint clean — no findings." and "Found 4 errors." together.
        """
        found: list[tuple[str, str, str]] = []
        pending_rule = ""
        pending_msg = ""
        for raw in output.splitlines():
            line = raw.strip()
            if not line:
                continue
            loc = line[4:] if line.startswith("--> ") else line
            is_arrow = loc is not line
            m = self._LINT_LINE_RE.match(loc)
            if not m:
                code = self._LINT_CODE_LINE_RE.match(line)
                if code:
                    pending_rule = code.group("rule")
                    pending_msg = code.group("msg").strip()
                continue
            rest = m.group("rest").strip()
            if is_arrow and (rest or not pending_rule):
                # A bare `-->` under a rule header carries the finding; anything
                # else on a `-->` line is ruff's trailing context note.
                continue
            if rest.startswith(("|", "=")):
                continue
            rule_m = self._LINT_RULE_RE.search(rest)
            rule = rule_m.group(1) if rule_m else (pending_rule or "other")
            message = rest or f"{rule} {pending_msg}".strip()
            where = f"{m.group('path')}:{m.group('line')}"
            if m.group("col"):
                where += f":{m.group('col')}"
            found.append((m.group("path"), rule, f"{where}: {message}"))
        return found

    def _lint_total(self, output: str) -> int | None:
        """Finding count from the linter's own summary line, if it printed one."""
        counts = self._LINT_SUMMARY_RE.findall(output)
        return int(counts[-1]) if counts else None

    def _format_lint(self, findings: list[tuple[str, str, str]], max_findings: int) -> str:
        by_rule = _Counter(f[1] for f in findings)
        by_file = _Counter(f[0] for f in findings)
        lines = [f"{len(findings)} finding(s) across {len(by_file)} file(s).", ""]
        lines.append("By rule:")
        for rule, n in by_rule.most_common(12):
            lines.append(f"  {rule:<8} {n:>4}")
        if len(by_rule) > 12:
            lines.append(f"  (+{len(by_rule) - 12} more rules)")
        lines.append("")
        lines.append("Worst files:")
        for path, n in by_file.most_common(8):
            lines.append(f"  {n:>4}  {path}")
        lines.append("")
        lines.append(f"Findings (first {min(max_findings, len(findings))}):")
        for _, _, text in findings[:max_findings]:
            lines.append(f"  {text}")
        if len(findings) > max_findings:
            lines.append(f"  ... {len(findings) - max_findings} more (raise max_findings to see)")
        return "\n".join(lines)

    def _exec_file_overview(self, inp: dict) -> str:
        path = inp.get("path", "")
        if not path:
            return "Error: No path provided"
        p = self._resolve_user_path(path)
        if p.is_dir():
            allow = self.sandbox.read_allowed if getattr(self.sandbox, "mode", "off") != "off" else None
            return dir_overview(p, inp.get("depth", 2), inp.get("include_structure", True), allow=allow)
        if not p.exists():
            return f"Error: '{p}' does not exist"
        return file_structure_overview(p)

    _MAX_FILE_BYTES = 500_000
    _MAX_FILE_LINES = 2_000

    #: Byte budget for a read with no ``view_range``. Traced sessions served
    #: 30-70 KB whole-file reads on nearly every turn; each one stays resident
    #: (reads are persist-by-default) and is rebilled on every later request.
    #: Past this budget the head is served with an outline pointer so the next
    #: read can be a targeted range instead of the whole file again.
    _MAX_UNRANGED_BYTES = 32_000

    #: Prepended to a stub or a diff. A payload carrying it is a *reference* to
    #: a file's text, never the text itself, so it can never serve as the
    #: resident copy for a later dedup decision.
    _READ_DEDUP_MARK = "[ryu: "

    #: Never reuse a read older than this many messages. A stub asks the model
    #: to trust that something far above is current; past this distance the
    #: risk of it having been scrolled out of attention is not worth the saving.
    _READ_MAX_AGE = 12

    #: A diff longer than this is not worth sending; the caller gets the text.
    _READ_MAX_DIFF_LINES = 400

    def _exec_multi_file_read(self, inp: dict) -> str:
        files = inp.get("files") or []
        if not files:
            return "Error: No files provided"
        # Only pay for the residency scan when dedup can actually use it. The
        # flag is documented as a kill-criterion lever that "restores
        # byte-for-byte pre-N9 behaviour" — leaving the O(messages) scan in place
        # meant turning it off still cost every read the walk.
        resident = self._resident_reads() if getattr(self.config, "read_dedup", True) else {}
        parts: list[str] = []
        for f in files:
            if not f.get("path"):
                parts.append("--- ? ---\nError: no path provided")
                continue
            label: object = f["path"]
            try:
                fp = self._resolve_user_path(f["path"])
                label = fp
                parts.append(self._read_one(fp, f.get("view_range"), resident))
            except Exception as e:  # noqa: BLE001 - one bad path must not cost the batch
                parts.append(f"--- {label} ---\nError: {type(e).__name__}: {e}")
        return "\n\n".join(parts)

    def _read_one(self, fp: Path, vr, resident: dict) -> str:
        if not fp.exists():
            return f"--- {fp} ---\nError: file not found"
        file_size = fp.stat().st_size
        if file_size > self._MAX_FILE_BYTES and vr and len(vr) == 2:
            return f"--- {fp} ---\n{self._read_range_streaming(fp, vr[0], vr[1])}"
        if file_size > self._MAX_FILE_BYTES:
            return (
                f"--- {fp} ---\n"
                f"Error: file too large ({file_size:,} bytes > {self._MAX_FILE_BYTES:,} byte limit). "
                f"Use file_overview for structural inspection."
            )
        note = ""
        try:
            content = fp.read_text(encoding="utf-8")
        except UnicodeDecodeError as e:
            content = fp.read_text(encoding="utf-8", errors="replace")
            note = f"[not valid UTF-8 (first bad byte at offset {e.start}); invalid bytes shown as U+FFFD]\n"
        window = ""
        if vr and len(vr) == 2:
            all_lines = content.splitlines()
            start = max(1, vr[0]) - 1
            end = min(len(all_lines), vr[1])
            window = f"{vr[0]}-{vr[1]}"
            numbered = [f"{i + start + 1:>6}\t{line}" for i, line in enumerate(all_lines[start:end])]
            content = "\n".join(numbered)
        else:
            all_lines = content.splitlines()
            keep = min(len(all_lines), self._MAX_FILE_LINES)
            size = 0
            for i, line in enumerate(all_lines[:keep]):
                size += len(line) + 1
                if size > self._MAX_UNRANGED_BYTES:
                    keep = i
                    break
            if keep < len(all_lines):
                omitted = len(all_lines) - keep
                content = (
                    "\n".join(all_lines[:keep])
                    + f"\n\n[truncated: lines {keep + 1}-{len(all_lines)} ({omitted} lines) omitted — "
                    "use file_overview for the outline, then view_range for the section you need]"
                )
        content = self._dedupe_read(fp, content, window, resident, diffable=not window)
        return f"--- {fp} ---\n{note}{content}"

    def _read_range_streaming(self, fp: Path, first: int, last: int) -> str:
        """Numbered lines first..last of a file too large to load whole."""
        first = max(1, int(first))
        out: list[str] = []
        size = 0
        with open(fp, encoding="utf-8", errors="replace") as fh:
            for n, line in enumerate(fh, 1):
                if n < first:
                    continue
                if n > last:
                    break
                row = f"{n:>6}\t{line.rstrip(chr(10))}"
                size += len(row) + 1
                if size > self._MAX_UNRANGED_BYTES:
                    out.append(f"[truncated at line {n}: range exceeds {self._MAX_UNRANGED_BYTES:,} bytes]")
                    break
                out.append(row)
        return "\n".join(out)

    def _dedupe_read(
        self,
        fp: Path,
        served: str,
        window: str,
        resident: dict[tuple[str, str], tuple[str, int]],
        *,
        diffable: bool,
    ) -> str:
        """Answer a repeat read with a stub or a diff instead of the bytes.

        *served* is the text this read would return. When the identical text is
        still sitting in the conversation, repeating it buys nothing and costs
        tokens — the model already has it. When the file has moved on, the
        useful answer is *what changed*, not the whole file again: that also
        removes the version ambiguity of holding five copies at five ages.

        A stub is only ever issued for text that is provably still resident (see
        :meth:`_resident_reads`), and it names the line range plus the first
        line so the model can confirm the identity without a round trip.
        """
        if not getattr(self.config, "read_dedup", True):
            return served
        try:
            key = (str(fp.resolve()), window)
        except OSError:
            return served
        prev = resident.get(key)
        if prev is None:
            return served
        prev_text, age = prev
        if age > self._READ_MAX_AGE:
            return served
        # Compare in canonical form: a body arriving from the conversation has
        # been through splitlines(), so it has no trailing newline, while the
        # text a fresh read would serve does. Comparing raw strings would make
        # every unchanged file look changed.
        if self._canon(prev_text) == self._canon(served):
            where = f"lines {window}" if window else f"{len(served.splitlines())} lines"
            head = served.splitlines()[0][:80] if served else ""
            # Age 0 is the common case — the previous result is usually still
            # the last message — so it gets its own wording rather than
            # reading as a degenerate count.
            when = "just above" if age == 0 else f"{age} message(s) back"
            return (
                f"{self._READ_DEDUP_MARK}unchanged since your read {when} — "
                f"{where}, first line {head!r}. That text is still in context, so it is "
                f"not repeated. Pass a view_range for a specific section, or re-read after the "
                f"file changes to get a diff.]"
            )
        if not diffable:
            return served
        diff = self._read_diff(fp, prev_text, served)
        if diff is None:
            return served
        when = "just above" if age == 0 else f"{age} message(s) back"
        return (
            f"{self._READ_DEDUP_MARK}changed since your read {when} — "
            f"showing the diff, not the whole file.]\n{diff}"
        )

    @staticmethod
    def _canon(text: str) -> str:
        """Line-normalised form used for every dedup comparison."""
        return "\n".join(text.splitlines())

    def _read_diff(self, fp: Path, old: str, new: str) -> str | None:
        """Unified diff of a re-read, or ``None`` when a diff is not cheaper."""
        import difflib

        lines = list(
            difflib.unified_diff(
                old.splitlines(),
                new.splitlines(),
                fromfile=f"a/{fp.name}",
                tofile=f"b/{fp.name}",
                lineterm="",
                n=3,
            )
        )
        if not lines or len(lines) > self._READ_MAX_DIFF_LINES:
            return None
        return "\n".join(lines)

    @staticmethod
    def _split_read_sections(text: str) -> list[str]:
        """Split a bundled ``multi_file_read`` result back into per-file bodies."""
        sections: list[str] = []
        current: list[str] = []
        for line in text.splitlines():
            if line.startswith("--- ") and line.endswith(" ---"):
                if current:
                    sections.append("\n".join(current))
                    current = []
            else:
                current.append(line)
        if current:
            sections.append("\n".join(current))
        return sections

    @staticmethod
    def _tool_result_text(content: Any) -> str:
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            return "".join(b.get("text", "") for b in content if isinstance(b, dict))
        return ""

    def _resident_reads(self) -> dict[tuple[str, str], tuple[str, int]]:
        """File text the model can still *see*, keyed by path and read window.

        Residency is read off the live messages rather than inferred from a
        counter: eviction replaces a whole turn, which removes the
        ``tool_result`` with it, so the result's presence *is* the ground truth.
        That is safer than consulting the turn index, which is rebuilt from the
        messages on every call and therefore forgets nothing that still exists
        and remembers nothing that does not.

        Returns ``{(abs_path, window): (text, age_in_messages)}``, where window
        is ``""`` for a whole-file read or ``"<start>-<end>"`` for a ranged
        one. Stubs and diffs are skipped: they reference the text, they are not
        the text.
        """
        out: dict[tuple[str, str], tuple[str, int]] = {}
        try:
            msgs = self.messages or []
        except Exception:
            return out
        last = len(msgs) - 1
        uses: dict[str, dict] = {}
        for i, msg in enumerate(msgs):
            content = msg.get("content")
            if not isinstance(content, list):
                continue
            for block in content:
                if not isinstance(block, dict):
                    continue
                if block.get("type") == "tool_use":
                    uses[block.get("id") or ""] = block
                    continue
                if block.get("type") != "tool_result":
                    continue
                use = uses.get(block.get("tool_use_id") or "")
                if not use or use.get("name") != "multi_file_read":
                    continue
                text = self._tool_result_text(block.get("content"))
                if not text:
                    continue
                specs = [s for s in ((use.get("input") or {}).get("files") or []) if isinstance(s, dict)]
                sections = self._split_read_sections(text)
                # A count mismatch means a body contained a ``--- x ---`` line
                # of its own; we cannot attribute the sections, so skip this
                # result rather than risk pairing a stub with the wrong file.
                if len(sections) != len(specs):
                    continue
                for spec, section in zip(specs, sections, strict=True):
                    path = spec.get("path")
                    if not path or section.startswith("Error:"):
                        continue
                    if section.startswith((self._READ_DEDUP_MARK, self._STUB_MARK)):
                        continue
                    vr = spec.get("view_range")
                    window = f"{vr[0]}-{vr[1]}" if isinstance(vr, (list, tuple)) and len(vr) == 2 else ""
                    try:
                        norm = str(self._resolve_user_path(path).resolve())
                    except OSError:
                        continue
                    out[(norm, window)] = (section, last - i)
        return out

    @staticmethod
    def _edit_miss_hint(content: str, old: str) -> str:
        """Build a concise nearest-line or whitespace-drift hint for a missed str_replace."""
        if not old or not content:
            return ""
        # Check for whitespace-only mismatch (leading/trailing spaces or indentation).
        old_lines = [ln.strip() for ln in old.splitlines() if ln.strip()]
        if not old_lines:
            return ""
        needle = old_lines[0]
        file_lines = content.splitlines()
        for lineno, line in enumerate(file_lines, 1):
            if line.strip() == needle:
                return f" (whitespace/context mismatch near line {lineno}: {line.strip()[:80]!r})"
        best_ratio = 0.0
        best_lineno = 0
        best_text = ""
        for lineno, line in enumerate(file_lines, 1):
            stripped = line.strip()
            if not stripped:
                continue
            ratio = difflib.SequenceMatcher(None, needle, stripped).ratio()
            if ratio > best_ratio:
                best_ratio = ratio
                best_lineno = lineno
                best_text = stripped
        if best_ratio >= 0.6 and best_lineno:
            return f" (nearest line {best_lineno}: {best_text[:80]!r})"
        return ""

    def _exec_multi_file_edit(self, inp: dict) -> str:
        edits = inp.get("edits") or []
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
        applied = 0
        stopped_at: int | None = None
        for i, edit in enumerate(edits):
            ok, msg = self._apply_one_edit(i, edit)
            results.append(msg)
            if ok:
                applied += 1
            elif not continue_on_error:
                stopped_at = i
                break
        total = len(edits)
        if applied < total:
            line = f"Applied {applied} of {total} edits"
            if stopped_at is not None and stopped_at + 1 < total:
                rest = f"{stopped_at + 2}" if stopped_at + 2 == total else f"{stopped_at + 2}-{total}"
                line += f"; edit{'s' if stopped_at + 2 < total else ''} {rest} not attempted"
            results.append(line + ".")
        return "\n".join(results)

    @staticmethod
    def _read_for_edit(ep: Path) -> tuple[str, str, str]:
        """``(lf_text, ending, disk_text)`` for an edit target.

        Matching happens in LF space, the same view ``multi_file_read`` shows the
        model. The file's dominant ending (CRLF vs LF, majority wins; a mixed
        file is written back entirely in its dominant ending) is re-applied on
        write. Decoding is strict: substituting bytes and writing them back
        would corrupt the file.
        """
        raw = ep.read_bytes()
        try:
            disk = raw.decode("utf-8")
        except UnicodeDecodeError as e:
            raise ValueError(
                f"cannot edit non-UTF-8 file (invalid bytes at offset {e.start}); convert it first"
            ) from None
        crlf = disk.count("\r\n")
        ending = "\r\n" if crlf and crlf > disk.count("\n") - crlf else "\n"
        return disk.replace("\r\n", "\n").replace("\r", "\n"), ending, disk

    @staticmethod
    def _write_for_edit(ep: Path, lf_text: str, ending: str) -> None:
        out = lf_text.replace("\n", ending) if ending != "\n" else lf_text
        ep.write_text(out, encoding="utf-8", newline="")

    def _apply_one_edit(self, i: int, edit) -> tuple[bool, str]:
        """Apply one edit. ``(applied, result line)``; never raises."""
        n = i + 1
        if isinstance(edit, str):
            import json as _json

            try:
                edit = _json.loads(edit)
            except Exception:
                return False, f"Edit {n}: Error: item is a string and could not be parsed as JSON: {edit!r:.80}"
        if not isinstance(edit, dict):
            return False, f"Edit {n}: Error: expected a dict but got {type(edit).__name__!r}"
        if not edit.get("path"):
            return False, f"Edit {n}: Error: no path provided"
        label: object = edit["path"]
        try:
            ep = self._resolve_user_path(edit["path"])
            label = ep
            return self._apply_edit_op(n, ep, edit)
        except Exception as e:  # noqa: BLE001 - report per edit; earlier edits are already on disk
            return False, f"Edit {n} ({label}): Error \u2014 not applied: {type(e).__name__}: {e}"

    def _apply_edit_op(self, n: int, ep: Path, edit: dict) -> tuple[bool, str]:
        op = str(edit.get("command") or "").strip().lower()
        if not op:
            if "file_text" in edit:
                op = "create"
            elif "insert_line" in edit:
                op = "insert"
            else:
                op = "str_replace"

        if op == "create":
            text = edit.get("file_text")
            if text is None:
                text = edit.get("new_str", "")
            ep.parent.mkdir(parents=True, exist_ok=True)
            if ep.exists():
                snapshot = self._read_for_edit(ep)[2]
                self._undo_history.setdefault(str(ep), []).append(snapshot)
            ep.write_text(str(text), encoding="utf-8", newline="")
            return True, f"Edit {n} ({ep}): CREATED ({len(str(text).splitlines())} lines)"

        if op == "insert":
            if not ep.exists():
                return False, f"Edit {n}: Error: '{ep}' not found"
            try:
                insert_line = int(edit.get("insert_line", 0))
            except (TypeError, ValueError):
                return False, f"Edit {n} ({ep}): Error: insert_line must be an integer"
            content, ending, disk = self._read_for_edit(ep)
            lines = content.splitlines(keepends=True)
            text = edit.get("new_str")
            if text is None:
                text = edit.get("file_text", "")
            text = str(text).replace("\r\n", "\n")
            if text and not text.endswith("\n"):
                text += "\n"
            idx = max(0, min(insert_line, len(lines)))
            if text and idx == len(lines) and lines and not lines[-1].endswith("\n"):
                text = "\n" + text
            self._undo_history.setdefault(str(ep), []).append(disk)
            lines.insert(idx, text)
            self._write_for_edit(ep, "".join(lines), ending)
            return True, f"Edit {n} ({ep}): INSERTED at line {idx}"

        if op in ("undo", "undo_edit"):
            hist = self._undo_history.get(str(ep))
            if not hist:
                return False, f"Edit {n} ({ep}): Error: No undo history for '{ep}'"
            ep.write_text(hist[-1], encoding="utf-8", newline="")
            hist.pop()
            return True, f"Edit {n} ({ep}): UNDONE"

        if op != "str_replace":
            return False, f"Edit {n} ({ep}): Error: unknown edit command {op!r} (use str_replace, create, insert, or undo)"
        if not ep.exists():
            return False, f"Edit {n}: Error: '{ep}' not found"
        if "old_str" not in edit or "new_str" not in edit:
            return False, (
                f"Edit {n} ({ep}): Error: str_replace requires 'old_str' and 'new_str' "
                "(or pass 'file_text' to create, 'insert_line' + 'new_str' to insert)"
            )
        old = str(edit.get("old_str", "")).replace("\r\n", "\n")
        new = str(edit.get("new_str", "")).replace("\r\n", "\n")
        if old == "":
            return False, (
                f"Edit {n} ({ep}): Error: old_str is empty. Use command 'create' to write a whole file, "
                "or 'insert' with insert_line to add lines."
            )
        content, ending, disk = self._read_for_edit(ep)
        replace_all = bool(edit.get("replace_all", False))
        count = content.count(old)
        if count == 0:
            return False, f"Edit {n} ({ep}): Error: string not found{self._edit_miss_hint(content, old)}"
        if count > 1 and not replace_all:
            return False, (
                f"Edit {n} ({ep}): Error: string appears {count} times. "
                f"Set replace_all=true to change all {count}, or include more "
                f"surrounding context to make old_str unique."
            )
        self._undo_history.setdefault(str(ep), []).append(disk)
        new_content = content.replace(old, new) if replace_all else content.replace(old, new, 1)
        self._write_for_edit(ep, new_content, ending)
        return True, f"Edit {n} ({ep}): OK ({count} replaced)" if replace_all else f"Edit {n} ({ep}): OK"

    def _authoring_trailer(self) -> str:
        """The commit trailer pinning which model and backend wrote this change.

        Several models drive this repo, and nothing in the history distinguished
        one author's commit from another's. That is not cosmetic: when a commit
        turns out to be wrong, "which model produced it" is the first question
        and the only honest answer used to be "unknown". A trailer answers it
        from the commit itself, so it survives the conversation being gone.

        Returns the body suffix (leading newline included) or "" when the model
        is unknown — an empty trailer would be a lie dressed as metadata.
        """
        try:
            model = (getattr(self.config, "model", "") or "").strip()
        except Exception:
            model = ""
        if not model:
            return ""
        try:
            backend = (getattr(self.api, "backend_name", "") or getattr(self.config, "backend", "") or "").strip()
        except Exception:
            backend = ""
        trailer = f"\n\nAuthored-By: {model}"
        if backend:
            trailer += f"\nAuthored-Backend: {backend}"
        return trailer

    def _record_scope_writes(self, name: str, inp: dict) -> None:
        from .sandbox import write_paths_of

        paths = write_paths_of(name, inp)
        if not paths:
            return
        root = Path(getattr(self, "project_root", None) or Path.cwd())
        owner = self.current_job_owner()
        with self._lock:
            bucket = self._scope_writes.setdefault(owner, set())
            for raw in paths:
                p = Path(raw).expanduser()
                bucket.add(str((p if p.is_absolute() else root / p).resolve()))

    _SNAPSHOT_HASH_CAP = 50 * 1024 * 1024

    def _scope_snapshot(self, cwd: Path) -> dict[str, tuple] | None:
        """Signature (status code, content) of every dirty or untracked path, keyed by absolute path."""
        try:
            top = subprocess.run(
                ["git", "rev-parse", "--show-toplevel"], cwd=cwd, capture_output=True, text=True
            )
            st = subprocess.run(
                ["git", "status", "--porcelain=v1", "-z", "--untracked-files=all"], cwd=cwd, capture_output=True
            )
        except OSError:
            return None
        if top.returncode != 0 or st.returncode != 0:
            return None
        root = Path(top.stdout.strip()).resolve()
        fields = st.stdout.decode("utf-8", "surrogateescape").split("\0")
        snap: dict[str, tuple] = {}
        i = 0
        while i < len(fields):
            entry = fields[i]
            i += 1
            if len(entry) < 4:
                continue
            xy, rel = entry[:2], entry[3:]
            rels = [rel]
            if xy[0] in "RC" and i < len(fields):
                rels.append(fields[i])
                i += 1
            for r in rels:
                p = root / r
                snap[str(p)] = (xy, self._content_sig(p))
        return snap

    def _content_sig(self, p: Path) -> tuple:
        try:
            st = p.lstat()
        except OSError:
            return ("missing",)
        if p.is_symlink():
            return ("link", os.readlink(p))
        if not p.is_file():
            return ("other", st.st_mode)
        if st.st_size > self._SNAPSHOT_HASH_CAP:
            log.info("scope snapshot: %s exceeds hash cap; using size+mtime", p)
            return ("big", st.st_size, st.st_mtime_ns)
        h = hashlib.sha256()
        try:
            with open(p, "rb") as fh:
                for chunk in iter(lambda: fh.read(1 << 20), b""):
                    h.update(chunk)
        except OSError:
            return ("unreadable", st.st_size, st.st_mtime_ns)
        return ("sha256", h.hexdigest())

    def _classify_scope_changes(
        self, owner: str | None, snap: dict[str, tuple], now: dict[str, tuple], skip: tuple[Path, ...]
    ) -> tuple[list[str], dict[str, str]]:
        """Split dirty paths into ours-to-stage and left-unstaged-with-reason."""
        with self._lock:
            mine = set(self._scope_writes.get(owner, ()))
            other_writes = {o: set(w) for o, w in self._scope_writes.items() if o != owner}
            other_snaps = {o: s for o, s in self._scope_snaps.items() if o != owner}
        label = lambda o: o or "leader"  # noqa: E731
        stage: list[str] = sorted(mine)
        left: dict[str, str] = {}
        for path, sig in sorted(now.items()):
            if path in mine or any(Path(path).is_relative_to(s) for s in skip):
                continue
            claimants = [o for o, w in other_writes.items() if path in w]
            if claimants:
                left[path] = "claimed by scope " + ", ".join(label(o) for o in claimants)
            elif snap.get(path) == sig:
                left[path] = "pre-existing dirty (unchanged since this scope opened)"
            elif rivals := [o for o, s in other_snaps.items() if s.get(path) != sig]:
                left[path] = "ambiguous (changed while scope " + ", ".join(label(o) for o in rivals) + " was also open)"
            else:
                stage.append(path)
        return stage, left

    def _scoped_save(self, cwd: Path, version_file: Path, msg: str) -> tuple[int | None, str]:
        """Commit only the calling scope's own changes, then forget its scope."""
        if not hasattr(self, "_scope_writes"):
            return self._git_save(cwd, version_file, msg, changelog=True)
        owner = self.current_job_owner()
        snaps = getattr(self, "_scope_snaps", {})
        with self._lock:
            scope = sorted(self._scope_writes.get(owner, ()))
            snap = snaps.get(owner)
        reasons: dict[str, str] = {}
        now = self._scope_snapshot(cwd) if snap is not None else None
        if snap is not None and now is not None:
            skip = (cwd / ".ryu" / "tasks", version_file, cwd / "CHANGELOG.md")
            scope, reasons = self._classify_scope_changes(owner, snap, now, skip)
            out = self._git_save(cwd, version_file, msg, changelog=True, scope=scope, snapshot=True)
        else:
            out = self._git_save(cwd, version_file, msg, changelog=True, scope=scope)
        with self._lock:
            self._scope_writes.pop(owner, None)
            snaps.pop(owner, None)
        left = subprocess.run(["git", "status", "--porcelain"], cwd=cwd, capture_output=True, text=True)
        rest = [ln[3:] for ln in left.stdout.splitlines() if ln.strip()]
        if rest:
            root = cwd.resolve()
            why = {}
            for p, r in reasons.items():
                try:
                    why[str(Path(p).relative_to(root))] = r
                except ValueError:
                    why[p] = r
            default = "not written by this scope's tools"
            rows = [f"  {p} — {why.get(p, default)}" for p in rest[:30]]
            if len(rest) > 30:
                rows.append(f"  … +{len(rest) - 30} more")
            block = "⚠ Left unstaged — NOT in this commit:\n" + "\n".join(rows)
            self._stage_note = f"{self._stage_note}\n{block}" if self._stage_note else block
        return out

    def _git_save(
        self,
        cwd: Path,
        version_file: Path,
        msg: str,
        changelog: bool = False,
        scope: list[str] | None = None,
        snapshot: bool = False,
    ) -> tuple[int | None, str]:
        """Run :meth:`_git_save_locked` under a per-repository lock.

        Two saves interleaving read the same VERSION, and the loser's
        "nothing to commit" rollback rewrote VERSION behind the winner's commit.
        """
        probe = subprocess.run(["git", "rev-parse", "--absolute-git-dir"], cwd=cwd, capture_output=True, text=True)
        git_dir = probe.stdout.strip() if probe.returncode == 0 else ""
        if not git_dir:
            return self._git_save_locked(cwd, version_file, msg, changelog, scope, snapshot)
        try:
            with file_lock(Path(git_dir) / "ryu-save", timeout=60.0):
                return self._git_save_locked(cwd, version_file, msg, changelog, scope, snapshot)
        except TimeoutError as exc:
            raise RuntimeError(f"git commit skipped: another save holds the repository lock ({exc})") from exc

    def _stage(
        self, cwd: Path, scope: list[str] | None, extra: list[Path], snapshot: bool = False
    ) -> subprocess.CompletedProcess:
        """Stage *scope* (plus task records and *extra*). Without a snapshot, an empty or
        unchanged scope falls back to staging everything."""
        self._stage_note = ""
        root = cwd.resolve()
        if scope or snapshot:
            paths = [p for p in (scope or []) if Path(p).is_relative_to(root)]
            tasks_dir = root / ".ryu" / "tasks"
            paths += [str(p) for p in (tasks_dir, *extra) if p.exists()]
            if not paths:
                return subprocess.CompletedProcess(["git", "add"], 0, "", "")
            tracked = subprocess.run(
                ["git", "ls-files", "--", *paths], cwd=cwd, capture_output=True, text=True
            ).stdout.split()
            spec = [p for p in paths if Path(p).exists()] + [str(root / t) for t in tracked if not (root / t).exists()]
            r = subprocess.run(["git", "add", "-A", "--", *spec], cwd=cwd, capture_output=True, text=True)
            if snapshot:
                return r
            staged = subprocess.run(
                ["git", "diff", "--cached", "--name-only"], cwd=cwd, capture_output=True, text=True
            ).stdout.split()
            ours = {str(Path(p).resolve().relative_to(root)) for p in (scope or []) if Path(p).is_relative_to(root)}
            if r.returncode != 0 or any(s in ours for s in staged):
                return r
        self._stage_note = (
            "Warning: no tool-written files in this scope changed, so this commit staged with git add --all "
            "(it may include other agents' or shell-made edits)."
        )
        return subprocess.run(["git", "add", "--all"], cwd=cwd, capture_output=True, text=True)

    def _git_save_locked(
        self,
        cwd: Path,
        version_file: Path,
        msg: str,
        changelog: bool = False,
        scope: list[str] | None = None,
        snapshot: bool = False,
    ) -> tuple[int | None, str]:
        """Stage all changes and commit, bumping VERSION when present.

        When *version_file* exists, increments its integer version, formats the
        commit message as ``[{version}] {msg}``, and (when ``changelog=True``
        and ``CHANGELOG.md`` exists) prepends a changelog entry in the same
        commit. When no VERSION file exists, commits directly with *msg* and
        returns ``(None, msg)`` without creating a VERSION file.
        """
        version: int | None = None
        orig_version_text: str | None = None
        orig_changelog_text: str | None = None
        changelog_file = cwd / "CHANGELOG.md"

        pending = subprocess.run(["git", "status", "--porcelain"], cwd=cwd, capture_output=True, text=True)
        if pending.returncode == 0 and not pending.stdout.strip():
            # Checked before the bump: the bump itself is a change, so checking
            # after it let every save on a clean tree commit a version-only commit.
            raise NothingToCommit("git commit skipped: nothing to commit (working tree clean)")

        if version_file.exists():
            orig_version_text = version_file.read_text()
            try:
                version = int(orig_version_text.strip()) + 1
            except ValueError:
                version = 1
            version_file.write_text(str(version) + "\n")
            commit_msg = f"[{version}] {msg}"
            if changelog and changelog_file.exists():
                orig_changelog_text = changelog_file.read_text()
                self._append_changelog(cwd, version, msg)
        else:
            commit_msg = msg

        if scope is None:
            result = subprocess.run(["git", "add", "--all"], cwd=cwd, capture_output=True, text=True)
        else:
            result = self._stage(cwd, scope, [version_file, changelog_file], snapshot)
        if result.returncode != 0:
            if orig_version_text is not None:
                version_file.write_text(orig_version_text)
            if orig_changelog_text is not None:
                changelog_file.write_text(orig_changelog_text)
            raise RuntimeError(f"git add failed: {result.stderr}")
        status = subprocess.run(
            ["git", "diff", "--cached", "--quiet"],
            cwd=cwd,
            capture_output=True,
            text=True,
        )
        if status.returncode == 0:
            if orig_version_text is not None:
                version_file.write_text(orig_version_text)
            if orig_changelog_text is not None:
                changelog_file.write_text(orig_changelog_text)
            raise NothingToCommit("git commit skipped: nothing to commit (working tree clean)")
        result = subprocess.run(
            ["git", "commit", "-m", commit_msg + self._authoring_trailer()], cwd=cwd, capture_output=True, text=True
        )
        if result.returncode != 0:
            raise RuntimeError(f"git commit failed: {result.stderr}")
        return version, commit_msg

    def _exec_get_user_input(self, inp: dict) -> str:
        if not self.agent.allow_user_input:
            return "Error: get_user_input is not available in non-interactive mode"
        prompt = inp.get("prompt", "Input required: ")
        try:
            user_input = input(f"\n[user input requested] {prompt}\n >> ")
            return user_input if user_input else "(empty response)"
        except (EOFError, KeyboardInterrupt):
            return "(user cancelled input)"

    _SEQ_TEMPLATE_RE = _re.compile(
        r"\{\{\s*([A-Za-z_][A-Za-z0-9_-]*)(?:\.([A-Za-z0-9_]+))?\s*\}\}"
    )
    _SEQ_STEP_NUM_RE = _re.compile(r"^step_?(\d+)$")
    _SEQ_EXIT_CODE_RE = _re.compile(r"\[(?:exit\s+code:\s*|exit\s+)(-?\d+)\]", _re.IGNORECASE)
    _SEQ_TEST_FAIL_RE = _re.compile(r"(?:\b[1-9]\d*\s+failed\b|^Failures\s*\([1-9]\d*\):)", _re.MULTILINE)
    _MAX_SEQUENCE_DEPTH = 8

    @classmethod
    def _eval_step_outcome(cls, result: str) -> tuple[bool, int]:
        """Classify a step's result into ``(ok, exit_code)``.

        Avoids false failures when normal output (e.g. search results or file
        contents) merely contains the word ``failed``.
        """
        text = result or ""
        m = cls._SEQ_EXIT_CODE_RE.search(text)
        if m:
            rc = int(m.group(1))
            ok = rc == 0 and not text.startswith("Error")
            return ok, rc
        if text.startswith("Error"):
            return False, 1
        if cls._SEQ_TEST_FAIL_RE.search(text):
            return False, 1
        return True, 0

    def _resolve_step_record(
        self,
        ref: str,
        records: list[dict[str, Any]],
        named: dict[str, dict[str, Any]],
    ) -> dict[str, Any] | None:
        if ref == "prev":
            return records[-1] if records else None
        if ref in named:
            return named[ref]
        m = self._SEQ_STEP_NUM_RE.match(ref)
        if m:
            idx = int(m.group(1)) - 1
            if 0 <= idx < len(records):
                return records[idx]
        return None

    def _interpolate_step_refs(
        self,
        value: Any,
        prior: list[str] | list[dict[str, Any]],
        named: dict[str, dict[str, Any]] | None = None,
    ) -> Any:
        """Substitute ``{{stepN}}``, ``{{id}}``, ``{{prev}}`` (and ``.field``) placeholders.

        ``stepN`` is 1-indexed; ``id`` matches a prior step's ``id``; ``prev``
        refers to the immediately preceding executed step. ``.field`` pulls a
        top-level JSON field if the output parses as JSON, or falls back to
        outcome metadata (``ok``, ``exit_code``, ``output``).
        """
        records: list[dict[str, Any]] = [
            r if isinstance(r, dict) else {"output": str(r), "ok": True, "exit_code": 0}
            for r in prior
        ]
        named_map = named or {}

        if isinstance(value, str):

            def _sub(m: _re.Match) -> str:
                ref = m.group(1)
                field = m.group(2)
                rec = self._resolve_step_record(ref, records, named_map)
                if rec is None:
                    return m.group(0)
                raw = str(rec.get("output", ""))
                if field:
                    try:
                        parsed = json.loads(raw)
                        if isinstance(parsed, dict) and field in parsed:
                            val = parsed[field]
                            return val if isinstance(val, str) else json.dumps(val)
                    except (ValueError, TypeError):
                        pass
                    if field == "ok":
                        return "true" if rec.get("ok") else "false"
                    if field == "exit_code":
                        return str(rec.get("exit_code", 0))
                    if field == "output":
                        return raw
                return raw

            return self._SEQ_TEMPLATE_RE.sub(_sub, value)
        if isinstance(value, dict):
            return {k: self._interpolate_step_refs(v, records, named_map) for k, v in value.items()}
        if isinstance(value, list):
            return [self._interpolate_step_refs(v, records, named_map) for v in value]
        return value

    def _eval_when(
        self,
        when: Any,
        records: list[dict[str, Any]],
        named: dict[str, dict[str, Any]],
    ) -> bool:
        """Evaluate a step's ``when`` condition against prior step records."""
        if when is None:
            return True
        if isinstance(when, bool):
            return when
        if isinstance(when, str):
            expr = when.strip()
            low = expr.lower()
            if low in ("", "always", "true"):
                return True
            if low in ("never", "false"):
                return False
            if low in ("prev_ok", "on_success", "ok"):
                return bool(records[-1]["ok"]) if records else True
            if low in ("prev_failed", "on_failure", "failed"):
                return (not bool(records[-1]["ok"])) if records else False
            resolved = str(self._interpolate_step_refs(expr, records, named)).strip()
            for op in ("==", "!="):
                if op in resolved:
                    lhs, rhs = (p.strip() for p in resolved.split(op, 1))
                    return (lhs == rhs) if op == "==" else (lhs != rhs)
            return resolved.lower() not in ("", "false", "0", "none", "null")
        if isinstance(when, dict):
            step_ref = str(when.get("step") or "prev")
            rec = self._resolve_step_record(step_ref, records, named)
            if "value" in when:
                target = str(self._interpolate_step_refs(when["value"], records, named))
            else:
                target = str(rec.get("output", "")) if rec is not None else ""
            if "ok" in when:
                if rec is None or bool(rec.get("ok")) != bool(when["ok"]):
                    return False
            if "exit_code" in when:
                if rec is None:
                    return False
                expected = when["exit_code"]
                actual = rec.get("exit_code")
                if isinstance(expected, list):
                    if actual not in expected:
                        return False
                elif actual != expected:
                    return False
            if "equals" in when:
                rhs = str(self._interpolate_step_refs(when["equals"], records, named))
                if target.strip() != rhs.strip():
                    return False
            if "not_equals" in when:
                rhs = str(self._interpolate_step_refs(when["not_equals"], records, named))
                if target.strip() == rhs.strip():
                    return False
            if "contains" in when:
                needle = str(self._interpolate_step_refs(when["contains"], records, named))
                if needle not in target:
                    return False
            if "not_contains" in when:
                needle = str(self._interpolate_step_refs(when["not_contains"], records, named))
                if needle in target:
                    return False
            pattern = when.get("regex") if "regex" in when else when.get("matches")
            if pattern is not None:
                pat = str(self._interpolate_step_refs(pattern, records, named))
                try:
                    if not _re.search(pat, target):
                        return False
                except _re.error:
                    return False
            return True
        return bool(when)

    def _run_sequence_steps(
        self,
        steps: list[dict[str, Any]],
        *,
        continue_on_error: bool,
        results: list[str],
        records: list[dict[str, Any]],
        named: dict[str, dict[str, Any]],
        depth: int,
    ) -> tuple[bool, Any]:
        """Execute a list of sequence steps with conditional branching and switch.

        Returns ``(all_ok, control_signal_or_None)``.
        """
        if depth > self._MAX_SEQUENCE_DEPTH:
            results.append(
                f"Error: sequence recursion depth limit exceeded (max {self._MAX_SEQUENCE_DEPTH})."
            )
            return False, None

        from .core import interpret_tool_result

        overall_ok = True
        for step in steps:
            if not isinstance(step, dict):
                results.append("Error: sequence step must be an object.")
                overall_ok = False
                if not continue_on_error:
                    return False, None
                continue

            step_id = str(step.get("id") or "").strip()
            label_id = f"[{step_id}] " if step_id else ""

            if "when" in step and not self._eval_when(step.get("when"), records, named):
                step_num = len(records) + 1
                tname = step.get("tool") or ("switch" if "switch" in step else "step")
                results.append(f"Step {step_num} {label_id}({tname}): skipped (when condition not met)")
                continue

            tool_name = step.get("tool")
            switch_spec = step.get("switch")

            if not tool_name and isinstance(switch_spec, dict):
                ok_sw, ctrl = self._run_switch(
                    switch_spec,
                    continue_on_error=continue_on_error,
                    results=results,
                    records=records,
                    named=named,
                    depth=depth + 1,
                )
                if ctrl is not None:
                    return False, ctrl
                if not ok_sw:
                    overall_ok = False
                    if not continue_on_error:
                        return False, None
                continue

            if not tool_name:
                step_num = len(records) + 1
                msg = "Error - no tool name"
                results.append(f"Step {step_num}: {msg}")
                rec = {"id": step_id or None, "tool": None, "output": msg, "ok": False, "exit_code": 1}
                records.append(rec)
                if step_id:
                    named[step_id] = rec
                overall_ok = False
                if not continue_on_error:
                    return False, None
                continue

            tool_input = dict(step.get("input", {}) or {})
            if records:
                tool_input = self._interpolate_step_refs(tool_input, records, named)
            if step.get("pass_result") and records:
                tool_input["previous_result"] = records[-1]["output"]

            step_num = len(records) + 1
            fake_tool_use = {
                "name": tool_name,
                "input": tool_input,
                "id": f"seq_{depth}_{step_num}_{int(time.time())}",
            }
            result = self.exec_tool(fake_tool_use)
            sig = interpret_tool_result(result)
            if not sig.is_normal:
                results.append(f"Step {step_num} {label_id}({tool_name}): {sig.action.value}")
                return False, result

            ok, exit_code = self._eval_step_outcome(result)
            rec = {
                "id": step_id or None,
                "tool": tool_name,
                "output": result,
                "ok": ok,
                "exit_code": exit_code,
            }
            records.append(rec)
            if step_id:
                named[step_id] = rec
            results.append(f"Step {step_num} {label_id}({tool_name}): {result}")

            if isinstance(switch_spec, dict):
                ok_sw, ctrl = self._run_switch(
                    switch_spec,
                    continue_on_error=continue_on_error,
                    results=results,
                    records=records,
                    named=named,
                    depth=depth + 1,
                )
                if ctrl is not None:
                    return False, ctrl
                if not ok_sw:
                    overall_ok = False
                    if not continue_on_error:
                        return False, None
                continue

            on_ok_branch = step.get("on_success") if "on_success" in step else step.get("on_true")
            on_fail_branch = step.get("on_failure") if "on_failure" in step else step.get("on_false")

            if ok:
                if isinstance(on_ok_branch, list) and on_ok_branch:
                    br_ok, ctrl = self._run_sequence_steps(
                        on_ok_branch,
                        continue_on_error=continue_on_error,
                        results=results,
                        records=records,
                        named=named,
                        depth=depth + 1,
                    )
                    if ctrl is not None:
                        return False, ctrl
                    if not br_ok:
                        overall_ok = False
                        if not continue_on_error:
                            return False, None
            else:
                if isinstance(on_fail_branch, list) and on_fail_branch:
                    br_ok, ctrl = self._run_sequence_steps(
                        on_fail_branch,
                        continue_on_error=continue_on_error,
                        results=results,
                        records=records,
                        named=named,
                        depth=depth + 1,
                    )
                    if ctrl is not None:
                        return False, ctrl
                    if not br_ok:
                        overall_ok = False
                        if not continue_on_error:
                            return False, None
                else:
                    overall_ok = False
                    if not continue_on_error:
                        return False, None

        return overall_ok, None

    def _run_switch(
        self,
        switch_spec: dict[str, Any],
        *,
        continue_on_error: bool,
        results: list[str],
        records: list[dict[str, Any]],
        named: dict[str, dict[str, Any]],
        depth: int,
    ) -> tuple[bool, Any]:
        if depth > self._MAX_SEQUENCE_DEPTH:
            results.append(
                f"Error: sequence recursion depth limit exceeded (max {self._MAX_SEQUENCE_DEPTH})."
            )
            return False, None
        on_expr = switch_spec.get("on", "{{prev}}")
        val = str(self._interpolate_step_refs(on_expr, records, named)).strip()
        cases = switch_spec.get("cases") or {}
        branch: list[dict[str, Any]] | None = None
        matched_label = "default"
        if isinstance(cases, dict):
            if val in cases and isinstance(cases[val], list):
                branch = cases[val]
                matched_label = val
            else:
                for ck, cv in cases.items():
                    if str(ck).strip() == val and isinstance(cv, list):
                        branch = cv
                        matched_label = str(ck)
                        break
        if branch is None and isinstance(switch_spec.get("default"), list):
            branch = switch_spec["default"]
        if not branch:
            results.append(f"Switch ({val!r}): no matching case")
            return True, None
        results.append(f"Switch ({val!r}) -> case {matched_label!r}:")
        return self._run_sequence_steps(
            branch,
            continue_on_error=continue_on_error,
            results=results,
            records=records,
            named=named,
            depth=depth,
        )

    def _exec_sequence(self, inp: dict) -> str:
        steps = inp.get("steps", [])
        if not steps:
            return "Error: No steps provided"
        cur_depth = getattr(self._owner_local, "sequence_depth", 0)
        if cur_depth >= self._MAX_SEQUENCE_DEPTH:
            return f"Error: sequence recursion depth limit exceeded (max {self._MAX_SEQUENCE_DEPTH})."
        self._owner_local.sequence_depth = cur_depth + 1
        try:
            continue_on_error = bool(inp.get("continue_on_error", False))
            results: list[str] = []
            records: list[dict[str, Any]] = []
            named: dict[str, dict[str, Any]] = {}
            _ok, ctrl = self._run_sequence_steps(
                steps,
                continue_on_error=continue_on_error,
                results=results,
                records=records,
                named=named,
                depth=cur_depth + 1,
            )
            if ctrl is not None:
                return ctrl
            return "\n".join(results)
        finally:
            self._owner_local.sequence_depth = cur_depth

    @staticmethod
    def _repo_root() -> Path:
        """Directory of the ryu checkout this executor is running from.

        A method, not an inline ``Path(__file__)``, because it is the seam that
        makes ``finish``/``upgrade`` testable without touching the real repo.
        """
        return Path(__file__).parent.parent.resolve()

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
                cwd=repo_dir,
                capture_output=True,
                text=True,
                timeout=15,
            )
            if r.returncode == 0:
                lst = subprocess.run(
                    ["git", "tag", "-l", "pre-upgrade-*", "--sort=refname"],
                    cwd=repo_dir,
                    capture_output=True,
                    text=True,
                    timeout=15,
                )
                tags = [t for t in lst.stdout.split() if t]
                for old in tags[:-10]:
                    subprocess.run(["git", "tag", "-d", old], cwd=repo_dir, capture_output=True, text=True, timeout=15)
                return tag
        except Exception:
            log.debug("pre-upgrade tagging failed", exc_info=True)
        return ""

    #: Probe run in a *fresh, isolated* interpreter after ``pip install -e .``.
    #: Reports JSON so the caller never has to parse a traceback textually, and
    #: never raises on a bad install -- a broken install is exactly the input it
    #: is supposed to describe.
    _INSTALL_PROBE = r"""
import importlib
import importlib.metadata as md
import json
import sys
from pathlib import Path

errors = []
info = {"errors": errors, "modules": {}, "entry_points": [], "ok": False}

try:
    dist = md.distribution("ryu-ai")
except Exception as e:
    errors.append("distribution 'ryu-ai' has no metadata: %s: %s" % (type(e).__name__, e))
    dist = None
else:
    info["version"] = dist.version
    want = sys.argv[1] if len(sys.argv) > 1 else ""
    if want and dist.version != want:
        errors.append("installed version %r != VERSION file %r" % (dist.version, want))

for mod in ("ryu_ai", "tui"):
    try:
        m = importlib.import_module(mod)
    except Exception as e:
        errors.append("import %s: %s: %s" % (mod, type(e).__name__, e))
    else:
        info["modules"][mod] = getattr(m, "__file__", None)

# The console scripts are the package's public surface: `pyproject.toml` names
# them and a wrong `py-modules`/package-data list breaks them while leaving
# `import ryu_ai` working. Loading each one is the only way to know they resolve.
expected = {
    "ryu", "ryu-ai", "ryu-cli", "ryu-eval", "ryu-setup", "ryu-toolstats", "ryu-effectiveness",
}
try:
    eps = md.entry_points(group="console_scripts")
except Exception as e:
    errors.append("entry points unreadable: %s: %s" % (type(e).__name__, e))
    eps = []
seen = set()
for ep in eps:
    if ep.name not in expected:
        continue
    seen.add(ep.name)
    try:
        ep.load()
    except Exception as e:
        errors.append("console script %s -> %s: %s: %s" % (ep.name, ep.value, type(e).__name__, e))
    else:
        info["entry_points"].append(ep.name)
for missing in sorted(expected - seen):
    errors.append("console script %r is not installed" % missing)

# Package data is not importable, so nothing above would notice it going
# missing. `tools.json` is the whole tool registry; a wheel without it starts
# an agent with no tools.
ryu_file = info["modules"].get("ryu_ai")
if ryu_file:
    pkg = Path(ryu_file).parent
    for rel in ("tools.json", "templates/system_prompt.txt"):
        if not (pkg / rel).exists():
            errors.append("package data missing: ryu_ai/%s" % rel)

    # A shadowed install: `pip install -e .` was run in *this* checkout (its
    # egg-info is here), so the interpreter must resolve `ryu_ai` back to this
    # tree. If it resolves elsewhere, some other checkout is winning on
    # sys.path and every "verified" run is really exercising different code --
    # green checks on a tree nobody edited.
    repo = Path(sys.argv[2]) if len(sys.argv) > 2 else None
    if repo is not None and any(repo.glob("*.egg-info")):
        try:
            pkg.resolve().relative_to(repo.resolve())
        except ValueError:
            errors.append(
                "editable install is shadowed: ryu_ai resolves to %s, outside %s" % (pkg, repo)
            )

info["ok"] = not errors
print(json.dumps(info))
"""

    @classmethod
    def _smoke_installed_package(
        cls, repo_dir: Path, expected_version: str = "", python: str | None = None
    ) -> str:
        """Verify what ``pip install`` *actually produced*, not the source tree.

        Returns ``""`` when the install is sound, else a report to abort on.

        The check runs in a throwaway cwd with ``-I``, which drops the script
        directory and any inherited ``PYTHONPATH`` from ``sys.path``. That is
        the whole point: the previous smoke ran ``import ryu_ai`` with
        ``cwd=repo_dir``, where the working tree shadows site-packages, so it
        passed whether or not the install did anything at all -- it could only
        ever confirm the source tree imports, which ruff and the eval guard had
        already established.

        *python* overrides the interpreter, so the same probe can assert "this
        interpreter cannot see the package" (the case where pip installed into
        a different environment than the one ryu runs on).
        """
        probe = python or sys.executable
        with tempfile.TemporaryDirectory(prefix="ryu-install-probe-") as tmp:
            try:
                r = subprocess.run(
                    [probe, "-I", "-c", cls._INSTALL_PROBE, expected_version, str(repo_dir)],
                    cwd=tmp,
                    capture_output=True,
                    text=True,
                    timeout=180,
                )
            except (subprocess.TimeoutExpired, OSError) as e:
                return f"Installed-package smoke could not run: {type(e).__name__}: {e}"

        combined = ((r.stdout or "") + (r.stderr or "")).strip()
        if r.returncode != 0:
            return f"Installed-package smoke crashed (exit {r.returncode}):\n{combined[:1500]}"
        try:
            info = json.loads(combined.splitlines()[-1])
        except (ValueError, IndexError):
            return f"Installed-package smoke produced no report:\n{combined[:1500]}"

        errors = info.get("errors") or []
        if errors or not info.get("ok"):
            listed = "\n".join(f"  - {e}" for e in errors[:12]) or "  - (no detail)"
            return f"Installed-package smoke failed:\n{listed}"
        return ""

    @classmethod
    def _pip_install_editable(cls, repo_dir: Path, python: str | None = None) -> str:
        """Reinstall the tree and prove the result works; ``""`` when it does.

        Install and verification are one step on purpose: between them there is
        a window where the interpreter's path points at code nobody has checked,
        and a caller that installs without verifying is a caller that ships it.
        """
        probe = python or sys.executable
        result = subprocess.run(
            [probe, "-m", "pip", "install", "-e", "."],
            cwd=repo_dir,
            capture_output=True,
            text=True,
            timeout=600,
        )
        if result.returncode != 0:
            detail = (result.stderr or "") + (result.stdout or "")
            return f"pip install -e . failed (exit {result.returncode}):\n{detail.strip()[:1500]}"

        expected = ""
        try:
            expected = (repo_dir / "VERSION").read_text().strip()
        except OSError:
            pass
        return cls._smoke_installed_package(repo_dir, expected, python=python)

    @staticmethod
    def _git_output(repo_dir: Path, *args: str) -> str:
        """Stdout of a git command, or "" when it fails. Read-only by design."""
        try:
            r = subprocess.run(["git", *args], cwd=repo_dir, capture_output=True, text=True, timeout=30)
        except (subprocess.TimeoutExpired, OSError):
            return ""
        return r.stdout.strip() if r.returncode == 0 else ""

    @classmethod
    def _rollback_self_edit(
        cls, repo_dir: Path, tag: str = "", python: str | None = None, reinstall: bool = True
    ) -> str:
        """Undo a self-edit whose install was broken, and say what happened.

        The old code returned ``"Rollback: git reset --hard <tag> && pip install
        -e ."`` and left the repository on the broken commit. A hint is only a
        remedy if the reader acts on it, and the reader here is the very model
        whose freshly installed tooling is now suspect -- the failure mode where
        it does not read the hint is precisely the one that matters. So the
        reversal happens here.

        ``git reset --hard`` restores ``VERSION`` along with the code, and the
        reinstall then puts last-known-good on the interpreter's path. The
        failed commit is reported by SHA so it is never lost by accident
        (``reset --hard`` keeps it on the reflog, but the reflog is not a
        commit message).
        """
        failed = cls._git_output(repo_dir, "rev-parse", "HEAD")
        target = tag if tag and cls._git_output(repo_dir, "rev-parse", "--verify", f"{tag}^{{commit}}") else ""
        if not target:
            # No pre-upgrade tag (tagging is best-effort and can fail on a
            # locked repo): the commit is still HEAD, so its parent is the
            # last-known-good state.
            parent = cls._git_output(repo_dir, "rev-parse", "--verify", "HEAD~1^{commit}")
            if not parent:
                return (
                    f"Could not roll back: no pre-upgrade tag and no parent commit.\n"
                    f"The broken install stands at {failed or 'HEAD'} — fix it by hand."
                )
            target = "HEAD~1"

        try:
            reset = subprocess.run(
                ["git", "reset", "--hard", target], cwd=repo_dir, capture_output=True, text=True, timeout=60
            )
        except (subprocess.TimeoutExpired, OSError) as e:
            return f"Rollback failed ({type(e).__name__}: {e}) — reset to {target} by hand."
        if reset.returncode != 0:
            detail = (reset.stderr or reset.stdout).strip()[:800]
            return f"Rollback failed — `git reset --hard {target}` errored:\n{detail}"

        restored = cls._git_output(repo_dir, "rev-parse", "HEAD")
        lines = [
            f"Auto-rolled back to {tag or target} ({restored[:12]}).",
            f"  broken commit: {failed[:12] if failed else '(unknown)'}  (still in the reflog)",
        ]
        if not reinstall:
            lines.append("  reinstall: skipped")
            return "\n".join(lines)
        if not (repo_dir / "pyproject.toml").exists():
            lines.append("  reinstall: skipped (no pyproject.toml to install)")
            return "\n".join(lines)

        install_err = cls._pip_install_editable(repo_dir, python=python)
        if install_err:
            lines.append(f"  reinstall FAILED — the tree is restored but the install is not:\n{install_err}")
        else:
            lines.append("  reinstalled and re-verified ✓")
        return "\n".join(lines)

    def _install_and_verify(self, repo_dir: Path, rollback_tag: str = "") -> str:
        """Install the tree, prove the installed package works, roll back if not.

        Returns ``""`` when the install verified, else the failure report with
        the rollback outcome already appended -- the caller must abort on any
        non-empty result, because by then the tree has been restored and it is
        about to falsely report success.

        Shared by ``finish`` and ``upgrade`` so the two cannot drift: the guard
        that protected one and not the other is how the install-first bug
        survived in the first place.
        """
        install_err = self._pip_install_editable(repo_dir)
        if not install_err:
            return ""
        rollback = self._rollback_self_edit(repo_dir, rollback_tag)
        return f"{install_err}\n\n{rollback}"

    @staticmethod
    def _run_eval_guard() -> str:
        """Run the ryu-eval regression harness before a self-modifying commit.

        Returns "" on pass, or a failure report that should abort the
        upgrade/finish.  This is the guardrail that catches a self-edit which
        breaks the tool loop *before* it is committed and reinstalled.

        Fails CLOSED.  Every caller is gated on the agent working inside the
        ryu repo itself, where the suite is guaranteed to exist -- so "the
        suite was not available" there means the guard could not run, not that
        it was not applicable.  Skipping on that basis turned the gate into a
        no-op exactly when it was needed (missing pytest, or an import the
        self-edit broke).  ``RYU_ALLOW_UNGATED_SELF_EDIT=1`` is the deliberate
        way out.
        """
        try:
            from .evalcli import run_evals

            rc, out = run_evals()
        except Exception as e:
            log.warning("ryu-eval guard errored: %s", e)
            if os.environ.get("RYU_ALLOW_UNGATED_SELF_EDIT") == "1":
                return ""
            return (
                f"ryu-eval guard could not run ({e}) — aborting self-edit.\n"
                "Fix the guard, or set RYU_ALLOW_UNGATED_SELF_EDIT=1 to commit ungated."
            )
        if rc != 0:
            tail = "\n".join(out.splitlines()[-25:])
            return f"ryu-eval failed — aborting (self-edit broke the tool loop?):\n{tail}"
        if "— skipped" in out:
            if os.environ.get("RYU_ALLOW_UNGATED_SELF_EDIT") == "1":
                log.warning("ryu-eval skipped, proceeding: %s", out)
                return ""
            return (
                f"ryu-eval did not run: {out.strip()}\n"
                "Self-editing ryu without its regression suite is ungated. "
                "Set RYU_ALLOW_UNGATED_SELF_EDIT=1 to proceed anyway."
            )
        return ""

    def _exec_set_system(self, inp: dict) -> str:
        project_desc = inp.get("project_description", "")
        task_desc = inp.get("task_description", "")
        domain = inp.get("domain", "")
        if not project_desc:
            return "Error: No project_description provided"
        if not domain:
            return "Error: No domain provided"
        return self.agent._generate_custom_system_prompt(project_desc, task_desc, domain)

    def _preflight_self_edit(self, repo_dir: Path) -> str:
        """Gate a self-edit before it is committed; ``""`` when it may proceed.

        Lint, then a source-tree smoke, then the eval suite. All three run
        against the *working tree* and all three are cheap, so a self-edit that
        breaks at source level never reaches a commit. They cannot, however,
        say anything about the installed package -- the working tree shadows
        site-packages -- which is why the post-install verification exists.
        """
        lint_result = subprocess.run(
            ["ruff", "check", "."], cwd=repo_dir, capture_output=True, text=True, timeout=60
        )
        if lint_result.returncode != 0:
            lint_output = (lint_result.stdout or "") + (lint_result.stderr or "")
            return f"Lint failed - aborting finish:\n{lint_output}"
        smoke_result = subprocess.run(
            [sys.executable, "-c", "import ryu_ai; import tui"],
            cwd=repo_dir,
            capture_output=True,
            text=True,
            timeout=30,
        )
        if smoke_result.returncode != 0:
            smoke_output = (smoke_result.stdout or "") + (smoke_result.stderr or "")
            return f"Smoke test failed - aborting finish:\n{smoke_output}"
        return self._run_eval_guard()

    @staticmethod
    def _type_check(repo_dir: Path) -> str:
        """Run mypy over ``ryu_ai``; ``""`` when clean, else a refusal with its output."""
        try:
            result = subprocess.run(
                [sys.executable, "-m", "mypy", "ryu_ai"],
                cwd=repo_dir,
                capture_output=True,
                text=True,
                timeout=180,
            )
        except subprocess.TimeoutExpired:
            return "Type check timed out after 180s - aborting finish. Nothing was committed."
        if result.returncode == 0:
            return ""
        output = ((result.stdout or "") + (result.stderr or "")).strip()
        if len(output) > 2000:
            output = "...\n" + output[-2000:].split("\n", 1)[-1]
        return f"Type check failed (mypy ryu_ai) - aborting finish. Nothing was committed.\n{output}"

    def _exec_finish(self, inp: dict) -> str:
        msg = inp.get("message", "")
        if not msg:
            return "Error: No message provided"
        repo_dir = self._repo_root()
        cwd = self.project_root.resolve()
        is_ryu_project = cwd == repo_dir or cwd.is_relative_to(repo_dir)

        if is_ryu_project:
            preflight_err = self._preflight_self_edit(repo_dir)
            if preflight_err:
                return preflight_err

        blocked = self._verify_diff(cwd, msg)
        if blocked:
            return blocked

        version_file = cwd / "VERSION"
        clean = self._tree_clean(cwd)
        if is_ryu_project and not clean:
            type_err = self._type_check(repo_dir)
            if type_err:
                return type_err
        rollback_tag = self._tag_pre_upgrade(repo_dir) if is_ryu_project and not clean else ""
        try:
            if clean:
                raise NothingToCommit("git commit skipped: nothing to commit (working tree clean)")
            version, commit_msg = self._scoped_save(cwd, version_file, msg)
        except NothingToCommit as e:
            if rollback_tag:
                subprocess.run(["git", "tag", "-d", rollback_tag], cwd=repo_dir, capture_output=True, text=True)
            if not is_ryu_project:
                return str(e)
            # "finish" still means "verify my work": install and probe, but
            # with no commit there is nothing to roll back, so none is attempted.
            install_err = self._pip_install_editable(repo_dir)
            if install_err:
                return (
                    "Nothing to commit (working tree clean), and the installed package did NOT verify. "
                    f"Nothing was committed and nothing was rolled back.\n{install_err}"
                )
            return "Nothing to commit (working tree clean); installed package verified."
        except RuntimeError as e:
            return f"Error: save failed — {e}"

        pip_status = ""
        if is_ryu_project:
            # Install AND verify as one step. The old order was smoke -> tag ->
            # commit -> pip install, which meant the smoke ran against the
            # working tree before the install and could not see a broken or
            # shadowed package at all; a failing install then left the commit
            # standing with a rollback hint nobody was obliged to follow.
            install_err = self._install_and_verify(repo_dir, rollback_tag)
            if install_err:
                ver_tag = f" [{version}]" if version is not None else ""
                return f"Saved{ver_tag} but the install did not verify — finish aborted.\n{install_err}"
            pip_status = "pip install -e . ✓ (installed package verified)"

        summary = self._build_finish_summary(msg, version, commit_msg, pip_status, cwd)
        if getattr(self, "_stage_note", ""):
            summary += f"\n  {self._stage_note}"
        return _control(f"__FINISH__:{summary}", _action().FINISH, summary)

    @staticmethod
    def _tree_clean(cwd: Path) -> bool:
        r = subprocess.run(["git", "status", "--porcelain"], cwd=cwd, capture_output=True, text=True)
        return r.returncode == 0 and not r.stdout.strip()

    _VERIFY_DIFF_CHARS = 60_000

    def _pending_diff(self, cwd: Path) -> str:
        """Working-tree diff against HEAD, untracked files included as additions."""

        def _git(*args: str) -> str:
            r = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, errors="replace")
            return r.stdout if r.returncode == 0 else ""

        parts = [_git("diff", "HEAD", "--", ".", ":(exclude).ryu")]
        for rel in _git("ls-files", "--others", "--exclude-standard").splitlines():
            if rel.startswith(".ryu/"):
                continue
            r = subprocess.run(
                ["git", "diff", "--no-index", "/dev/null", rel], cwd=cwd, capture_output=True, text=True, errors="replace"
            )
            parts.append(r.stdout)
        return "".join(parts)

    def _verify_diff(self, cwd: Path, requirement: str) -> str | None:
        """Critic pass before a commit. Returns the block message, or None to proceed.

        A BLOCK verdict stops the commit once per distinct diff. Calling again
        unchanged commits anyway, so the model can overrule the critic without a
        new flag, and the critic never reverts anything.
        """
        cfg = self.config
        if not getattr(cfg, "verify_before_commit", False):
            return None
        try:
            diff = self._pending_diff(cwd)
        except Exception:
            log.debug("verifier diff failed", exc_info=True)
            return None
        changed = sum(
            1
            for line in diff.splitlines()
            if line[:1] in "+-" and not line.startswith(("+++", "---"))
        )
        if changed < int(getattr(cfg, "verify_min_diff_lines", 80) or 0):
            return None
        digest = hashlib.sha1(diff.encode("utf-8", "replace")).hexdigest()
        if self.__dict__.get("_verify_overruled") == digest:
            return None
        orch = getattr(self.agent, "orchestrator", None)
        if orch is None:
            return None
        body = diff if len(diff) <= self._VERIFY_DIFF_CHARS else diff[: self._VERIFY_DIFF_CHARS] + "\n[diff truncated]"
        task = (
            "Review this diff against the requirement before it is committed. Report only "
            "defects that make it wrong or incomplete for the requirement, each with path:line. "
            "End with exactly one line: `VERDICT: OK` or `VERDICT: BLOCK`.\n\n"
            f"## Requirement\n{requirement.strip()}\n\n## Diff ({changed} changed lines)\n{body}"
        )
        inp: dict[str, Any] = {"template": "code-reviewer", "name": "commit-verifier", "task": task}
        if getattr(cfg, "verify_model", ""):
            inp["model"] = cfg.verify_model
        try:
            report = orch.handle_tool("agent_create", inp, caller_id=None)
        except Exception:
            log.debug("verifier failed", exc_info=True)
            return None
        verdicts = _re.findall(r"VERDICT:\s*`?(OK|BLOCK)", report or "")
        if not verdicts or verdicts[-1] != "BLOCK":
            return None
        self.__dict__["_verify_overruled"] = digest
        return (
            "Commit held: the verifier returned BLOCK. Fix the findings, or call again "
            "with the diff unchanged to commit anyway.\n\n" + report.strip()[-6000:]
        )

    def _build_finish_summary(self, msg: str, version: int | None, commit_msg: str, pip_status: str, cwd: Path) -> str:
        """Compose the completion summary card displayed in the TUI."""
        header = f"✓ Finished  v{version}" if version is not None else "✓ Finished"
        lines = [
            "─" * 52,
            header,
            "─" * 52,
            f"  {msg}",
            "",
            f"  commit : {commit_msg}",
        ]
        if pip_status:
            lines.append(f"  install: {pip_status}")
        try:
            tm = self.task_mgr
            pending = [t for t in tm.get_all_tasks() if is_actionable(t)]
            if pending:
                lines.append(f"  pending: {len(pending)} task(s) remaining")
        except Exception:
            pass
        lines.append("─" * 52)
        return "\n".join(lines)

    _SKIP_DIRS: frozenset[str] = frozenset(
        {
            ".git",
            ".hg",
            ".svn",
            "__pycache__",
            ".venv",
            "venv",
            "node_modules",
            ".ryu",
            ".mypy_cache",
            ".pytest_cache",
            ".ruff_cache",
            ".tox",
            ".nox",
            ".eggs",
            ".benchmarks",
            ".cache",
            ".next",
            ".nuxt",
            ".svelte-kit",
            "dist",
            "build",
            "target",
            "site-packages",
            "htmlcov",
        }
    )
    _BINARY_EXTENSIONS: frozenset[str] = frozenset(
        {
            "png",
            "jpg",
            "jpeg",
            "gif",
            "ico",
            "svg",
            "pdf",
            "zip",
            "tar",
            "gz",
            "bz2",
            "xz",
            "whl",
            "pyc",
            "pyo",
            "so",
            "dylib",
            "exe",
            "dll",
            "bin",
            "dat",
            "db",
            "sqlite",
        }
    )

    def _exec_search_files(self, inp: dict) -> str:
        query = inp.get("query", "")
        if not query:
            return "Error: No query provided"
        mode = inp.get("mode", "literal")
        if mode not in ("literal", "regex", "symbol"):
            return "Error: mode must be 'literal', 'regex', or 'symbol'"
        output_mode = inp.get("output_mode", "content")
        if output_mode not in ("content", "files", "count"):
            return "Error: output_mode must be 'content', 'files', or 'count'"
        raw_paths = inp.get("paths") or []
        if isinstance(raw_paths, str):
            raw_paths = [raw_paths]
        roots = [self._resolve_user_path(p or ".") for p in (raw_paths or [inp.get("path") or "."])]
        missing = [str(r) for r in roots if not r.exists()]
        if missing:
            return (
                f"Error: path(s) not found: {', '.join(missing)}. "
                "Pass an existing file or directory (default '.', the project root)."
            )
        if not roots:
            roots = [Path(".")]
        # Resolve only for de-duplication; display names stay as the caller
        # wrote them so `grep a.py b.py` reads back the same either way.
        seen_roots: set[str] = set()
        search_roots: list[Path] = []
        for root in roots:
            key = str(root.resolve())
            if key in seen_roots:
                continue
            seen_roots.add(key)
            search_roots.append(root)
        extensions: list[str] | None = inp.get("extensions")
        if extensions:
            extensions = [e.lstrip(".").lower() for e in extensions]
        max_results: int = int(inp.get("max_results") or 50)
        raw_ctx = inp.get("context_lines")
        context_lines: int = 2 if raw_ctx is None else max(0, int(raw_ctx))

        try:
            if mode == "literal":
                pattern = _re.compile(_re.escape(query), _re.IGNORECASE)
            elif mode == "regex":
                pattern = _re.compile(query, _re.MULTILINE)
            else:
                pat = rf"^\s*(def|class)\s+{_re.escape(query)}\b"
                pattern = _re.compile(pat, _re.MULTILINE)
                if not extensions:
                    extensions = ["py"]
        except _re.error as exc:
            return f"Error: Invalid regex — {exc}"

        ext_set = frozenset(extensions) if extensions else None
        skip_dirs = self._SKIP_DIRS
        binary_exts = self._BINARY_EXTENSIONS
        lit_bytes_lower = query.lower().encode("ascii") if mode == "literal" and query.isascii() else None
        sym_bytes = query.encode("utf-8") if mode == "symbol" else None
        need_content = output_mode == "content"
        proj_root_resolved: Path | None = None

        results: list[str] = []
        file_hits: list[tuple[str, int]] = []
        total_matches = 0
        output_chars = 0
        MAX_CHARS = 8000
        MAX_FILE_BYTES = self._MAX_FILE_BYTES

        jailed = getattr(self.sandbox, "mode", "off") != "off"

        def _iter_files(root: Path):
            if root.is_file():
                yield root, None
                return
            stack: list[Path] = [root]
            while stack:
                cur = stack.pop()
                try:
                    with os.scandir(cur) as it:
                        entries = list(it)
                except OSError:
                    continue
                dirs: list[Path] = []
                files: list[tuple[Path, os.DirEntry]] = []
                for entry in entries:
                    name = entry.name
                    try:
                        if jailed and not self.sandbox.read_allowed(entry.path):
                            continue
                        if entry.is_dir(follow_symlinks=False):
                            if name not in skip_dirs and not name.endswith(".egg-info"):
                                dirs.append(Path(entry.path))
                        elif entry.is_file(follow_symlinks=True):
                            dot = name.rfind(".")
                            ext = name[dot + 1 :].lower() if dot != -1 else ""
                            if ext in binary_exts:
                                continue
                            if ext_set and ext not in ext_set:
                                continue
                            files.append((Path(entry.path), entry))
                    except OSError:
                        continue
                files.sort(key=lambda pair: pair[0].name)
                yield from files
                dirs.sort(key=lambda p: p.name, reverse=True)
                stack.extend(dirs)

        def _display(fpath: Path, root: Path, root_is_file: bool) -> str:
            """Name a hit the way the caller would recognise it.

            When the caller searched a bare file, ``relative_to`` yields '.' and
            every hit prints under an identical ``── . ──`` header — the file
            naming is lost, which defeats ``grep a.py b.py``.
            """
            nonlocal proj_root_resolved
            if root_is_file:
                try:
                    if proj_root_resolved is None:
                        proj_root_resolved = self.project_root.resolve()
                    return str(fpath.resolve().relative_to(proj_root_resolved))
                except (ValueError, OSError):
                    return str(fpath)
            return str(fpath.relative_to(root)) if fpath.is_relative_to(root) else str(fpath)

        seen_files: set[tuple[int, int]] = set()
        stop = False
        for search_path in search_roots:
            if stop:
                break
            root_is_file = search_path.is_file()
            for fpath, entry in _iter_files(search_path):
                if need_content and output_chars >= MAX_CHARS:
                    stop = True
                    break
                try:
                    st = entry.stat(follow_symlinks=True) if entry is not None else fpath.stat()
                except OSError:
                    continue
                file_key = (st.st_dev, st.st_ino)
                if file_key in seen_files:
                    continue
                seen_files.add(file_key)
                file_size = st.st_size
                if file_size == 0:
                    continue
                if file_size > MAX_FILE_BYTES:
                    if need_content:
                        rel = _display(fpath, search_path, root_is_file)
                        results.append(
                            f"\n── {rel} ── [skipped: {file_size:,} bytes > {MAX_FILE_BYTES:,} byte limit]"
                        )
                        output_chars += 60
                    continue
                try:
                    with open(fpath, "rb") as fh:
                        raw = fh.read()
                except OSError:
                    continue
                if b"\x00" in raw[:4096]:
                    continue
                if lit_bytes_lower is not None:
                    if lit_bytes_lower not in raw.lower():
                        continue
                elif sym_bytes is not None:
                    if sym_bytes not in raw:
                        continue
                text = raw.decode("utf-8", errors="replace")
                if not pattern.search(text):
                    continue
                lines_list = text.splitlines()
                file_matches: list[str] = []
                file_count = 0
                for lineno, line in enumerate(lines_list, 1):
                    if pattern.search(line):
                        total_matches += 1
                        file_count += 1
                        if need_content:
                            ctx_start = max(0, lineno - 1 - context_lines)
                            ctx_end = min(len(lines_list), lineno + context_lines)
                            block_lines = []
                            for ci in range(ctx_start, ctx_end):
                                marker = ">" if ci == lineno - 1 else " "
                                block_lines.append(f"  {marker} {ci + 1:4d} │ {lines_list[ci]}")
                            file_matches.append("\n".join(block_lines))
                        if need_content and total_matches >= max_results:
                            break
                if file_count:
                    rel = _display(fpath, search_path, root_is_file)
                    file_hits.append((str(rel), file_count))
                    if need_content:
                        header = f"\n── {rel} ──"
                        block = header + "\n" + ("\n" + "  " + "·" * 30 + "\n").join(file_matches)
                        output_chars += len(block)
                        results.append(block)
                if (total_matches if need_content else len(file_hits)) >= max_results:
                    stop = True
                    break

        if not file_hits and not results:
            return f"No matches found for {query!r} (mode={mode})."

        if output_mode == "files":
            lines = [f"Found {total_matches} match(es) in {len(file_hits)} file(s):"]
            for rel, n in file_hits:
                lines.append(f"  {n:>4}  {rel}")
            if len(file_hits) >= max_results:
                lines.append(f"\n[Capped at {max_results} files — use max_results to increase]")
            return "\n".join(lines)

        if output_mode == "count":
            lines = [f"Found {total_matches} match(es) in {len(file_hits)} file(s):"]
            for rel, n in sorted(file_hits, key=lambda h: -h[1]):
                lines.append(f"  {n:>4}  {rel}")
            if len(file_hits) >= max_results:
                lines.append(f"\n[Capped at {max_results} files — use max_results to increase]")
            return "\n".join(lines)

        summary = f"Found {total_matches} match(es) across {len(results)} file(s):"
        output = summary + "".join(results)
        if output_chars > MAX_CHARS:
            output = output[:MAX_CHARS] + (
                f"\n\n… [truncated — {total_matches} total matches, showing first {MAX_CHARS} chars]"
            )
        if total_matches >= max_results:
            output += f"\n\n[Capped at {max_results} results — use max_results to increase]"
        return output

    def _exec_memory(self, inp: dict) -> str:
        """Write/manage memories. Reads go through memory_list / memory_get.

        ``scope`` selects the tier: ``project`` (default, this repo's
        ``.ryu/memory.json``) or ``global`` (``~/.ryu/memory.json``, shared by
        every project).  It is only passed through when set, so a plain
        :class:`MemoryStore` — which has no tiers — still works unchanged.
        """
        mem = self.agent.memory
        action = inp.get("action", "")
        key = inp.get("key", "")
        scope = (inp.get("scope") or "").strip().lower() or None
        if scope is not None and scope not in ("project", "global"):
            return "Error: scope must be 'project' or 'global'"
        scoped = {"scope": scope} if scope else {}
        if action == "set":
            if not key:
                return "Error: key is required for 'set'"
            data = inp.get("data")
            if data is None or not str(data).strip():
                return "Error: data is required for 'set'"
            tags = inp.get("tags")
            if isinstance(tags, str):
                tags = [t.strip() for t in tags.split(",") if t.strip()]
            confidence = inp.get("confidence")
            try:
                conf = float(confidence) if confidence is not None else None
            except (TypeError, ValueError):
                conf = None
            try:
                return mem.set(
                    key,
                    str(data),
                    summary=inp.get("summary"),
                    kind=inp.get("kind"),
                    tags=tags,
                    confidence=conf,
                    **scoped,
                )
            except ValueError as exc:
                return f"Error: {exc}"
        if action in ("delete", "pin", "unpin"):
            if not key:
                return f"Error: key is required for '{action}'"
            if action == "delete":
                return mem.delete(key, **scoped)
            return mem.pin(key, pinned=(action == "pin"), **scoped)
        if action == "consolidate":
            removed = mem.consolidate(**scoped)
            return f"Consolidated memory: merged {removed} near-duplicate entr{'y' if removed == 1 else 'ies'}."
        if action == "clear":
            return mem.clear(**scoped)
        return f"Error: Unknown action {action!r}. Use 'set', 'delete', 'pin', 'unpin', 'consolidate', or 'clear'."

    def _exec_memory_list(self, inp: dict) -> str:
        limit = inp.get("limit")
        try:
            limit = int(limit) if limit not in (None, "") else None
        except (TypeError, ValueError):
            return "Error: limit must be an integer"
        return self.agent.memory.index(
            inp.get("query") or None,
            kind=inp.get("kind") or None,
            tag=inp.get("tag") or None,
            limit=limit,
        )

    def _exec_memory_get(self, inp: dict) -> str:
        keys = inp.get("keys") or []
        if isinstance(keys, str):
            keys = [k.strip() for k in keys.split(",") if k.strip()]
        if inp.get("key"):
            keys = [inp["key"], *[k for k in keys if k != inp["key"]]]
        if not keys:
            return "Error: provide 'key' or 'keys'"
        return self.agent.memory.get_many(keys)

    def _exec_projects(self, inp: dict) -> str:
        """The fleet: list sibling ryu terminals, read one, or hand it work.

        A ryu terminal is one process per project (see :mod:`ryu_ai.projects`).
        This tool is what makes those siblings addressable from the model
        rather than only from the TUI sidebar: ``list`` shows what every other
        terminal is doing, ``status`` renders one, ``transcript`` reads one, and
        ``dispatch`` hands one prompt to one or many of them.

        Dispatch is a hand-off, not a remote control: the peer runs the prompt
        as its own turn, with its own context and its own permission gate.
        Steering input is delivered mid-turn when the peer is busy, so a
        dispatch never silently drops.

        ``list``/``status``/``transcript`` describe the fleet *now* and lose
        their knowledge when a terminal exits. The durable half is the ledger —
        ``history`` (what this project handed out and what landed), ``queue`` /
        ``pending`` (work parked for a project that was not running), and
        ``deliver`` (send everything now reachable).
        """
        from . import projects as proj

        action = str(inp.get("action") or "list").strip().lower()
        ledger = self.fleet

        if action == "list":
            report = proj.project_report()
            summary = ledger.summary()
            if not summary.startswith("Fleet ledger is empty"):
                report += "\n\n" + summary
            return report
        if action == "history":
            return ledger.summary()
        if action == "pending":
            pending_target = str(inp.get("project") or "").strip() or None
            items = ledger.pending(pending_target)
            if not items:
                return "Nothing queued."
            return "\n".join(
                f"  ⏳ {i.target} — {i.prompt}" + (f"  ({i.attempts} attempts)" if i.attempts else "")
                for i in items
            )
        if action == "deliver":
            delivered = ledger.deliver()
            if not delivered:
                return "Nothing queued to deliver."
            lines = [f"Delivered {sum(1 for r in delivered if r.get('ok'))}/{len(delivered)} queued item(s):"]
            for r in delivered:
                mark = "✓" if r.get("ok") else "✗"
                why = "" if r.get("ok") else f" — {r.get('error') or 'failed'}"
                lines.append(f"  {mark} {r.get('target')}{why}")
            return "\n".join(lines)
        if action == "mark":
            raw_index = inp.get("index")
            try:
                index = int(raw_index) if raw_index not in (None, "") else None
            except (TypeError, ValueError):
                return "Error: index must be an integer"
            mark_target = str(inp.get("project") or "").strip() or None
            if index is None and mark_target is None:
                return "Error: give 'index' (newest = 1) or 'project' to mark done"
            marked = ledger.mark_done(index, target=mark_target)
            return f"Marked {marked} dispatch(es) done." if marked else "Nothing matched to mark."

        if action == "local":
            if not hasattr(self.agent, "local_projects"):
                return "No local project registry available in this context."
            entries = self.agent.local_projects()
            if not entries:
                return "No projects open in this process."
            lines = [f"Projects open here ({len(entries)}):"]
            for entry in entries:
                mark = "▸" if entry.get("active") else " "
                extra = f"  [{entry['sessions']} session(s)]" if entry.get("sessions", 0) > 1 else ""
                lines.append(f" {mark} {entry['name']}{extra}  session {entry['session']}  {entry['path']}")
            return "\n".join(lines)
        if action == "open":
            open_target = str(inp.get("project") or "").strip()
            if not open_target:
                return "Error: 'project' (path or name) is required for open"
            if not hasattr(self.agent, "open_project"):
                return "Error: opening local projects is unavailable in this context"
            ok, detail = self.agent.open_project(open_target)
            return detail if ok else f"Error: {detail}"
        if action == "close":
            close_target = str(inp.get("project") or "").strip()
            if not close_target:
                return "Error: 'project' (path or name) is required for close"
            if not hasattr(self.agent, "close_project"):
                return "Error: closing local projects is unavailable in this context"
            ok, detail = self.agent.close_project(close_target)
            return detail if ok else f"Error: {detail}"
        if action == "drop":
            drop_target = str(inp.get("project") or "").strip()
            if not drop_target:
                return "Error: 'project' is required for drop"
            dropped = ledger.drop(drop_target)
            return f"Dropped {dropped} queued item(s) for {drop_target}." if dropped else f"Nothing queued for {drop_target}."
        if action == "task":
            task_target = str(inp.get("project") or "").strip()
            title = str(inp.get("title") or inp.get("prompt") or "").strip()
            description = str(inp.get("description") or "").strip()
            if not task_target or not title:
                return "Error: 'project' and 'title' (or 'prompt') are required for task"
            if hasattr(self.agent, "give_task"):
                ok, detail = self.agent.give_task(task_target, title, description)
                return detail if ok else f"Error: {detail}"
            target_path = Path(task_target).expanduser()
            if not target_path.is_dir():
                return f"Error: no project matching {task_target!r}"
            from .tasks import TaskManager

            tm = TaskManager(target_path.resolve())
            tid, _ = tm.create_task(title, description)
            return f"Task {tid} added to {target_path.resolve().name}: {title}"

        target = str(inp.get("project") or "").strip()
        if action in ("next", "review"):
            if not target:
                return f"Error: 'project' is required for {action}"
            pick = getattr(self.agent, "next_dispatch_prompt", None)
            if not callable(pick):
                return f"Error: '{action}' is unavailable in this context"
            path, prompt = pick(target, review=action == "review")
            if path is None:
                return f"Error: no project matching {target!r}"
            if not prompt:
                return (
                    f"{Path(path).name}: no open task, and the standing review already ran without adding "
                    "any — nothing to dispatch. Settle it, or force one with action='review'."
                )
            inp = {**inp, "prompt": prompt, "projects": [path]}
            action = "dispatch"
        if action == "dispatch":
            prompt = str(inp.get("prompt") or "").strip()
            if not prompt:
                return "Error: 'prompt' is required for dispatch"
            targets = inp.get("projects") or ([target] if target else [])
            if isinstance(targets, str):
                targets = [targets]
            if not targets:
                return "Error: give 'project' or 'projects' to dispatch to"
            local = getattr(self.agent, "dispatch_local", None)
            open_missing = bool(inp.get("open", True))
            results: list[dict[str, Any]] = []
            remote: list[str] = []
            for t in targets:
                r = None
                if callable(local):
                    try:
                        r = local(str(t), prompt, open_if_missing=False)
                    except Exception as exc:  # noqa: BLE001
                        r = {"project": str(t), "ok": False, "error": str(exc)}
                if r is None:
                    remote.append(str(t))
                else:
                    results.append(r)
            if remote:
                sent = proj.dispatch(remote, prompt, reply_to=self._reply_address())
                for t, r in zip(remote, sent, strict=False):
                    if not r.get("ok") and not r.get("skipped") and callable(local) and open_missing:
                        try:
                            opened = local(t, prompt, open_if_missing=True)
                        except Exception:  # noqa: BLE001
                            opened = None
                        if opened is not None:
                            r = opened
                    results.append(r)
            # Record every attempt, success or not: "I tried and it was
            # offline" is exactly what makes a later "did that land?"
            # answerable, and it is the one thing live probing cannot tell you
            # once the terminal has exited.
            for r in results:
                if r.get("skipped"):
                    continue
                name = str(r.get("project") or r.get("path") or "?")
                ledger.record(
                    name,
                    prompt,
                    ok=bool(r.get("ok")),
                    busy=bool(r.get("busy")),
                    error=str(r.get("error") or ""),
                )
                if inp.get("queue_on_failure") and not r.get("ok"):
                    ledger.queue(name, prompt)
            return self._render_dispatch(results)

        if action == "queue":
            prompt = str(inp.get("prompt") or "").strip()
            if not target or not prompt:
                return "Error: 'project' and 'prompt' are required for queue"
            ledger.queue(target, prompt)
            return f"Queued for {target}: {prompt}"

        if not target:
            return "Error: 'project' is required (a path, or a name from action='list')"
        if action in ("status", "transcript") and hasattr(self.agent, "local_transcript"):
            try:
                limit = max(1, int(inp.get("limit") or (6 if action == "status" else 40)))
            except (TypeError, ValueError):
                limit = 40
            local_view = self.agent.local_transcript(target, limit=limit)
            if local_view is not None:
                return local_view
        if action == "status":
            insts = [i for i in proj.discover() if i.path == target or i.name.lower() == target.lower()]
            if not insts:
                return f"No project matching {target!r}. Use action='list' to see the fleet."
            return proj.project_report(insts)
        if action == "transcript":
            try:
                limit = max(1, int(inp.get("limit") or 40))
            except (TypeError, ValueError):
                limit = 40
            reply = proj.fetch_transcript(target, limit=limit)
            if not reply.get("ok"):
                return f"Error: {reply.get('error', 'transcript unavailable')}"
            return str(reply.get("transcript") or "(empty)")
        return (
            f"Error: unknown action {action!r}. Use list, local, open, status, transcript, "
            "dispatch, task, queue, pending, drop, deliver, history, or mark."
        )

    def _reply_address(self) -> dict[str, Any] | None:
        """Where a sibling terminal should send its ``[PROJECT REPORT]``, or None."""
        sock = getattr(self.agent, "reply_socket", None)
        if not sock:
            return None
        return {"socket": str(sock), "session": self.current_session_id()}

    @staticmethod
    def _render_dispatch(results: list[dict[str, Any]]) -> str:
        if not results:
            return "Nothing dispatched."
        delivered = sum(1 for r in results if r.get("ok"))
        lines = [f"Dispatched to {delivered}/{len(results)} project(s):"]
        for r in results:
            name = r.get("project") or r.get("path") or "?"
            if r.get("ok"):
                if r.get("local"):
                    state = (
                        "queued in its inbox (mid-turn; delivered at its next tool round)"
                        if r.get("busy")
                        else "running in-process; its [PROJECT REPORT] arrives automatically — do not poll"
                    )
                else:
                    state = "queued as steering (mid-turn)" if r.get("busy") else "running"
                    if r.get("reports"):
                        state += "; its [PROJECT REPORT] arrives automatically — do not poll"
                lines.append(f"  ✓ {name} — {state}")
            elif r.get("skipped"):
                lines.append(f"  · {name} — skipped (this session)")
            else:
                lines.append(f"  ✗ {name} — {r.get('error', 'send failed')}")
        return "\n".join(lines)

    def _exec_orchestrate(self, inp: dict) -> str:
        """Dependency-ordered workflows: list, check, show, run, history.

        The model-facing half of :mod:`ryu_ai.workflow`, mirroring the
        ``/orchestrate`` slash command so the human and the model drive the same
        engine. The distinction that matters for the caller is ``check`` versus
        ``run``: ``check`` proves a workflow is shaped correctly and prints the
        exact execution order without touching a terminal or running a command,
        so a plan can be verified before anything is handed out.

        ``run`` records each dispatch step in the fleet ledger, so a hand-off
        made through a workflow is as answerable later as one made directly.
        """
        from . import workflow as wf

        action = str(inp.get("action") or "list").strip().lower()
        data_root = Path(getattr(self.config, "data_root", self.project_root / ".ryu"))
        cwd = self.project_root

        if action == "list":
            found = wf.list_workflows(data_root)
            if not found:
                return (
                    f"No workflows in {wf.workflow_dir(data_root)}.\n"
                    "Add a .yaml file there with a `steps:` list; each step is either "
                    "`command: [argv]` or `project:` + `prompt:`."
                )
            width = max(len(name) for name, _ in found)
            lines = [f"Workflows in {wf.workflow_dir(data_root)}:"]
            for name, path in found:
                try:
                    plan = wf.load_workflow(path, cwd=cwd)
                    desc = f"{len(plan)} step(s)"
                except wf.WorkflowError as exc:
                    desc = f"invalid — {exc}"
                lines.append(f"  {name:<{width}}  {desc}")
            return "\n".join(lines)

        if action == "history":
            return self.fleet.summary()

        name = str(inp.get("workflow") or "").strip()
        if not name:
            return f"Error: 'workflow' is required for action={action!r}"
        try:
            path = wf.resolve_workflow_file(data_root, name)
            plan = wf.load_workflow(path, cwd=cwd)
        except wf.WorkflowError as exc:
            return f"Error: {exc}"

        if action in ("check", "show"):
            return wf.render_plan(plan, source=path.name)

        if action == "run":
            report = wf.run_plan(plan)
            wf.record_dispatches(plan, report, self.fleet)
            return f"Workflow {path.name}:\n{report.render()}"

        return f"Error: unknown action {action!r}. Use list, check, show, run, or history."

    def _exec_update_metadata(self, inp: dict) -> str:
        """Write durable project metadata that renders into every prompt.

        Deliberately separate from ``memory``: memories are fetched on demand
        and cost nothing resident, while metadata is injected into the stable
        system body -- so it must be short and stable, and it clears the cache
        prefix whenever it changes.
        """
        action = (inp.get("action") or "set").strip().lower()
        store = getattr(self.agent, "metadata", None)
        if store is None:
            from .metadata import MetadataStore

            store = MetadataStore(self.project_root)
            self.agent.metadata = store

        if action == "list":
            return store.build_prompt_section() or "No project metadata stored."

        key = (inp.get("key") or "").strip()
        if not key:
            return "Error: 'key' is required for set/delete"

        if action == "delete":
            return store.delete(key)
        if action != "set":
            return f"Error: unknown action {action!r} (use 'set', 'list', or 'delete')"

        value = inp.get("value")
        if value is None:
            return "Error: 'value' is required for set"
        return store.set(
            key,
            str(value),
            category=inp.get("category"),
            confidence=inp.get("confidence"),
            source="agent",
        )

    def _exec_image_generate(self, inp: dict) -> str:
        """Generate image(s) through Venice/Google/OpenRouter and write them.

        The provider decision, payload shapes, and decoding live in
        :mod:`ryu_ai.images`; this method owns only the tool contract — a
        prompt in, file paths out, and ``Error:`` on anything else so the loop
        counts the failure (``core`` counts results starting with ``Error``).
        """
        from . import images as _images

        prompt = str(inp.get("prompt") or "").strip()
        if not prompt:
            return "Error: 'prompt' is required — describe the image to generate."

        raw_count = inp.get("count", 1)
        try:
            count = int(raw_count) if raw_count not in (None, "") else 1
        except (TypeError, ValueError):
            return f"Error: 'count' must be an integer, got {raw_count!r}."

        seed = inp.get("seed")
        if seed not in (None, ""):
            try:
                seed = int(seed)
            except (TypeError, ValueError):
                return f"Error: 'seed' must be an integer, got {seed!r}."
        else:
            seed = None

        timeout = inp.get("timeout")
        if timeout in (None, ""):
            timeout = _images.DEFAULT_TIMEOUT
        else:
            try:
                timeout = float(timeout)
            except (TypeError, ValueError):
                return f"Error: 'timeout' must be a number of seconds, got {timeout!r}."
            if timeout <= 0:
                timeout = _images.DEFAULT_TIMEOUT

        try:
            result = _images.generate(
                prompt,
                config=self.config,
                provider=str(inp.get("provider") or "auto"),
                model=str(inp.get("model") or ""),
                size=str(inp.get("size") or ""),
                count=count,
                negative_prompt=str(inp.get("negative_prompt") or ""),
                seed=seed,
                timeout=timeout,
            )
        except _images.ImageError as e:
            return f"Error: {e}"
        except httpx.HTTPError as e:
            return f"Error: image request to the provider failed: {e}"

        try:
            written = _images.save(
                result, path=str(inp.get("path") or ""), prompt=prompt, config=self.config
            )
        except OSError as e:
            return f"Error: generated {len(result.images)} image(s) but could not write them: {e}"

        n = len(written)
        lines = [f"Generated {n} image{'s' if n != 1 else ''} via {result.provider} ({result.model})."]
        for p in written:
            try:
                size_kb = p.stat().st_size / 1024
                lines.append(f"  {p}  ({size_kb:.0f} KB)")
            except OSError:
                lines.append(f"  {p}")
        detail = f"{result.width}x{result.height}"
        if result.cost is not None:
            detail += f", ${result.cost:.4f}"
        detail += f", {result.elapsed:.1f}s"
        lines.append(f"  {detail}")
        if result.text:
            lines.append(f"  Model said: {self.truncate_output(result.text, 300)}")
        return "\n".join(lines)
