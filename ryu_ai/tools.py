"""Tool execution engine — dispatches model tool_use calls to implementations."""

from __future__ import annotations

import json
import logging
import re as _re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .config import DANGEROUS_COMMAND_PATTERNS
from .file_overview import dir_overview, file_structure_overview
from .tasks import TaskManager

if TYPE_CHECKING:
    from .core import Ryu

log = logging.getLogger("ryu")


class ToolExecutor:
    """Executes tool calls on behalf of a Ryu agent instance."""

    def __init__(self, agent: Ryu) -> None:
        self.agent = agent
        self.task_mgr = TaskManager()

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
    def format_tool_call(self, name: str, inp: dict) -> str:
        def _trunc(s: str, n: int) -> str:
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
        for t in self.config.tools:
            if t.get("name") == name:
                return t
        return None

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
                if result == "__CLEAR_CONTEXT__":
                    results.append(f"{tool_name}: Context cleared")
                    return "__CLEAR_CONTEXT__"
                if result.startswith("__FOCUS_TASK__:"):
                    results.append(f"{tool_name}: Context focused on task")
                    return result
                if result.startswith("__COMPACT__:"):
                    results.append(f"{tool_name}: Compaction triggered")
                    return result
                if result.startswith("__FINISH__:"):
                    results.append(f"{tool_name}: Finished")
                    return result
                if result.startswith("__TASK_DONE__:"):
                    results.append(f"{tool_name}: Task complete")
                    return result
                results.append(f"{tool_name}: {result}")
                if result.startswith("Error") or "failed" in result.lower():
                    break
            return "\n".join(results)
        else:
            return f"Error: Unknown composed type '{comp_type}'"

    def _audit_log(self, tool_name: str, tool_input: dict[str, Any], result: str) -> None:
        audit_path = self.config.data_root / "audit.log"
        try:
            entry = {
                "ts": datetime.utcnow().isoformat(timespec="seconds") + "Z",
                "tool": tool_name,
                "input": tool_input,
                "result_len": len(result),
                "result_preview": result[:500] if result else "",
                "error": result.startswith("Error") if result else False,
            }
            with open(audit_path, "a") as f:
                f.write(json.dumps(entry) + "\n")
        except Exception:
            log.debug("Failed to write audit log entry", exc_info=True)

    @staticmethod
    def _append_changelog(cwd: Path, version: int, message: str) -> None:
        changelog = cwd / "CHANGELOG.md"
        ts = datetime.utcnow().strftime("%Y-%m-%d %H:%M")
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

    # ── main dispatch ─────────────────────────────────────────────────
    def exec_tool(self, tool_use: dict[str, Any]) -> str:
        name = tool_use.get("name")
        inp = tool_use.get("input", {}) or {}

        tool_def = self._get_tool_def(name)
        if tool_def and "composed" in tool_def:
            result = self._exec_composed_tool(tool_def, inp)
            self._audit_log(name, inp, result)
            return result

        try:
            if name == "task_create":
                return self._exec_task_create(inp)
            elif name == "task_list":
                return self._exec_task_list(inp)
            elif name == "task_get":
                return self._exec_task_get(inp)
            elif name == "task_update":
                return self._exec_task_update(inp)
            elif name == "task_delete":
                return self._exec_task_delete(inp)
            elif name == "task_complete":
                return self._exec_task_complete(inp)
            elif name == "task_next":
                return self._exec_task_next()
            elif name == "task_expand":
                return self._exec_task_expand(inp)
            elif name == "focus_task":
                return self._exec_focus_task(inp)
            elif name == "bash":
                return self._exec_bash(inp)
            elif name == "build":
                return self._exec_project_cmd("build", inp)
            elif name == "run":
                return self._exec_project_cmd("run", inp)
            elif name == "test":
                return self._exec_project_cmd("test", inp)
            elif name == "file_overview":
                return self._exec_file_overview(inp)
            elif name == "multi_file_read":
                return self._exec_multi_file_read(inp)
            elif name == "multi_file_edit":
                return self._exec_multi_file_edit(inp)
            elif name == "evict_file":
                return self._exec_evict_file(inp)
            elif name == "str_replace_based_edit_tool":
                return self._exec_edit_tool(inp)
            elif name == "save":
                return self._exec_save(inp)
            elif name == "context_status":
                return self.context_mgr.get_context_report(self.messages)
            elif name == "context_evict":
                return self._exec_context_evict(inp)
            elif name == "clear_context":
                self.messages = []
                return "__CLEAR_CONTEXT__"
            elif name == "get_user_input":
                return self._exec_get_user_input(inp)
            elif name == "compact":
                summary = inp.get("summary", "")
                if not summary:
                    return "Error: No summary provided"
                return f"__COMPACT__:{summary}"
            elif name == "sequence":
                return self._exec_sequence(inp)
            elif name == "upgrade":
                return self._exec_upgrade(inp)
            elif name == "update_metadata":
                return self._exec_update_metadata(inp)
            elif name == "set_system":
                return self._exec_set_system(inp)
            elif name == "finish":
                return self._exec_finish(inp)
            else:
                return f"Error: Unknown tool '{name}'"

        except subprocess.TimeoutExpired:
            result = "Error: Command timed out"
            self._audit_log(name, inp, result)
            return result
        except Exception as e:
            result = f"Error executing tool {name}: {e}"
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
        tasks_dir = tm.get_tasks_dir()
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

        # ── Bump version, commit everything, pip install ──────────────
        cwd = Path.cwd().resolve()
        repo_dir = Path(__file__).parent.parent.resolve()
        is_ryu = cwd == repo_dir or cwd.is_relative_to(repo_dir)
        version_file = cwd / "VERSION"
        commit_line = ""
        new_version = None
        try:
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
        return f"__TASK_DONE__:{summary}"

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
        return self.agent._focus_on_task(task, include_files, additional_context)

    def _exec_bash(self, inp: dict) -> str:
        cmd = inp.get("command", "")
        if not cmd:
            return "Error: No command provided"
        danger_mode = self.config.dangerous_commands
        if danger_mode != "allow":
            for pattern in DANGEROUS_COMMAND_PATTERNS:
                if _re.search(pattern, cmd):
                    warning = f"WARNING: Dangerous command detected (matched: {pattern}): {cmd}"
                    log.warning(warning)
                    if danger_mode == "block":
                        return f"Error: Command blocked by safety guardrail.\n{warning}"
                    result = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=self.config.shell_timeout)
                    out = warning + "\n" + (result.stdout or "") + (result.stderr or "")
                    if result.returncode != 0:
                        out += f"\n[Exit code: {result.returncode}]"
                    return out.strip()
        result = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=self.config.shell_timeout)
        out = (result.stdout or "") + (result.stderr or "")
        if result.returncode != 0:
            out += f"\n[Exit code: {result.returncode}]"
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
            content = fp.read_text()
            vr = f.get("view_range")
            if vr and len(vr) == 2:
                lines = content.splitlines()
                start = max(1, vr[0]) - 1
                end = min(len(lines), vr[1])
                content = "\n".join(lines[start:end])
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
    def _git_save(self, cwd: Path, version_file: Path, msg: str) -> tuple[int, str]:
        """Increment VERSION, stage all changes, and commit.

        Returns ``(version, commit_message)`` on success; raises on git failure.
        The caller is responsible for adding changelog entries and any extra
        post-commit steps (e.g. pip install).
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
        if strategy == "auto":
            self.messages, freed = self.context_mgr.evict_auto_target(self.messages, 0.55)
            if freed:
                new_tokens = self.api.count_tokens_estimate(self.messages)
                return f"Auto-evicted turns, freed ~{freed:,} tokens. Context now at {new_tokens:,} tokens."
            return "No turns eligible for eviction."
        elif strategy == "aggressive":
            self.messages, freed = self.context_mgr.evict_auto_target(self.messages, 0.40)
            if freed:
                new_tokens = self.api.count_tokens_estimate(self.messages)
                return f"Aggressively evicted turns, freed ~{freed:,} tokens. Context now at {new_tokens:,} tokens."
            return "No turns eligible for eviction."
        else:
            if not turn_ids:
                return "Error: turn_ids required for manual eviction. Use context_status to see turn IDs."
            self.messages, freed = self.context_mgr.evict_specific(self.messages, turn_ids)
            if freed:
                new_tokens = self.api.count_tokens_estimate(self.messages)
                return f"Evicted {len(turn_ids)} turn(s), freed ~{freed:,} tokens. Context now at {new_tokens:,} tokens."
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

    def _exec_sequence(self, inp: dict) -> str:
        steps = inp.get("steps", [])
        if not steps:
            return "Error: No steps provided"
        continue_on_error = inp.get("continue_on_error", False)
        results = []
        for i, step in enumerate(steps):
            tool_name = step.get("tool")
            tool_input = step.get("input", {})
            if not tool_name:
                results.append(f"Step {i + 1}: Error - no tool name")
                if not continue_on_error:
                    break
                continue
            fake_tool_use = {"name": tool_name, "input": tool_input, "id": f"seq_{i}_{int(time.time())}"}
            result = self.exec_tool(fake_tool_use)
            if result == "__CLEAR_CONTEXT__":
                results.append(f"Step {i + 1} ({tool_name}): Context cleared")
                return "__CLEAR_CONTEXT__"
            if result.startswith("__FOCUS_TASK__:"):
                results.append(f"Step {i + 1} ({tool_name}): Context focused on task")
                return result
            if result.startswith("__COMPACT__:"):
                results.append(f"Step {i + 1} ({tool_name}): Compaction triggered")
                return result
            if result.startswith("__FINISH__:"):
                results.append(f"Step {i + 1} ({tool_name}): Finished")
                return result
            if result.startswith("__TASK_DONE__:"):
                results.append(f"Step {i + 1} ({tool_name}): Task complete")
                return result
            results.append(f"Step {i + 1} ({tool_name}): {result}")
            if not continue_on_error and (result.startswith("Error") or "failed" in result.lower()):
                break
        return "\n".join(results)

    def _exec_upgrade(self, inp: dict) -> str:
        msg = inp.get("message", "")
        if not msg:
            return "Error: No message provided"
        repo_dir = Path(__file__).parent.parent.resolve()
        try:
            version, commit_msg = self._git_save(repo_dir, repo_dir / "VERSION", msg)
        except RuntimeError as e:
            return str(e)
        result = subprocess.run([sys.executable, "-m", "pip", "install", "-e", "."], cwd=repo_dir, capture_output=True, text=True, timeout=120)
        if result.returncode != 0:
            return f"Saved [{version}] but pip install failed: {result.stderr}"
        return f"Upgraded: {commit_msg}\npip install -e . successful"

    def _exec_update_metadata(self, inp: dict) -> str:
        key = inp.get("key", "")
        value = inp.get("value", "")
        if not key:
            return "Error: No key provided"
        metadata_path = Path.cwd() / ".ryu" / "metadata.json"
        metadata_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            metadata = json.loads(metadata_path.read_text()) if metadata_path.exists() else {}
        except (json.JSONDecodeError, FileNotFoundError):
            metadata = {}
        metadata[key] = value
        metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")
        return f"Metadata '{key}' updated successfully"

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

        version_file = cwd / "VERSION"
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
        return f"__FINISH__:{summary}"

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
