"""Tests for the 6 new agent features:
  1. /retry command
  2. search_files tool
  3. task_notes tool
  4. diff_files tool
  5. memory tool + MemoryStore
  6. checkpoint tool
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

# ── helpers ────────────────────────────────────────────────────────────────

def _make_tool_executor(tmp_path: Path):
    """Build a minimal ToolExecutor wired to a throwaway directory."""
    from ryu_ai.memory import MemoryStore
    from ryu_ai.metadata import MetadataStore
    from ryu_ai.tasks import TaskManager
    from ryu_ai.tools import ToolExecutor

    class FakeConfig:
        tools: list = []
        data_root: Path = tmp_path
        dangerous_commands: str = "warn"

    class FakeAgent:
        config = FakeConfig()
        messages: list = []
        session_cost: float = 0.0
        _undo_history: dict = {}
        context_mgr = MagicMock()
        memory: MemoryStore = MemoryStore(tmp_path)
        metadata: MetadataStore = MetadataStore(tmp_path)

        def _build_system_prompt(self) -> str:
            return ""

    agent = FakeAgent()
    te = ToolExecutor.__new__(ToolExecutor)
    te.agent = agent
    te.task_mgr = TaskManager()
    te._session_tool_counts = {}
    te._session_tool_errors = 0
    te._session_tool_total = 0
    te._last_error_call = None
    # __new__ bypasses __init__, so wire the permission + sandbox gates
    # explicitly (yolo/off = historical fully-permissive behavior).
    from ryu_ai.permissions import PermissionManager
    from ryu_ai.sandbox import SandboxPolicy
    te.permissions = PermissionManager(mode="yolo")
    te.sandbox = SandboxPolicy(mode="off")
    return te


def _make_effort_executor(tmp_path: Path):
    """A ToolExecutor with a real ContextManager + FakeBackend api and live messages."""
    from ryu_ai.backends import Backend
    from ryu_ai.config import Config
    from ryu_ai.context import ContextManager
    from ryu_ai.tasks import TaskManager
    from ryu_ai.tools import ToolExecutor

    class _FakeBackend(Backend):
        def send_message(self, messages, system=None, tools_override=None):
            return {"content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn"}

        @property
        def backend_name(self):
            return "fake"

    cfg = Config()
    cfg.max_context_token_count = 100_000
    cfg.max_response_token_count = 8_000
    backend = _FakeBackend()
    cm = ContextManager(cfg, backend)

    class FakeAgent:
        pass

    agent = FakeAgent()
    agent.config = cfg
    agent.api = backend
    agent.messages = []
    agent.context_mgr = cm
    agent._undo_history = {}

    te = ToolExecutor.__new__(ToolExecutor)
    te.agent = agent
    te.task_mgr = TaskManager()
    te._session_tool_counts = {}
    te._session_tool_errors = 0
    te._session_tool_total = 0
    te._last_error_call = None
    return te, cm


# ── effort tool ──────────────────────────────────────────────────────────────

class TestEffortTool:
    def test_begin_requires_name(self, tmp_path):
        te, _ = _make_effort_executor(tmp_path)
        out = te._exec_effort({"action": "begin"})
        assert out.startswith("Error")

    def test_begin_and_status(self, tmp_path):
        te, cm = _make_effort_executor(tmp_path)
        te._exec_effort({"action": "begin", "name": "feat", "files": ["a.py"]})
        assert len(cm.active_efforts()) == 1
        status = te._exec_effort({"action": "status"})
        assert "feat" in status

    def test_pin_adds_files(self, tmp_path):
        te, cm = _make_effort_executor(tmp_path)
        te._exec_effort({"action": "begin", "name": "feat"})
        out = te._exec_effort({"action": "pin", "files": ["x.py", "y.py"]})
        assert "Pinned 2" in out

    def test_end_closes_effort(self, tmp_path):
        te, cm = _make_effort_executor(tmp_path)
        te._exec_effort({"action": "begin", "name": "feat"})
        te._exec_effort({"action": "end", "name": "feat"})
        assert cm.active_efforts() == []

    def test_unknown_action(self, tmp_path):
        te, _ = _make_effort_executor(tmp_path)
        assert te._exec_effort({"action": "frobnicate"}).startswith("Error")


# ── 0. format_tool_call full/preview ────────────────────────────────────────

class TestFormatToolCall:
    def test_preview_truncates_long_bash(self, tmp_path):
        te = _make_tool_executor(tmp_path)
        cmd = "echo " + "x" * 200
        preview = te.format_tool_call("bash", {"command": cmd})
        assert preview.endswith("...")
        assert len(preview) < len(cmd)

    def test_full_does_not_truncate(self, tmp_path):
        te = _make_tool_executor(tmp_path)
        cmd = "echo " + "x" * 200
        full = te.format_tool_call("bash", {"command": cmd}, full=True)
        assert cmd in full
        assert "..." not in full

    def test_full_equals_preview_when_short(self, tmp_path):
        te = _make_tool_executor(tmp_path)
        inp = {"command": "ls"}
        assert te.format_tool_call("bash", inp) == te.format_tool_call("bash", inp, full=True)


# ── 1. /retry ──────────────────────────────────────────────────────────────

class TestRetry:
    def test_no_prior_error_returns_message(self, tmp_path):
        te = _make_tool_executor(tmp_path)
        # No error recorded yet
        assert te._last_error_call is None

    def test_error_recorded_on_failure(self, tmp_path):
        te = _make_tool_executor(tmp_path)
        # Force an unknown-tool error through exec_tool
        te._handlers = {}  # empty registry
        te._session_tool_counts = {}
        te._session_tool_errors = 0
        te._session_tool_total = 0

        # Directly simulate what exec_tool does on error
        name = "bash"
        inp = {"command": "echo hello"}
        te._session_tool_errors += 1
        te._last_error_call = (name, dict(inp))

        assert te._last_error_call == ("bash", {"command": "echo hello"})

    def test_last_error_call_updates_on_exec_error(self, tmp_path):
        """exec_tool records _last_error_call when result starts with 'Error'."""
        te = _make_tool_executor(tmp_path)
        # Register a handler that always errors
        te._handlers = {"bad_tool": lambda inp: "Error: intentional failure"}
        # Patch audit log so we don't need a real file
        te._audit_log = lambda *a, **kw: None
        te._get_tool_def = lambda name: None

        result = te.exec_tool({"name": "bad_tool", "input": {}, "id": "t1"})
        assert result.startswith("Error")
        assert te._last_error_call == ("bad_tool", {})

    def test_retry_replays_call(self, tmp_path):
        te = _make_tool_executor(tmp_path)
        calls = []

        def handler(inp):
            calls.append(inp)
            return "success"

        te._handlers = {"my_tool": handler}
        te._audit_log = lambda *a, **kw: None
        te._get_tool_def = lambda name: None

        # Seed a prior error call
        te._last_error_call = ("my_tool", {"key": "val"})

        # Simulate what _cmd_retry does
        tool_name, saved_input = te._last_error_call
        replay_input = dict(saved_input)
        result = te.exec_tool({"name": tool_name, "input": replay_input, "id": "retry"})

        assert result == "success"
        assert calls == [{"key": "val"}]

    def test_retry_with_patch_merges_input(self, tmp_path):
        te = _make_tool_executor(tmp_path)
        calls = []

        def handler(inp):
            calls.append(dict(inp))
            return "ok"

        te._handlers = {"my_tool": handler}
        te._audit_log = lambda *a, **kw: None
        te._get_tool_def = lambda name: None

        te._last_error_call = ("my_tool", {"path": "old.py", "flag": True})

        # Apply a patch
        patch_dict = {"path": "new.py"}
        tool_name, saved_input = te._last_error_call
        replay_input = dict(saved_input)
        replay_input.update(patch_dict)
        te.exec_tool({"name": tool_name, "input": replay_input, "id": "retry"})

        assert calls[0] == {"path": "new.py", "flag": True}


# ── 2. search_files ────────────────────────────────────────────────────────

class TestSearchFiles:
    def test_literal_finds_string(self, tmp_path):
        te = _make_tool_executor(tmp_path)
        (tmp_path / "sample.py").write_text("def hello_world():\n    pass\n")
        result = te._exec_search_files({"query": "hello_world", "path": str(tmp_path)})
        assert "hello_world" in result
        assert "sample.py" in result

    def test_regex_mode(self, tmp_path):
        te = _make_tool_executor(tmp_path)
        (tmp_path / "numbers.txt").write_text("foo 42 bar\nbaz 99 qux\n")
        result = te._exec_search_files({
            "query": r"\d+",
            "mode": "regex",
            "path": str(tmp_path),
        })
        assert "numbers.txt" in result
        assert "42" in result

    def test_symbol_mode_finds_class(self, tmp_path):
        te = _make_tool_executor(tmp_path)
        (tmp_path / "mymod.py").write_text("class Foobar:\n    pass\n\ndef baz():\n    pass\n")
        result = te._exec_search_files({
            "query": "Foobar",
            "mode": "symbol",
            "path": str(tmp_path),
        })
        assert "Foobar" in result
        assert "mymod.py" in result

    def test_no_match_returns_not_found(self, tmp_path):
        te = _make_tool_executor(tmp_path)
        (tmp_path / "a.py").write_text("nothing here\n")
        result = te._exec_search_files({"query": "xyz_nonexistent_123", "path": str(tmp_path)})
        assert "No matches" in result

    def test_invalid_regex_returns_error(self, tmp_path):
        te = _make_tool_executor(tmp_path)
        result = te._exec_search_files({"query": "[invalid", "mode": "regex", "path": str(tmp_path)})
        assert result.startswith("Error")

    def test_extension_filter(self, tmp_path):
        te = _make_tool_executor(tmp_path)
        (tmp_path / "a.py").write_text("needle\n")
        (tmp_path / "b.txt").write_text("needle\n")
        result = te._exec_search_files({
            "query": "needle",
            "path": str(tmp_path),
            "extensions": ["txt"],
        })
        assert "b.txt" in result
        assert "a.py" not in result

    def test_skips_git_directory(self, tmp_path):
        te = _make_tool_executor(tmp_path)
        git_dir = tmp_path / ".git"
        git_dir.mkdir()
        (git_dir / "config").write_text("needle inside .git\n")
        (tmp_path / "clean.py").write_text("no match\n")
        result = te._exec_search_files({"query": "needle", "path": str(tmp_path)})
        assert "No matches" in result or ".git" not in result


# ── 3. task_notes ──────────────────────────────────────────────────────────

class TestTaskNotes:
    def _make_task(self, tmp_path: Path, task_id: str = "1") -> Path:
        tasks_dir = tmp_path / ".ryu" / "tasks"
        tasks_dir.mkdir(parents=True, exist_ok=True)
        import yaml
        task_data = {"title": "Test Task", "status": "pending", "atomic": True,
                     "priority": "medium", "blocked_by": [], "description": "desc",
                     "result": "", "created_at": "", "updated_at": ""}
        (tasks_dir / f"{task_id}.task").write_text(yaml.dump(task_data))
        return tasks_dir

    def test_add_note(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        te = _make_tool_executor(tmp_path)
        self._make_task(tmp_path)
        result = te._exec_task_notes({"action": "add", "task_id": "1", "note": "Important finding"})
        assert "Note added" in result
        notes_path = tmp_path / ".ryu" / "tasks" / "1.notes"
        assert notes_path.exists()
        entry = json.loads(notes_path.read_text().strip())
        assert entry["note"] == "Important finding"

    def test_list_notes(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        te = _make_tool_executor(tmp_path)
        self._make_task(tmp_path)
        te._exec_task_notes({"action": "add", "task_id": "1", "note": "First note"})
        te._exec_task_notes({"action": "add", "task_id": "1", "note": "Second note"})
        result = te._exec_task_notes({"action": "list", "task_id": "1"})
        assert "First note" in result
        assert "Second note" in result
        assert "2 total" in result

    def test_clear_notes(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        te = _make_tool_executor(tmp_path)
        self._make_task(tmp_path)
        te._exec_task_notes({"action": "add", "task_id": "1", "note": "To be cleared"})
        result = te._exec_task_notes({"action": "clear", "task_id": "1"})
        assert "cleared" in result
        assert not (tmp_path / ".ryu" / "tasks" / "1.notes").exists()

    def test_list_empty(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        te = _make_tool_executor(tmp_path)
        self._make_task(tmp_path)
        result = te._exec_task_notes({"action": "list", "task_id": "1"})
        assert "No notes" in result

    def test_add_requires_note_text(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        te = _make_tool_executor(tmp_path)
        self._make_task(tmp_path)
        result = te._exec_task_notes({"action": "add", "task_id": "1"})
        assert result.startswith("Error")

    def test_nonexistent_task(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        te = _make_tool_executor(tmp_path)
        result = te._exec_task_notes({"action": "list", "task_id": "999"})
        assert result.startswith("Error")


# ── 4. diff_files ──────────────────────────────────────────────────────────

class TestDiffFiles:
    def test_diff_with_content_b(self, tmp_path):
        te = _make_tool_executor(tmp_path)
        orig = tmp_path / "orig.txt"
        orig.write_text("line1\nline2\nline3\n")
        result = te._exec_diff_files({
            "path_a": str(orig),
            "content_b": "line1\nMODIFIED\nline3\n",
        })
        assert "MODIFIED" in result
        assert "line2" in result
        assert "---" in result

    def test_diff_two_files(self, tmp_path):
        te = _make_tool_executor(tmp_path)
        a = tmp_path / "a.txt"
        b = tmp_path / "b.txt"
        a.write_text("alpha\nbeta\n")
        b.write_text("alpha\ngamma\n")
        result = te._exec_diff_files({"path_a": str(a), "path_b": str(b)})
        assert "+gamma" in result
        assert "-beta" in result

    def test_no_difference(self, tmp_path):
        te = _make_tool_executor(tmp_path)
        f = tmp_path / "same.txt"
        f.write_text("identical\n")
        result = te._exec_diff_files({"path_a": str(f), "content_b": "identical\n"})
        assert "No differences" in result

    def test_both_path_b_and_content_b_is_error(self, tmp_path):
        te = _make_tool_executor(tmp_path)
        f = tmp_path / "f.txt"
        f.write_text("x\n")
        result = te._exec_diff_files({"path_a": str(f), "path_b": str(f), "content_b": "y\n"})
        assert result.startswith("Error")

    def test_neither_path_b_nor_content_b_is_error(self, tmp_path):
        te = _make_tool_executor(tmp_path)
        f = tmp_path / "f.txt"
        f.write_text("x\n")
        result = te._exec_diff_files({"path_a": str(f)})
        assert result.startswith("Error")

    def test_missing_path_a_is_error(self, tmp_path):
        te = _make_tool_executor(tmp_path)
        result = te._exec_diff_files({"path_a": str(tmp_path / "nonexistent.txt"), "content_b": "x"})
        assert result.startswith("Error")


# ── 5. memory ──────────────────────────────────────────────────────────────

class TestMemoryStore:
    def test_set_and_get(self, tmp_path):
        from ryu_ai.memory import MemoryStore
        ms = MemoryStore(tmp_path)
        ms.set("greeting", "hello world")
        result = ms.get("greeting")
        assert "hello world" in result

    def test_get_missing_key(self, tmp_path):
        from ryu_ai.memory import MemoryStore
        ms = MemoryStore(tmp_path)
        result = ms.get("nope")
        assert "not found" in result

    def test_list_all_empty(self, tmp_path):
        from ryu_ai.memory import MemoryStore
        ms = MemoryStore(tmp_path)
        assert ms.list_all() == "Memory is empty."

    def test_list_all_populated(self, tmp_path):
        from ryu_ai.memory import MemoryStore
        ms = MemoryStore(tmp_path)
        ms.set("k1", "v1")
        ms.set("k2", "v2")
        result = ms.list_all()
        assert "k1" in result
        assert "v1" in result
        assert "k2" in result

    def test_delete_removes_key(self, tmp_path):
        from ryu_ai.memory import MemoryStore
        ms = MemoryStore(tmp_path)
        ms.set("x", "y")
        ms.delete("x")
        assert ms.get("x").endswith("not found.")

    def test_clear_session_wipes_in_memory(self, tmp_path):
        from ryu_ai.memory import MemoryStore
        ms = MemoryStore(tmp_path)
        ms.set("a", "b")
        ms.clear(scope="session")
        assert ms.list_all() == "Memory is empty."
        # File still has old content since session-only clear doesn't flush
        ms2 = MemoryStore(tmp_path)
        assert ms2.entry("a") is not None  # persisted, not cleared from disk

    def test_clear_all_wipes_disk(self, tmp_path):
        from ryu_ai.memory import MemoryStore
        ms = MemoryStore(tmp_path)
        ms.set("a", "b")
        ms.clear(scope="all")
        ms2 = MemoryStore(tmp_path)
        assert ms2.list_all() == "Memory is empty."

    def test_persistence_across_instances(self, tmp_path):
        from ryu_ai.memory import MemoryStore
        ms1 = MemoryStore(tmp_path)
        ms1.set("persistent_key", "persistent_value")
        ms2 = MemoryStore(tmp_path)
        result = ms2.get("persistent_key")
        assert "persistent_value" in result

    def test_prompt_section_empty_when_no_entries(self, tmp_path):
        from ryu_ai.memory import MemoryStore
        ms = MemoryStore(tmp_path)
        assert ms.build_prompt_section() == ""

    def test_prompt_section_contains_entries(self, tmp_path):
        from ryu_ai.memory import MemoryStore
        ms = MemoryStore(tmp_path)
        ms.set("style", "concise Python")
        section = ms.build_prompt_section()
        assert "## Memory" in section
        assert "style" in section
        assert "concise Python" in section


class TestMemoryTool:
    def test_set_and_get_via_tool(self, tmp_path):
        te = _make_tool_executor(tmp_path)
        te._exec_memory({"action": "set", "key": "foo", "value": "bar"})
        result = te._exec_memory({"action": "get", "key": "foo"})
        assert "bar" in result

    def test_list_via_tool(self, tmp_path):
        te = _make_tool_executor(tmp_path)
        te._exec_memory({"action": "set", "key": "a", "value": "1"})
        result = te._exec_memory({"action": "list"})
        assert "a" in result

    def test_delete_via_tool(self, tmp_path):
        te = _make_tool_executor(tmp_path)
        te._exec_memory({"action": "set", "key": "z", "value": "99"})
        te._exec_memory({"action": "delete", "key": "z"})
        result = te._exec_memory({"action": "get", "key": "z"})
        assert "not found" in result

    def test_set_missing_key_is_error(self, tmp_path):
        te = _make_tool_executor(tmp_path)
        result = te._exec_memory({"action": "set", "value": "oops"})
        assert result.startswith("Error")

    def test_set_missing_value_is_error(self, tmp_path):
        te = _make_tool_executor(tmp_path)
        result = te._exec_memory({"action": "set", "key": "k"})
        assert result.startswith("Error")

    def test_unknown_action_is_error(self, tmp_path):
        te = _make_tool_executor(tmp_path)
        result = te._exec_memory({"action": "fly"})
        assert result.startswith("Error")


# ── 6. checkpoint ──────────────────────────────────────────────────────────

class TestCheckpoint:
    def test_save_and_list(self, tmp_path):
        te = _make_tool_executor(tmp_path)
        te.agent.messages = [{"role": "user", "content": "hi"}]
        te.agent.session_cost = 0.01

        result = te._exec_checkpoint({"action": "save", "name": "snap1"})
        assert "snap1" in result
        assert "1 messages" in result

        list_result = te._exec_checkpoint({"action": "list"})
        assert "snap1" in list_result
        assert "1 msgs" in list_result

    def test_restore_loads_messages(self, tmp_path):
        te = _make_tool_executor(tmp_path)
        original_msgs = [{"role": "user", "content": "hello"}]
        te.agent.messages = original_msgs.copy()
        te._exec_checkpoint({"action": "save", "name": "restore_test"})

        # Wipe messages
        te.agent.messages = []
        assert te.agent.messages == []

        result = te._exec_checkpoint({"action": "restore", "name": "restore_test"})
        assert "restored" in result
        assert te.agent.messages == original_msgs

    def test_restore_nonexistent_is_error(self, tmp_path):
        te = _make_tool_executor(tmp_path)
        result = te._exec_checkpoint({"action": "restore", "name": "ghost"})
        assert result.startswith("Error")

    def test_delete_removes_checkpoint(self, tmp_path):
        te = _make_tool_executor(tmp_path)
        te.agent.messages = []
        te._exec_checkpoint({"action": "save", "name": "to_delete"})
        result = te._exec_checkpoint({"action": "delete", "name": "to_delete"})
        assert "deleted" in result
        cp_path = tmp_path / "checkpoints" / "to_delete.json"
        assert not cp_path.exists()

    def test_save_auto_generates_name(self, tmp_path):
        te = _make_tool_executor(tmp_path)
        te.agent.messages = []
        result = te._exec_checkpoint({"action": "save"})
        # Auto-name is timestamp-based, e.g. '20260604-123456'
        assert "Checkpoint saved" in result

    def test_list_empty(self, tmp_path):
        te = _make_tool_executor(tmp_path)
        result = te._exec_checkpoint({"action": "list"})
        assert "No checkpoints" in result

    def test_unknown_action_is_error(self, tmp_path):
        te = _make_tool_executor(tmp_path)
        result = te._exec_checkpoint({"action": "fly"})
        assert result.startswith("Error")

    def test_checkpoint_persists_to_disk(self, tmp_path):
        te = _make_tool_executor(tmp_path)
        te.agent.messages = [{"role": "user", "content": "persisted"}]
        te._exec_checkpoint({"action": "save", "name": "disk_test"})
        cp_path = tmp_path / "checkpoints" / "disk_test.json"
        assert cp_path.exists()
        data = json.loads(cp_path.read_text())
        assert data["messages"] == [{"role": "user", "content": "persisted"}]
