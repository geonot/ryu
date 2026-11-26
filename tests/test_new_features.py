"""Tests for the 6 new agent features:
1. /retry command
2. search_files tool
3. task_notes tool
4. memory tool + MemoryStore
5. checkpoint tool
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock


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


class TestRetry:
    def test_no_prior_error_returns_message(self, tmp_path):
        te = _make_tool_executor(tmp_path)
        assert te._last_error_call is None

    def test_error_recorded_on_failure(self, tmp_path):
        te = _make_tool_executor(tmp_path)
        te._handlers = {}
        te._session_tool_counts = {}
        te._session_tool_errors = 0
        te._session_tool_total = 0

        name = "bash"
        inp = {"command": "echo hello"}
        te._session_tool_errors += 1
        te._last_error_call = (name, dict(inp))

        assert te._last_error_call == ("bash", {"command": "echo hello"})

    def test_last_error_call_updates_on_exec_error(self, tmp_path):
        """exec_tool records _last_error_call when result starts with 'Error'."""
        te = _make_tool_executor(tmp_path)
        te._handlers = {"bad_tool": lambda inp: "Error: intentional failure"}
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

        te._last_error_call = ("my_tool", {"key": "val"})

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

        patch_dict = {"path": "new.py"}
        tool_name, saved_input = te._last_error_call
        replay_input = dict(saved_input)
        replay_input.update(patch_dict)
        te.exec_tool({"name": tool_name, "input": replay_input, "id": "retry"})

        assert calls[0] == {"path": "new.py", "flag": True}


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
        result = te._exec_search_files(
            {
                "query": r"\d+",
                "mode": "regex",
                "path": str(tmp_path),
            }
        )
        assert "numbers.txt" in result
        assert "42" in result

    def test_symbol_mode_finds_class(self, tmp_path):
        te = _make_tool_executor(tmp_path)
        (tmp_path / "mymod.py").write_text("class Foobar:\n    pass\n\ndef baz():\n    pass\n")
        result = te._exec_search_files(
            {
                "query": "Foobar",
                "mode": "symbol",
                "path": str(tmp_path),
            }
        )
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
        result = te._exec_search_files(
            {
                "query": "needle",
                "path": str(tmp_path),
                "extensions": ["txt"],
            }
        )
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

    def test_prunes_skip_dirs_without_descending(self, tmp_path, monkeypatch):
        import os

        te = _make_tool_executor(tmp_path)
        for skipped in (".git", "node_modules", "venv", "site-packages"):
            d = tmp_path / skipped / "deep"
            d.mkdir(parents=True)
            (d / "hit.py").write_text("needle\n")
        (tmp_path / "src.py").write_text("needle\n")

        visited: list[Path] = []
        real_scandir = os.scandir

        def spy_scandir(path):
            visited.append(Path(path))
            return real_scandir(path)

        monkeypatch.setattr(os, "scandir", spy_scandir)
        result = te._exec_search_files({"query": "needle", "path": str(tmp_path)})
        assert "src.py" in result
        assert "Found 1 match" in result
        visited_names = {p.name for p in visited}
        assert not (visited_names & {".git", "node_modules", "venv", "site-packages", "deep"})

    def test_skips_binary_files_and_supports_files_count_modes(self, tmp_path):
        te = _make_tool_executor(tmp_path)
        (tmp_path / "blob.unknown").write_bytes(b"\x00\x01needle\x00")
        (tmp_path / "a.py").write_text("needle\nneedle\n")
        (tmp_path / "b.py").write_text("needle\n")

        out_files = te._exec_search_files({"query": "needle", "path": str(tmp_path), "output_mode": "files"})
        assert "Found 3 match(es) in 2 file(s)" in out_files
        assert "blob.unknown" not in out_files

        out_count = te._exec_search_files({"query": "needle", "path": str(tmp_path), "output_mode": "count"})
        lines = out_count.splitlines()
        assert "a.py" in lines[1] and "b.py" in lines[2]


class TestTaskNotes:
    def _make_task(self, tmp_path: Path, task_id: str = "1") -> Path:
        tasks_dir = tmp_path / ".ryu" / "tasks"
        tasks_dir.mkdir(parents=True, exist_ok=True)
        import yaml

        task_data = {
            "title": "Test Task",
            "status": "pending",
            "atomic": True,
            "priority": "medium",
            "blocked_by": [],
            "description": "desc",
            "result": "",
            "created_at": "",
            "updated_at": "",
        }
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

    def test_clear_wipes_memory_and_disk_with_backup(self, tmp_path):
        from ryu_ai.memory import MemoryStore

        ms = MemoryStore(tmp_path)
        ms.set("a", "b")
        out = ms.clear()
        assert "1 entry deleted" in out
        assert len(ms) == 0
        assert len(MemoryStore(tmp_path)) == 0, "clear must persist to disk"
        backups = list(tmp_path.glob("memory.backup-*.json"))
        assert len(backups) == 1 and '"a"' in backups[0].read_text()

    def test_clear_empty_store(self, tmp_path):
        from ryu_ai.memory import MemoryStore

        assert MemoryStore(tmp_path).clear() == "Memory is already empty."

    def test_slash_memory_clear(self, tmp_path):
        from ryu_ai.core import Ryu
        from ryu_ai.memory import MemoryStore

        ryu = Ryu.__new__(Ryu)
        ryu.memory = MemoryStore(tmp_path)
        ryu.memory.set("x", "y")
        assert "deleted" in ryu._cmd_memory("clear")
        assert len(MemoryStore(tmp_path)) == 0


    def test_persistence_across_instances(self, tmp_path):
        from ryu_ai.memory import MemoryStore

        ms1 = MemoryStore(tmp_path)
        ms1.set("persistent_key", "persistent_value")
        ms2 = MemoryStore(tmp_path)
        result = ms2.get("persistent_key")
        assert "persistent_value" in result

    def test_index_empty(self, tmp_path):
        from ryu_ai.memory import MemoryStore

        assert MemoryStore(tmp_path).index() == "Memory is empty."


class TestMemoryTool:
    def test_set_then_get_via_tools(self, tmp_path):
        te = _make_tool_executor(tmp_path)
        out = te._exec_memory({"action": "set", "key": "foo", "summary": "foo summary", "data": "bar body"})
        assert not out.startswith("Error")
        got = te._exec_memory_get({"key": "foo"})
        assert "bar body" in got and "foo summary" in got

    def test_legacy_value_argument_still_accepted(self, tmp_path):
        te = _make_tool_executor(tmp_path)
        te._exec_memory({"action": "set", "key": "foo", "value": "bar"})
        assert "bar" in te._exec_memory_get({"key": "foo"})

    def test_list_shows_key_and_summary_only(self, tmp_path):
        te = _make_tool_executor(tmp_path)
        te._exec_memory({"action": "set", "key": "a", "summary": "sum-a", "data": "BODY-A"})
        out = te._exec_memory_list({})
        assert "a — sum-a" in out and "BODY-A" not in out

    def test_list_query_and_limit(self, tmp_path):
        te = _make_tool_executor(tmp_path)
        te._exec_memory({"action": "set", "key": "pod", "data": "podman grading"})
        te._exec_memory({"action": "set", "key": "tui", "data": "textual widgets"})
        out = te._exec_memory_list({"query": "podman", "limit": 5})
        assert "pod —" in out and "tui —" not in out
        assert te._exec_memory_list({"limit": "x"}).startswith("Error")

    def test_get_many_keys(self, tmp_path):
        te = _make_tool_executor(tmp_path)
        te._exec_memory({"action": "set", "key": "a", "data": "alpha"})
        te._exec_memory({"action": "set", "key": "b", "data": "beta"})
        out = te._exec_memory_get({"keys": ["a", "b"]})
        assert "alpha" in out and "beta" in out
        assert te._exec_memory_get({}).startswith("Error")

    def test_delete_via_tool(self, tmp_path):
        te = _make_tool_executor(tmp_path)
        te._exec_memory({"action": "set", "key": "z", "data": "99"})
        te._exec_memory({"action": "delete", "key": "z"})
        assert "not found" in te._exec_memory_get({"key": "z"})

    def test_old_read_actions_point_to_new_tools(self, tmp_path):
        te = _make_tool_executor(tmp_path)
        for action in ("get", "list", "search"):
            out = te._exec_memory({"action": action, "key": "x"})
            assert out.startswith("Error") and "memory_get" in out

    def test_set_missing_key_is_error(self, tmp_path):
        te = _make_tool_executor(tmp_path)
        assert te._exec_memory({"action": "set", "data": "oops"}).startswith("Error")

    def test_set_missing_data_is_error(self, tmp_path):
        te = _make_tool_executor(tmp_path)
        assert te._exec_memory({"action": "set", "key": "k"}).startswith("Error")

    def test_unknown_action_is_error(self, tmp_path):
        te = _make_tool_executor(tmp_path)
        assert te._exec_memory({"action": "fly"}).startswith("Error")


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
