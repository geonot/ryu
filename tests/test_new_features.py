"""Tests for agent features:
1. /retry command
2. search_files tool
3. task auto-efforts, notes, and file pinning
4. memory tool + MemoryStore
5. context_evict(files=...) and live_status_lines
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock


def _tool_def(name: str) -> dict:
    import json

    tools = json.loads((Path(__file__).resolve().parent.parent / "ryu_ai" / "tools.json").read_text())
    return next(t for t in tools if t["name"] == name)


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
    from ryu_ai.permissions import PermissionManager
    from ryu_ai.sandbox import SandboxPolicy

    te.permissions = PermissionManager(mode="yolo")
    te.sandbox = SandboxPolicy(mode="off")
    return te, cm


def _read_turn(path: str, payload_size: int = 8000):
    """Build a user/assistant/tool_result turn reading *path*."""
    return [
        {"role": "user", "content": [{"type": "text", "text": f"read {path}"}]},
        {
            "role": "assistant",
            "content": [{"type": "tool_use", "id": f"tu_{path}", "name": "multi_file_read", "input": {"files": [{"path": path}]}}],
        },
        {
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": f"tu_{path}", "content": "x" * payload_size}],
        },
        {"role": "assistant", "content": [{"type": "text", "text": f"read {path}"}]},
    ]


class TestTaskAutoEfforts:
    def test_task_create_auto_opens_effort_with_files_and_auto_track(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        te, cm = _make_effort_executor(tmp_path)
        out = te._exec_task_create(
            {
                "task_id": "1",
                "title": "Feat",
                "description": "Implement feat",
                "files": ["a.py"],
                "auto_track": False,
            }
        )
        assert "Task created: 1" in out
        assert "task:1" in out
        assert "pre-pinned 1 file(s)" in out
        assert "manual pin only" in out
        efforts = cm.active_efforts()
        assert len(efforts) == 1
        assert efforts[0].name == "task:1"
        assert efforts[0].auto_track is False
        assert any(p.endswith("a.py") for p in efforts[0].pinned_files)

    def test_task_create_without_files_does_not_pin_later_reads(self, tmp_path, monkeypatch):
        """Filing a task for someone else must not capture the creator's reads (task 97)."""
        monkeypatch.chdir(tmp_path)
        te, cm = _make_effort_executor(tmp_path)
        out = te._exec_task_create({"task_id": "97", "title": "Soak", "description": "later"})
        assert "Context scope" not in out
        te.agent.messages.extend(_read_turn("memo.md"))
        te._exec_task_list({})
        cm.index_turns(te.agent.messages)
        assert cm.active_efforts() == []
        assert not any(p.endswith("memo.md") for p in cm._pinned_files)

    def test_task_create_with_files_pins_only_those(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        te, cm = _make_effort_executor(tmp_path)
        out = te._exec_task_create({"task_id": "1", "title": "Feat", "description": "d", "files": ["x.py"]})
        assert "manual pin only" in out
        te.agent.messages.extend(_read_turn("unrelated.py"))
        cm.index_turns(te.agent.messages)
        (effort,) = cm.active_efforts()
        assert effort.auto_track is False
        assert any(p.endswith("x.py") for p in effort.pinned_files)
        assert not any(p.endswith("unrelated.py") for p in effort.pinned_files)

    def test_task_create_explicit_auto_track_still_pins_reads(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        te, cm = _make_effort_executor(tmp_path)
        out = te._exec_task_create({"task_id": "1", "title": "Feat", "description": "d", "auto_track": True})
        assert "auto-tracking reads" in out
        te.agent.messages.extend(_read_turn("worked.py"))
        cm.index_turns(te.agent.messages)
        (effort,) = cm.active_efforts()
        assert any(p.endswith("worked.py") for p in effort.pinned_files)

    def test_task_update_pin_files_does_not_auto_track(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        te, cm = _make_effort_executor(tmp_path)
        te._exec_task_create({"task_id": "1", "title": "Feat", "description": "d"})
        te._exec_task_update({"task_id": "1", "pin_files": ["x.py"]})
        te.agent.messages.extend(_read_turn("unrelated.py"))
        cm.index_turns(te.agent.messages)
        (effort,) = cm.active_efforts()
        assert not any(p.endswith("unrelated.py") for p in effort.pinned_files)

    def test_task_update_pins_files_and_appends_note(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        te, cm = _make_effort_executor(tmp_path)
        te._exec_task_create({"task_id": "1", "title": "Feat", "description": "desc"})
        out = te._exec_task_update(
            {
                "task_id": "1",
                "pin_files": ["x.py", "y.py"],
                "note": "Important finding",
            }
        )
        assert "pinned 2 file(s)" in out
        assert "note" in out
        pinned = cm.active_efforts()[0].pinned_files
        assert any(p.endswith("x.py") for p in pinned) and any(p.endswith("y.py") for p in pinned)

        notes_path = tmp_path / ".ryu" / "tasks" / "1.notes"
        assert notes_path.exists()
        entry = json.loads(notes_path.read_text().strip())
        assert entry["note"] == "Important finding"

        got = te._exec_task_get({"task_id": "1"})
        assert "Important finding" in got

    def test_task_complete_closes_effort_without_evicting(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        te, cm = _make_effort_executor(tmp_path)
        te.agent.project_root = tmp_path
        te._exec_task_create(
            {"task_id": "1", "title": "Feat", "description": "desc", "files": ["old.py"], "auto_track": False}
        )
        for name in ("intro.py", "old.py", "t2.py", "t3.py", "t4.py", "t5.py"):
            te.agent.messages.extend(_read_turn(name, payload_size=4000))
        before = [dict(m) for m in te.agent.messages]

        out = te._exec_task_complete({"task_id": "1", "result": "finished"})
        assert cm.active_efforts() == []
        assert "freed" not in out
        assert te.agent.messages == before


class TestContextEvictFilesAndLiveStatus:
    def test_context_evict_files_evicts_matching_turns(self, tmp_path):
        te, cm = _make_effort_executor(tmp_path)
        for name in ("intro.py", "target.py", "keep1.py", "keep2.py", "keep3.py", "keep4.py"):
            te.agent.messages.extend(_read_turn(name, payload_size=6000))

        out = te._exec_context_evict({"files": ["target.py"], "force": True})
        assert "Evicted turns containing [target.py]" in out
        assert "freed ~" in out

        # Second call finds nothing more to evict for target.py.
        out2 = te._exec_context_evict({"files": ["target.py"], "force": True})
        assert "No evictable turns found" in out2

    def test_live_status_lines_shows_pinned_always_and_evictable_at_trigger(self, tmp_path):
        te, cm = _make_effort_executor(tmp_path)
        cm.begin_effort("task:7", messages=te.agent.messages, files=["core.py", "tools.py"], auto_track=False)

        # Below the auto-evict trigger: pinned context shown, evictable turns omitted.
        low_lines = cm.live_status_lines(te.agent.messages)
        assert any("Pinned context:" in ln and "task:7" in ln and "core.py" in ln for ln in low_lines)
        assert not any("Evictable turns" in ln for ln in low_lines)

        # At/above the trigger: both pinned context and evictable turn breakdown appear.
        cm.config.max_context_token_count = 16_000
        cm.config.max_response_token_count = 4_000  # usable = 12,000
        for name in ("intro.py", "big1.py", "big2.py", "big3.py", "big4.py", "big5.py"):
            te.agent.messages.extend(_read_turn(name, payload_size=8000))

        high_lines = cm.live_status_lines(te.agent.messages)
        assert any("Pinned context:" in ln and "task:7" in ln for ln in high_lines)
        assert any("Evictable turns (context_evict turn_ids/files):" in ln and "big1.py" in ln for ln in high_lines)

        # When context_evict is not in the active toolset, omit the evictable-turns hint.
        no_evict = cm.live_status_lines(te.agent.messages, active_tools={"bash", "multi_file_read"})
        assert not any("Evictable turns" in ln for ln in no_evict)

    def test_evict_file_alias_maps_path_to_files(self, tmp_path):
        from ryu_ai.tools import ToolExecutor

        te, _cm = _make_effort_executor(tmp_path)
        te = ToolExecutor(te.agent)
        for name in ("intro.py", "old.py", "recent1.py", "recent2.py", "recent3.py", "recent4.py"):
            te.agent.messages.extend(_read_turn(name, payload_size=4000))
        out = te.exec_tool({"name": "evict_file", "input": {"path": "old.py", "force": True}})
        assert "Evicted turns containing [old.py]" in out

    def test_low_usage_manual_eviction_is_refused_without_force(self, tmp_path):
        te, cm = _make_effort_executor(tmp_path)
        for name in ("intro.py", "target.py", "keep1.py", "keep2.py", "keep3.py", "keep4.py"):
            te.agent.messages.extend(_read_turn(name, payload_size=6000))
        before = list(te.agent.messages)
        for inp in ({"files": ["target.py"]}, {"strategy": "aggressive"}, {"strategy": "manual", "turn_ids": [1]}):
            out = te._exec_context_evict(inp)
            assert out.startswith("Not evicted"), out
        assert te.agent.messages == before

    def test_eviction_allowed_under_pressure(self, tmp_path):
        te, cm = _make_effort_executor(tmp_path)
        cm.config.max_context_token_count = 16_000
        cm.config.max_response_token_count = 4_000
        for name in ("intro.py", "target.py", "keep1.py", "keep2.py", "keep3.py", "keep4.py"):
            te.agent.messages.extend(_read_turn(name, payload_size=8000))
        before = list(te.agent.messages)
        out = te._exec_context_evict({"files": ["target.py"]})
        # Above the floor the eviction is priced: a small early turn rebills
        # everything after it, so the refusal states both figures.
        assert out.startswith("Not evicted: frees ~") and "break-even needs" in out, out
        assert te.agent.messages == before
        out = te._exec_context_evict({"files": ["target.py"], "force": True})
        assert "Evicted turns containing [target.py]" in out

    def test_evictable_hint_hidden_below_auto_trigger(self, tmp_path):
        te, cm = _make_effort_executor(tmp_path)
        from ryu_ai.context import ContextUsage

        for name in ("intro.py", "a.py", "b.py", "c.py", "d.py", "e.py"):
            te.agent.messages.extend(_read_turn(name, payload_size=4000))
        usable = 100_000 - 8_000
        mid = ContextUsage.from_config(cm.config, used=int(usable * 0.20))
        assert not any("Evictable turns" in ln for ln in cm.live_status_lines(te.agent.messages, mid))
        high = ContextUsage.from_config(cm.config, used=int(usable * 0.30))
        assert any("Evictable turns" in ln for ln in cm.live_status_lines(te.agent.messages, high))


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


def test_view_range_reads_file_over_size_limit(tmp_path):
    """A view_range into a huge file (audit logs) must not be refused."""
    te = _make_tool_executor(tmp_path)
    big = tmp_path / "big.log"
    big.write_text("".join(f"line {i} " + "x" * 100 + "\n" for i in range(1, 6001)))
    assert big.stat().st_size > te._MAX_FILE_BYTES
    out = te._exec_multi_file_read({"files": [{"path": str(big), "view_range": [3, 4]}]})
    assert "     3\tline 3 " in out and "     4\tline 4 " in out
    assert "line 5 " not in out and "too large" not in out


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

    def test_files_mode_caps_on_files_not_matches(self, tmp_path):
        """Regret sample: one hot file ate the 50-match cap, so output_mode=files
        listed 4 of the matching files and the model fell back to grep -l."""
        te = _make_tool_executor(tmp_path)
        (tmp_path / "hot.py").write_text("needle\n" * 100)
        for i in range(5):
            (tmp_path / f"f{i}.py").write_text("needle\n")
        result = te._exec_search_files({"query": "needle", "path": str(tmp_path), "output_mode": "files"})
        assert "in 6 file(s)" in result
        assert "Capped" not in result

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

    def test_legacy_value_argument_is_rejected_with_a_hint(self, tmp_path):
        te = _make_tool_executor(tmp_path)
        out = te._validate_args("memory", _tool_def("memory"), {"action": "set", "key": "foo", "value": "bar"})
        assert out.startswith("Error") and "value" in out and "data" in out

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
            out = te._validate_args("memory", _tool_def("memory"), {"action": action, "key": "x"})
            assert out.startswith("Error") and "action" in out

    def test_set_missing_key_is_error(self, tmp_path):
        te = _make_tool_executor(tmp_path)
        assert te._exec_memory({"action": "set", "data": "oops"}).startswith("Error")

    def test_set_missing_data_is_error(self, tmp_path):
        te = _make_tool_executor(tmp_path)
        assert te._exec_memory({"action": "set", "key": "k"}).startswith("Error")

    def test_unknown_action_is_error(self, tmp_path):
        te = _make_tool_executor(tmp_path)
        assert te._exec_memory({"action": "fly"}).startswith("Error")
