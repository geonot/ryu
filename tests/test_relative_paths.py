"""File tools resolve relative paths against the session project root, not the process cwd."""

from types import SimpleNamespace

import pytest

from ryu_ai.tools import ToolExecutor


@pytest.fixture
def split_dirs(tmp_path, monkeypatch):
    proj = tmp_path / "proj"
    home = tmp_path / "home"
    (proj / "pkg").mkdir(parents=True)
    home.mkdir()
    (proj / "pkg" / "mod.py").write_text("def needle():\n    return 1\n")
    monkeypatch.chdir(home)
    agent = SimpleNamespace(
        config=SimpleNamespace(tools=[], data_root=tmp_path / ".ryu", plugin_handlers={}, read_dedup=False),
        api=None,
        messages=[],
        context_mgr=None,
        _undo_history={},
        project_root=proj,
    )
    return ToolExecutor(agent), proj, home


def test_edit_create_lands_in_project_not_cwd(split_dirs):
    te, proj, home = split_dirs
    out = te._exec_multi_file_edit({"edits": [{"path": "bench/run.sh", "file_text": "echo hi\n"}]})
    assert "CREATED" in out
    assert (proj / "bench" / "run.sh").read_text() == "echo hi\n"
    assert not (home / "bench").exists()


def test_edit_replace_relative(split_dirs):
    te, proj, _ = split_dirs
    out = te._exec_multi_file_edit({"edits": [{"path": "pkg/mod.py", "old_str": "return 1", "new_str": "return 2"}]})
    assert "Error" not in out
    assert "return 2" in (proj / "pkg" / "mod.py").read_text()


def test_read_overview_search_relative(split_dirs):
    te, _, _ = split_dirs
    assert "def needle" in te._exec_multi_file_read({"files": [{"path": "pkg/mod.py"}]})
    assert "needle" in te._exec_file_overview({"path": "pkg/mod.py"})
    assert "does not exist" not in te._exec_file_overview({"path": "pkg"})
    assert "needle" in te._exec_search_files({"query": "needle", "path": "pkg"})
    assert "needle" in te._exec_search_files({"query": "needle"})


def test_absolute_paths_unchanged(split_dirs):
    te, proj, home = split_dirs
    target = home / "abs.txt"
    te._exec_multi_file_edit({"edits": [{"path": str(target), "file_text": "x"}]})
    assert target.read_text() == "x"
    assert not (proj / "abs.txt").exists()


def test_missing_path_refused(split_dirs):
    te, _, _ = split_dirs
    assert "no path provided" in te._exec_multi_file_edit({"edits": [{"old_str": "a", "new_str": "b"}]})
    assert "no path provided" in te._exec_multi_file_read({"files": [{}]})
