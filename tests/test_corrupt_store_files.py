"""Corrupt config/memory files fail loudly and are never rewritten (task 66)."""

from __future__ import annotations

import json

import pytest

from ryu_ai.config import Config, ConfigFileError
from ryu_ai.memory import MemoryStore


@pytest.mark.parametrize("entries", [[{"k": "v"}], "a string", 7, None])
def test_memory_with_non_dict_entries_is_moved_aside_not_mangled(tmp_path, entries):
    live = tmp_path / "memory.json"
    original = json.dumps({"version": 3, "entries": entries}).encode()
    live.write_bytes(original)
    ms = MemoryStore(tmp_path)
    assert ms.entry("version") is None and ms.entry("entries") is None
    backups = list(tmp_path.glob("memory.corrupt-*.json"))
    assert len(backups) == 1 and backups[0].read_bytes() == original
    assert not live.exists()
    ms.set("fresh", "after corruption")
    on_disk = json.loads(live.read_text())
    assert list(on_disk["entries"]) == ["fresh"]
    assert backups[0].read_bytes() == original


def test_sibling_flush_after_corruption_does_not_merge_junk(tmp_path):
    ms = MemoryStore(tmp_path)
    live = tmp_path / "memory.json"
    original = b'{"version": 3, "entries": [{"k": "v"}]}'
    live.write_bytes(original)
    ms.set("mine", "x")
    assert list(json.loads(live.read_text())["entries"]) == ["mine"]
    assert [b.read_bytes() for b in tmp_path.glob("memory.corrupt-*.json")] == [original]


def _home(tmp_path, monkeypatch, user_yaml: str):
    home = tmp_path / "home"
    (home / ".ryu").mkdir(parents=True)
    (home / ".ryu" / "config.yml").write_text(user_yaml)
    monkeypatch.setenv("HOME", str(home))
    project = tmp_path / "proj"
    (project / ".ryu").mkdir(parents=True)
    monkeypatch.chdir(project)
    return home / ".ryu" / "config.yml", project / ".ryu" / "config.yml"


@pytest.mark.parametrize("text,kind", [("- a\n- b\n", "list"), ("just words\n", "str"), ("42\n", "int"), ("[]\n", "list")])
@pytest.mark.parametrize("which", ["user", "project"])
def test_config_that_is_not_a_mapping_fails_loudly_and_is_untouched(tmp_path, monkeypatch, text, kind, which):
    user, project = _home(tmp_path, monkeypatch, "backend: venice\n" if which == "project" else text)
    target = user if which == "user" else project
    if which == "project":
        project.write_text(text)
    before = target.read_bytes()
    with pytest.raises(ConfigFileError) as exc:
        Config.load(project)
    msg = str(exc.value)
    assert str(target) in msg and f"YAML {kind}" in msg and "expected a mapping" in msg
    assert target.read_bytes() == before


def test_empty_config_file_is_still_an_empty_config(tmp_path, monkeypatch):
    user, project = _home(tmp_path, monkeypatch, "")
    project.write_text("# only a comment\n")
    assert isinstance(Config.load(project), Config)


def test_tui_shows_the_config_error_instead_of_a_traceback(tmp_path, monkeypatch):
    import tui

    _, project = _home(tmp_path, monkeypatch, "backend: venice\n")
    project.write_text("- a\n- b\n")
    before = project.read_bytes()
    app = tui.RyuTUI(boot_root=project.parent.parent)
    assert app.ryu is None
    assert app._startup_error is not None
    assert str(project) in app._startup_error and "expected a mapping" in app._startup_error
    assert project.read_bytes() == before
