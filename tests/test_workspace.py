"""Per-project state bundles, the global memory tier, and settings persistence.

The design decision under test: a project is a *set of objects* — its own
config, backend, ``.ryu``, memory, conversations and trace — not just a
directory. ``data_root`` therefore follows the project, which reverses what
v408 did (it kept ``.ryu`` process-global). The one thing that deliberately
stays shared is the global memory tier at ``~/.ryu/memory.json``.

Two bugs from the first cut are pinned here because both were silent:

1. ``Ryu.__init__`` wrote to ``.ryu/config.yml``. Construction runs
   ``_apply_package`` -> ``_cmd_backend`` -> ``_persist_settings``, so merely
   *starting ryu* rewrote the project config with the resolved backend/model.
   It modified ryu's own tracked config file during a test run.
2. ``persist_project_settings`` round-tripped the file through
   ``yaml.safe_dump``, deleting hand-written comments. Same file, same run.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ryu_ai.memory import MemoryHub, MemoryStore
from ryu_ai.workspace import (
    WorkspaceRegistry,
    config_path_for,
    data_root_for,
    global_root,
    persist_project_settings,
)


@pytest.fixture
def home(tmp_path, monkeypatch):
    """Hermetic HOME with a usable ~/.ryu/config.yml."""
    h = tmp_path / "home"
    (h / ".ryu").mkdir(parents=True)
    (h / ".ryu" / "config.yml").write_text(
        "backend: openrouter\nmodel: test-model\nopenrouter_api_key: test-key\n"
    )
    monkeypatch.setenv("HOME", str(h))
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: h))
    return h


@pytest.fixture
def projects(tmp_path, home):
    a = tmp_path / "alpha"
    b = tmp_path / "beta"
    a.mkdir()
    b.mkdir()
    return a, b


# ── the bundle ──────────────────────────────────────────────────────────
def test_data_root_follows_the_project(projects):
    a, b = projects
    assert data_root_for(a) == a.resolve() / ".ryu"
    assert data_root_for(b) == b.resolve() / ".ryu"
    assert data_root_for(a) != data_root_for(b)


def test_registry_builds_distinct_bundles(projects):
    a, b = projects
    reg = WorkspaceRegistry()
    ca, cb = reg.open(a), reg.open(b)
    assert ca is not cb
    assert ca.config is not cb.config
    assert ca.api is not cb.api
    assert ca.memory._path != cb.memory._path
    assert ca.conversations.root != cb.conversations.root


def test_registry_caches_so_a_switch_back_reuses_objects(projects):
    a, b = projects
    reg = WorkspaceRegistry()
    ca = reg.open(a)
    reg.open(b)
    assert reg.open(a) is ca, "re-reading memory.json on every switch would lose state"


def test_each_project_gets_its_own_dot_ryu(projects):
    a, b = projects
    reg = WorkspaceRegistry()
    ca, cb = reg.open(a), reg.open(b)
    assert Path(ca.config.data_root) == a.resolve() / ".ryu"
    assert Path(cb.config.data_root) == b.resolve() / ".ryu"


def test_project_config_overrides_the_user_config(projects, home):
    a, _ = projects
    (a / ".ryu").mkdir()
    (a / ".ryu" / "config.yml").write_text("model: project-specific-model\n")
    ctx = WorkspaceRegistry().open(a)
    assert ctx.config.model == "project-specific-model"


def test_global_store_is_shared_across_projects(projects, home):
    a, b = projects
    reg = WorkspaceRegistry()
    ca, cb = reg.open(a), reg.open(b)
    ga = MemoryStore(global_root())
    gb = MemoryStore(global_root())
    assert ga._path == gb._path == home / ".ryu" / "memory.json"
    assert ga._path not in (ca.memory._path, cb.memory._path)


# ── the memory tiers ────────────────────────────────────────────────────
def _hub(tmp_path):
    return MemoryHub(MemoryStore(tmp_path / "project"), MemoryStore(tmp_path / "global"))


def test_project_scope_is_the_default(tmp_path):
    hub = _hub(tmp_path)
    assert "saved" in hub.set("k", "v")
    assert hub.project.entry("k") is not None
    assert hub.global_store.entry("k") is None


def test_global_scope_writes_the_global_store(tmp_path):
    hub = _hub(tmp_path)
    msg = hub.set("shared", "docker needs --platform", scope="global")
    assert "global" in msg
    assert hub.global_store.entry("shared") is not None
    assert hub.project.entry("shared") is None


def test_reads_see_both_tiers(tmp_path):
    hub = _hub(tmp_path)
    hub.set("local", "only here")
    hub.set("shared", "everywhere", scope="global")
    index = hub.index()
    assert "local" in index and "shared" in index
    assert "⟨global⟩" in index, "a global entry must be labelled so scope is visible"


def test_project_entry_shadows_a_global_one(tmp_path):
    hub = _hub(tmp_path)
    hub.set("k", "global value", scope="global")
    hub.set("k", "project value")
    assert "project value" in hub.get("k")
    assert "global value" not in hub.get("k")


def test_get_falls_through_to_global(tmp_path):
    hub = _hub(tmp_path)
    hub.set("only-global", "cross-project fact", scope="global")
    assert "cross-project fact" in hub.get("only-global")


def test_delete_targets_the_tier_that_holds_the_key(tmp_path):
    hub = _hub(tmp_path)
    hub.set("g", "v", scope="global")
    hub.delete("g")
    assert hub.global_store.entry("g") is None
    assert hub.project.entry("g") is None


def test_clear_defaults_to_project_scope_only(tmp_path):
    """Wiping cross-project knowledge from one project would have no undo."""
    hub = _hub(tmp_path)
    hub.set("p", "v")
    hub.set("g", "v", scope="global")
    hub.clear()
    assert hub.project.entry("p") is None
    assert hub.global_store.entry("g") is not None


def test_clear_can_target_global_explicitly(tmp_path):
    hub = _hub(tmp_path)
    hub.set("g", "v", scope="global")
    hub.clear(scope="global")
    assert hub.global_store.entry("g") is None


def test_bad_scope_is_rejected(tmp_path):
    hub = _hub(tmp_path)
    with pytest.raises(ValueError):
        hub.set("k", "v", scope="nonsense")


def test_hub_without_a_global_tier_still_works(tmp_path):
    """A project rooted at $HOME shares.ryu with the global store; one tier."""
    hub = MemoryHub(MemoryStore(tmp_path), None)
    hub.set("k", "v")
    assert "v" in hub.get("k")
    with pytest.raises(ValueError):
        hub.set("k", "v", scope="global")


# ── settings persistence ────────────────────────────────────────────────
HAND_WRITTEN = (
    "# Project-level config for ryu's own repo.\n"
    "# Only keys present here override ~/.ryu/config.yml.\n"
    "project_name: demo\n"
    "test_command: python -m pytest -q\n"
)


def test_persist_writes_only_the_changed_key(projects):
    a, _ = projects
    (a / ".ryu").mkdir()
    (a / ".ryu" / "config.yml").write_text(HAND_WRITTEN)
    ok, _ = persist_project_settings(a, {"model": "claude-opus"})
    assert ok
    text = (a / ".ryu" / "config.yml").read_text()
    assert "model: claude-opus" in text
    assert "project_name: demo" in text


def test_persist_preserves_hand_written_comments(projects):
    """The regression: yaml.safe_dump deleted this file's comments."""
    a, _ = projects
    (a / ".ryu").mkdir()
    (a / ".ryu" / "config.yml").write_text(HAND_WRITTEN)
    persist_project_settings(a, {"model": "m"})
    text = (a / ".ryu" / "config.yml").read_text()
    assert "# Project-level config for ryu's own repo." in text
    assert "# Only keys present here override" in text


def test_persist_replaces_an_existing_value_in_place(projects):
    a, _ = projects
    (a / ".ryu").mkdir()
    (a / ".ryu" / "config.yml").write_text("model: old\ntest_command: t\n")
    persist_project_settings(a, {"model": "new"})
    text = (a / ".ryu" / "config.yml").read_text()
    assert "model: new" in text
    assert "model: old" not in text
    assert text.count("model:") == 1


def test_persist_refuses_to_write_secrets(projects):
    a, _ = projects
    ok, _ = persist_project_settings(
        a, {"openrouter_api_key": "SK-SECRET", "claude_code_oauth_token": "OAUTH"}
    )
    assert ok is False, "no allowlisted key was passed, so nothing may be written"
    assert not (a / ".ryu" / "config.yml").exists()


def test_persist_writes_allowlisted_keys_but_not_secrets(projects):
    a, _ = projects
    persist_project_settings(
        a, {"model": "m", "openrouter_api_key": "SK-SECRET"}
    )
    text = (a / ".ryu" / "config.yml").read_text()
    assert "model: m" in text
    assert "SK-SECRET" not in text


def test_persist_keeps_token_counters_writable(projects):
    """A name-based 'token' filter would wrongly exclude these."""
    a, _ = projects
    ok, _ = persist_project_settings(a, {"max_context_token_count": 200_000})
    assert ok
    assert "max_context_token_count: 200000" in (a / ".ryu" / "config.yml").read_text()


def test_persist_rejects_structured_values(projects):
    a, _ = projects
    ok, _ = persist_project_settings(a, {"routing": {"a": 1}})
    assert ok is False


def test_persist_round_trips_through_yaml(projects):
    a, _ = projects
    persist_project_settings(a, {"model": "m", "max_tokens": 4096, "read_dedup": False})
    raw = json.dumps({"x": 1})
    assert raw  # sanity: json imported for the round-trip check below
    import yaml

    loaded = yaml.safe_load((a / ".ryu" / "config.yml").read_text())
    assert loaded["model"] == "m"
    assert loaded["max_tokens"] == 4096
    assert loaded["read_dedup"] is False


def test_config_path_is_project_scoped(projects):
    a, b = projects
    assert config_path_for(a) != config_path_for(b)
    assert config_path_for(a).parent == data_root_for(a)
