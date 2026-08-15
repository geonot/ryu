"""Tool set selection: membership, resolution, config wiring, TUI defaults."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ryu_ai import toolsets
from ryu_ai.config import Config

TOOLS = json.loads((Path(__file__).parent.parent / "ryu_ai" / "tools.json").read_text())
ALL_NAMES = {t["name"] for t in TOOLS}


def _names(sel):
    return {t["name"] for t in sel}


# ── membership ────────────────────────────────────────────────────────────────

def test_every_builtin_set_references_real_tools():
    """A set naming a tool that does not exist is a typo that must not ship."""
    for name in ("min", "coding", "orchestrator"):
        members = toolsets._resolve_named(name, ALL_NAMES, {})
        assert members <= ALL_NAMES, f"{name} references unknown: {members - ALL_NAMES}"


def test_sets_are_ordered_by_capability():
    assert toolsets.MINIMAL < toolsets.CODING
    # ORCHESTRATOR is deliberately NOT a superset of CODING: a coordinator
    # reads/plans/delegates and does not do direct multi-file editing.
    assert "multi_file_edit" not in toolsets.ORCHESTRATOR
    assert "agent_dispatch" in toolsets.ORCHESTRATOR


def test_minimal_is_selected_by_session_breadth_not_call_volume():
    """`save` (15th by calls, 7th by breadth) must be in; the audit's core
    finding is that call-volume ranking is the wrong selector."""
    assert "save" in toolsets.MINIMAL
    assert "file_overview" in toolsets.MINIMAL
    # A core set that cannot commit or inspect structure is not a core set.
    assert {"bash", "str_replace_based_edit_tool", "multi_file_edit"} <= toolsets.MINIMAL


def test_minimal_is_actually_small():
    assert len(toolsets.MINIMAL) <= 10


# ── resolution ────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("alias,expected", [
    ("minimal", "min"), ("core", "min"), ("MIN", "min"),
    ("all", "max"), ("full", "max"), ("read-only", "readonly"),
    ("default", "coding"), ("leader", "orchestrator"),
])
def test_aliases_resolve(alias, expected):
    assert toolsets.canonical(alias) == expected


def test_max_returns_everything():
    sel, warns = toolsets.resolve("max", TOOLS)
    assert _names(sel) == ALL_NAMES
    assert not warns


def test_readonly_is_derived_from_permission_capabilities():
    """Not a hardcoded list — it must track TOOL_CAPABILITIES."""
    from ryu_ai.permissions import TOOL_CAPABILITIES

    sel, _ = toolsets.resolve("readonly", TOOLS)
    for name in _names(sel):
        if name == "str_replace_based_edit_tool":
            continue  # admitted for its `view` command
        assert TOOL_CAPABILITIES.get(name) == "read", name
    assert "multi_file_edit" not in _names(sel)


def test_readonly_never_gets_a_shell():
    """`bash` is capability `exec`; injecting it via FLOOR would make the
    read-only set a lie."""
    sel, _ = toolsets.resolve("readonly", TOOLS)
    assert "bash" not in _names(sel)


def test_bash_survives_every_actionable_set():
    """FLOOR guarantee: any set meant to *do* work keeps an escape hatch."""
    for name in toolsets.known_sets():
        if name in toolsets.NO_FLOOR:
            continue
        sel, _ = toolsets.resolve(name, TOOLS)
        assert "bash" in _names(sel), f"{name} filtered out bash"


def test_floor_cannot_mask_an_empty_custom_set():
    """A set of pure typos must fall back loudly, not resolve to just bash."""
    sel, warns = toolsets.resolve("t", TOOLS, {"t": ["nope", "alsonope"]})
    assert _names(sel) == ALL_NAMES
    assert any("zero tools" in w for w in warns)


def test_unknown_set_falls_back_to_full_registry_loudly():
    sel, warns = toolsets.resolve("nonsense", TOOLS)
    assert _names(sel) == ALL_NAMES
    assert warns and "unknown tool_set" in warns[0]


def test_never_returns_empty_toolset():
    sel, warns = toolsets.resolve("empty", TOOLS, {"empty": []})
    assert _names(sel) == ALL_NAMES
    assert any("zero tools" in w for w in warns)


def test_set_referencing_removed_tool_warns_but_works():
    sel, warns = toolsets.resolve("t", TOOLS, {"t": ["bash", "ghost_tool"]})
    assert _names(sel) == {"bash"}
    assert any("ghost_tool" in w for w in warns)


def test_plugin_tools_are_always_protected():
    tools = TOOLS + [{"name": "my_plugin", "description": "x", "input_schema": {}}]
    sel, _ = toolsets.resolve("min", tools, protected={"my_plugin"})
    assert "my_plugin" in _names(sel)


# ── custom sets ───────────────────────────────────────────────────────────────

def test_custom_set_as_list():
    sel, _ = toolsets.resolve("tiny", TOOLS, {"tiny": ["bash", "multi_file_read"]})
    assert _names(sel) == {"bash", "multi_file_read"}


def test_custom_set_extends_add_remove():
    custom = {"mine": {"extends": "min", "add": ["drive_start"], "remove": ["search_files"]}}
    sel, _ = toolsets.resolve("mine", TOOLS, custom)
    names = _names(sel)
    assert "drive_start" in names
    assert "search_files" not in names
    assert "bash" in names


def test_custom_set_cycle_does_not_hang():
    custom = {"a": {"extends": "b"}, "b": {"extends": "a", "add": ["bash"]}}
    sel, _ = toolsets.resolve("a", TOOLS, custom)
    assert "bash" in _names(sel)


# ── config wiring ─────────────────────────────────────────────────────────────

def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def test_config_defaults_to_max(tmp_path, monkeypatch):
    _write(tmp_path / "home" / ".ryu" / "config.yml", "log_level: ERROR\n")
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "home")
    cfg = Config.load(project_config_path=tmp_path / "absent.yml")
    assert cfg.tool_set == "max"
    assert len(cfg.tools) == len(cfg.all_tools) == len(TOOLS)


def test_config_applies_tool_set_from_yaml(tmp_path, monkeypatch):
    _write(tmp_path / "home" / ".ryu" / "config.yml", "tool_set: min\nlog_level: ERROR\n")
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "home")
    cfg = Config.load(project_config_path=tmp_path / "absent.yml")
    assert len(cfg.tools) == len(toolsets.MINIMAL)
    # all_tools keeps the full registry so the choice is reversible.
    assert len(cfg.all_tools) == len(TOOLS)


def test_switching_sets_is_reversible(tmp_path, monkeypatch):
    _write(tmp_path / "home" / ".ryu" / "config.yml", "tool_set: min\nlog_level: ERROR\n")
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "home")
    cfg = Config.load(project_config_path=tmp_path / "absent.yml")
    cfg.apply_tool_set("max")
    assert len(cfg.tools) == len(TOOLS)
    cfg.apply_tool_set("min")
    assert len(cfg.tools) == len(toolsets.MINIMAL)


def test_custom_tool_sets_from_yaml(tmp_path, monkeypatch):
    _write(
        tmp_path / "home" / ".ryu" / "config.yml",
        "tool_set: tiny\nlog_level: ERROR\ntool_sets:\n  tiny: [bash, memory]\n",
    )
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "home")
    cfg = Config.load(project_config_path=tmp_path / "absent.yml")
    assert {t["name"] for t in cfg.tools} == {"bash", "memory"}


def test_is_field_default_distinguishes_set_from_unset():
    cfg = Config()
    assert cfg.is_field_default("model")
    cfg.model = "something-else"
    assert not cfg.is_field_default("model")


# ── TUI defaults ──────────────────────────────────────────────────────────────

def test_tui_default_model_is_opus():
    import tui as tui_mod

    assert tui_mod.RyuTUI.TUI_DEFAULT_MODEL == "opus"


def test_tui_default_applies_only_to_untouched_config():
    """An explicit model in config.yml must beat the TUI's preset."""
    import tui as tui_mod

    app = object.__new__(tui_mod.RyuTUI)
    app._tui_settings = {}

    fresh = Config()
    tui_mod.RyuTUI._apply_tui_config_defaults(app, fresh)
    assert fresh.model == "opus"

    explicit = Config()
    explicit.model = "glm-4.6"
    tui_mod.RyuTUI._apply_tui_config_defaults(app, explicit)
    assert explicit.model == "glm-4.6"


def test_tui_settings_model_beats_tui_default():
    import tui as tui_mod

    app = object.__new__(tui_mod.RyuTUI)
    app._tui_settings = {"model": "sonnet"}
    cfg = Config()
    tui_mod.RyuTUI._apply_tui_config_defaults(app, cfg)
    assert cfg.model == "sonnet"


def test_tui_settings_toolset_is_applied():
    import tui as tui_mod

    app = object.__new__(tui_mod.RyuTUI)
    app._tui_settings = {"tool_set": "min"}
    cfg = Config()
    cfg.tools = list(TOOLS)
    tui_mod.RyuTUI._apply_tui_config_defaults(app, cfg)
    assert len(cfg.tools) == len(toolsets.MINIMAL)


def test_every_toolset_choice_in_settings_is_resolvable():
    """Guards the picker against drifting from the registry."""
    import tui as tui_mod

    for key in tui_mod._TOOLSET_CHOICES:
        if not key:
            continue
        assert toolsets._resolve_named(key, ALL_NAMES, {}) is not None, key
