"""Tests for templated agents (ryu_ai.agent_templates).

Built-ins are a pure in-module table; the overlay layers read
``~/.ryu/agent_templates`` (user) and ``<project_root>/.ryu/agent_templates``
(project).  Tests point both at tmp dirs — the user layer via a monkeypatched
``Path.home`` — so nothing on the real machine leaks in.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from ryu_ai.agent_templates import (
    BUILTIN_TEMPLATES,
    format_template_table,
    get_template,
    load_templates,
)


@pytest.fixture(autouse=True)
def _isolated_user_dir(tmp_path, monkeypatch):
    """Redirect ~ so a developer's real ~/.ryu/agent_templates can't leak in."""
    fake_home = tmp_path / "home"
    fake_home.mkdir()
    monkeypatch.setattr(Path, "home", staticmethod(lambda: fake_home))
    return fake_home


def _write_template(root: Path, name: str, body: str) -> Path:
    d = root / ".ryu" / "agent_templates"
    d.mkdir(parents=True, exist_ok=True)
    f = d / f"{name}.yml"
    f.write_text(body)
    return f


# ── built-ins ─────────────────────────────────────────────────────────────


def test_ten_builtins_present(tmp_path):
    templates = load_templates(project_root=tmp_path)
    builtin = {n for n, t in templates.items() if t.source == "built-in"}
    assert len(builtin) == 10
    assert "code-reviewer" in builtin
    assert "coordinator" in builtin
    # Everything advertised in the module table survives the overlay pass.
    assert builtin == set(BUILTIN_TEMPLATES)


def test_coordinator_is_the_only_leader_tier_builtin():
    leaders = [t.name for t in BUILTIN_TEMPLATES.values() if t.leader]
    assert leaders == ["coordinator"]
    assert BUILTIN_TEMPLATES["code-reviewer"].leader is False


def test_builtins_have_prompt_and_description():
    for t in BUILTIN_TEMPLATES.values():
        assert t.system_prompt.strip(), t.name
        assert t.description.strip(), t.name
        assert t.source == "built-in"


# ── lookup ────────────────────────────────────────────────────────────────


def test_get_template_is_case_insensitive(tmp_path):
    lower = get_template("code-reviewer", project_root=tmp_path)
    upper = get_template("CODE-REVIEWER", project_root=tmp_path)
    mixed = get_template("  Code-Reviewer  ", project_root=tmp_path)  # + strip
    assert lower is not None
    assert upper == lower
    assert mixed == lower


def test_get_template_unknown_returns_none(tmp_path):
    assert get_template("no-such-template", project_root=tmp_path) is None
    assert get_template("", project_root=tmp_path) is None


# ── overlay resolution ────────────────────────────────────────────────────


def test_project_yaml_overrides_builtin(tmp_path):
    _write_template(
        tmp_path,
        "code-reviewer",
        "description: our stricter reviewer\n"
        "system_prompt: |\n"
        "  CUSTOM PROJECT REVIEW RULES\n",
    )
    t = get_template("code-reviewer", project_root=tmp_path)
    assert t is not None
    assert t.source == "project"
    assert t.system_prompt == "CUSTOM PROJECT REVIEW RULES"
    assert t.description == "our stricter reviewer"
    # Built-ins not shadowed by a file are untouched.
    assert get_template("test-writer", project_root=tmp_path).source == "built-in"


def test_user_yaml_overrides_builtin(_isolated_user_dir, tmp_path):
    _write_template(
        _isolated_user_dir,
        "code-reviewer",
        "system_prompt: USER-LEVEL PROMPT\n",
    )
    t = get_template("code-reviewer", project_root=tmp_path)
    assert t.source == "user"
    assert t.system_prompt == "USER-LEVEL PROMPT"


def test_project_layer_beats_user_layer(_isolated_user_dir, tmp_path):
    _write_template(_isolated_user_dir, "code-reviewer", "system_prompt: USER\n")
    _write_template(tmp_path, "code-reviewer", "system_prompt: PROJECT\n")
    t = get_template("code-reviewer", project_root=tmp_path)
    assert t.source == "project"
    assert t.system_prompt == "PROJECT"


def test_yaml_can_add_new_leader_template(tmp_path):
    _write_template(
        tmp_path,
        "release-captain",
        "description: runs the release train\n"
        "leader: true\n"
        "system_prompt: You captain releases.\n",
    )
    t = get_template("release-captain", project_root=tmp_path)
    assert t is not None and t.leader is True and t.source == "project"


def test_yaml_without_system_prompt_is_skipped(tmp_path):
    _write_template(tmp_path, "code-reviewer", "description: prompt missing\n")
    t = get_template("code-reviewer", project_root=tmp_path)
    # Falls back to the built-in — a broken file must not delete a template.
    assert t.source == "built-in"


# ── listing ───────────────────────────────────────────────────────────────


def test_format_template_table_lists_names(tmp_path):
    out = format_template_table(project_root=tmp_path)
    for name in BUILTIN_TEMPLATES:
        assert name in out
    assert "leader" in out  # coordinator's tier column
    assert "agent_create" in out  # usage footer


def test_format_template_table_includes_overlay(tmp_path):
    _write_template(tmp_path, "house-style", "system_prompt: enforce style\n")
    out = format_template_table(project_root=tmp_path)
    assert "house-style" in out
    assert "project" in out
