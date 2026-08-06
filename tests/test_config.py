"""Unit tests for ryu_ai.config: Package, presets, command resolution, layering."""

from __future__ import annotations

import textwrap
from pathlib import Path

import pytest

from ryu_ai.config import (
    ANTHROPIC_AWS_PRICING,
    BACKEND_NAMES,
    BEDROCK_PRICING,
    Config,
    Package,
)


# ── Package ───────────────────────────────────────────────────────────────
def test_package_from_dict_partial():
    pkg = Package.from_dict("fast", {"backend": "bedrock", "model": "haiku"})
    assert pkg.name == "fast"
    assert pkg.backend == "bedrock"
    assert pkg.model == "haiku"
    assert pkg.provider is None  # omitted fields stay None


def test_package_from_dict_coerces_max_tokens():
    pkg = Package.from_dict("p", {"max_tokens": "4096"})
    assert pkg.max_tokens == 4096


def test_package_summary_nonempty():
    pkg = Package.from_dict("p", {"backend": "bedrock", "model": "opus"})
    s = pkg.summary()
    assert "backend=bedrock" in s and "model=opus" in s


def test_package_summary_empty():
    assert Package.from_dict("p", {}).summary() == "(empty)"


# ── effective commands / presets ──────────────────────────────────────────
def test_effective_commands_from_preset():
    cfg = Config()
    cfg.project_type = "rust"
    cmds = cfg.get_effective_commands()
    assert cmds["build"] == "cargo build"
    assert cmds["test"] == "cargo test"


def test_effective_commands_explicit_override_preset():
    cfg = Config()
    cfg.project_type = "python"
    cfg.test_command = "pytest -x"
    cmds = cfg.get_effective_commands()
    assert cmds["test"] == "pytest -x"  # explicit beats preset "pytest"


def test_effective_commands_unknown_type_is_empty():
    cfg = Config()
    cfg.project_type = "brainfuck"
    cmds = cfg.get_effective_commands()
    assert cmds == {"build": "", "run": "", "test": ""}


# ── pricing / registry sanity ─────────────────────────────────────────────
def test_backend_names_present():
    for name in ("openrouter", "bedrock", "google", "anthropic-aws"):
        assert name in BACKEND_NAMES


def test_pricing_tables_have_required_keys():
    for table in (ANTHROPIC_AWS_PRICING, BEDROCK_PRICING):
        for model, rates in table.items():
            assert {"input", "output"} <= set(rates), model
            assert rates["output"] >= rates["input"], model  # output always >= input


# ── config layering (project overrides user) ──────────────────────────────
def _write_yaml(path: Path, body: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(body))


def test_load_raises_when_user_config_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "nohome")
    with pytest.raises(FileNotFoundError):
        Config.load(project_config_path=tmp_path / "absent.yml")


def test_load_user_config(tmp_path, monkeypatch):
    home = tmp_path / "home"
    _write_yaml(home / ".ryu" / "config.yml", """
        backend: google
        model: gemini-pro
        max_tokens: 1234
    """)
    monkeypatch.setattr(Path, "home", lambda: home)
    cfg = Config.load(project_config_path=tmp_path / "absent.yml")
    assert cfg.backend == "google"
    assert cfg.model == "gemini-pro"
    assert cfg.max_tokens == 1234


def test_load_project_overrides_user(tmp_path, monkeypatch):
    home = tmp_path / "home"
    _write_yaml(home / ".ryu" / "config.yml", """
        backend: google
        model: gemini-pro
    """)
    proj = tmp_path / "proj" / ".ryu" / "config.yml"
    _write_yaml(proj, """
        model: bedrock-sonnet
        project_type: rust
    """)
    monkeypatch.setattr(Path, "home", lambda: home)
    cfg = Config.load(project_config_path=proj)
    assert cfg.backend == "google"          # inherited from user
    assert cfg.model == "bedrock-sonnet"    # overridden by project
    assert cfg.project_type == "rust"


def test_defaults_are_claude_code_fable():
    # Policy: default rides the Claude Pro/Max subscription (claude-code
    # backend) on the Mythos-class Fable model — subscription-flat-rate, so
    # the expensive model is safe as the default.
    cfg = Config()
    assert cfg.backend == "claude-code"
    assert cfg.model == "claude-fable-5"


def test_builtin_opus_package_seeded(tmp_path, monkeypatch):
    home = tmp_path / "home"
    _write_yaml(home / ".ryu" / "config.yml", "max_tokens: 100\n")
    monkeypatch.setattr(Path, "home", lambda: home)
    cfg = Config.load(project_config_path=tmp_path / "absent.yml")
    assert "opus" in cfg.packages
    pkg = cfg.packages["opus"]
    assert pkg.backend == "anthropic-aws"
    assert pkg.model == "claude-opus-4-8"


def test_user_package_overrides_builtin(tmp_path, monkeypatch):
    home = tmp_path / "home"
    _write_yaml(home / ".ryu" / "config.yml", """
        packages:
          opus:
            backend: bedrock
            model: haiku
    """)
    monkeypatch.setattr(Path, "home", lambda: home)
    cfg = Config.load(project_config_path=tmp_path / "absent.yml")
    assert cfg.packages["opus"].model == "haiku"  # user wins over builtin


def test_load_packages_merge(tmp_path, monkeypatch):
    home = tmp_path / "home"
    _write_yaml(home / ".ryu" / "config.yml", """
        packages:
          fast:
            backend: bedrock
            model: haiku
    """)
    proj = tmp_path / "proj" / ".ryu" / "config.yml"
    _write_yaml(proj, """
        packages:
          prime:
            backend: bedrock
            model: opus
    """)
    monkeypatch.setattr(Path, "home", lambda: home)
    cfg = Config.load(project_config_path=proj)
    assert "fast" in cfg.packages and "prime" in cfg.packages
    assert cfg.packages["fast"].model == "haiku"
    assert cfg.packages["prime"].model == "opus"
