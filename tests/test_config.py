"""Unit tests for ryu_ai.config: Package, presets, command resolution, layering."""

from __future__ import annotations

import textwrap
from pathlib import Path

import pytest

from ryu_ai.config import (
    ANTHROPIC_AWS_PRICING,
    BACKEND_NAMES,
    Config,
    Package,
)


def test_package_from_dict_partial():
    pkg = Package.from_dict("fast", {"backend": "openai", "model": "haiku"})
    assert pkg.name == "fast"
    assert pkg.backend == "openai"
    assert pkg.model == "haiku"
    assert pkg.auth is None


def test_package_from_dict_coerces_max_tokens():
    pkg = Package.from_dict("p", {"max_tokens": "4096"})
    assert pkg.max_tokens == 4096


def test_package_summary_nonempty():
    pkg = Package.from_dict("p", {"backend": "bedrock", "model": "opus"})
    s = pkg.summary()
    assert "backend=bedrock" in s and "model=opus" in s


def test_package_summary_empty():
    assert Package.from_dict("p", {}).summary() == "(empty)"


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
    assert cmds["test"] == "pytest -x"


def test_effective_commands_unknown_type_is_empty():
    cfg = Config()
    cfg.project_type = "brainfuck"
    cmds = cfg.get_effective_commands()
    assert set(cmds) >= {"build", "run", "test", "lint"}
    assert all(v == "" for v in cmds.values())


def test_backend_names_present():
    """The six supported backends. Bedrock/compat/anthropic-aws are gone: the
    first was removed, the other two were not endpoints."""
    assert BACKEND_NAMES == ["openai", "google", "openrouter", "venice", "anthropic", "codex"]
    for gone in ("bedrock", "compat", "anthropic-aws", "claude-code"):
        assert gone not in BACKEND_NAMES


def test_pricing_tables_have_required_keys():
    for table in (ANTHROPIC_AWS_PRICING,):
        for model, rates in table.items():
            assert {"input", "output"} <= set(rates), model
            assert rates["output"] >= rates["input"], model


def _write_yaml(path: Path, body: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(body))


def test_load_raises_when_user_config_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "nohome")
    with pytest.raises(FileNotFoundError):
        Config.load(project_config_path=tmp_path / "absent.yml")


def test_load_user_config(tmp_path, monkeypatch):
    home = tmp_path / "home"
    _write_yaml(
        home / ".ryu" / "config.yml",
        """
        backend: google
        model: gemini-pro
        max_tokens: 1234
    """,
    )
    monkeypatch.setattr(Path, "home", lambda: home)
    cfg = Config.load(project_config_path=tmp_path / "absent.yml")
    assert cfg.backend == "google"
    assert cfg.model == "gemini-pro"
    assert cfg.max_tokens == 1234


def test_load_project_overrides_user(tmp_path, monkeypatch):
    home = tmp_path / "home"
    _write_yaml(
        home / ".ryu" / "config.yml",
        """
        backend: google
        model: gemini-pro
    """,
    )
    proj = tmp_path / "proj" / ".ryu" / "config.yml"
    _write_yaml(
        proj,
        """
        model: bedrock-sonnet
        project_type: rust
    """,
    )
    monkeypatch.setattr(Path, "home", lambda: home)
    cfg = Config.load(project_config_path=proj)
    assert cfg.backend == "google"
    assert cfg.model == "bedrock-sonnet"
    assert cfg.project_type == "rust"


def test_user_config_backend_is_recorded_as_explicit(tmp_path, monkeypatch):
    """A user-config backend/model must survive ``default_package``.

    ``Ryu.__init__`` applies ``default_package`` only when the operator did
    not choose a backend/model. It reads that intent from ``Config.explicit``,
    so a key set in ``~/.ryu/config.yml`` has to be recorded there too -- the
    project-config loop always did, the user-config loop did not, and the
    user's model choice was silently replaced by the shipped default.
    """
    home = tmp_path / "home"
    _write_yaml(
        home / ".ryu" / "config.yml",
        """
        backend: anthropic
        model: claude-opus-4-6
    """,
    )
    monkeypatch.setattr(Path, "home", lambda: home)
    cfg = Config.load(project_config_path=tmp_path / "absent.yml")
    assert {"backend", "model"} <= cfg.explicit


def test_defaults_are_a_single_endpoint():
    """One endpoint per backend: no provider/geo/region to disaggregate."""
    cfg = Config()
    assert cfg.backend == "venice"
    assert cfg.model == ""  # resolved from the profile at backend construction
    # ``provider`` survives ONLY as a deprecated key, so an existing
    # `backend: compat` + `provider: <vendor>` config still loads. It is folded
    # into `backend` and never consulted by any backend afterwards.
    assert cfg.provider == ""
    assert not hasattr(cfg, "bedrock_provider")
    assert not hasattr(cfg, "geo")
    assert not hasattr(cfg, "bedrock_geo")


def test_builtin_opus_package_seeded(tmp_path, monkeypatch):
    home = tmp_path / "home"
    _write_yaml(home / ".ryu" / "config.yml", "max_tokens: 100\n")
    monkeypatch.setattr(Path, "home", lambda: home)
    cfg = Config.load(project_config_path=tmp_path / "absent.yml")
    assert "opus" in cfg.packages
    pkg = cfg.packages["opus"]
    assert pkg.backend == "anthropic"
    assert pkg.auth == "api_key"
    assert pkg.model == "claude-opus-4-8"


def test_user_package_overrides_builtin(tmp_path, monkeypatch):
    home = tmp_path / "home"
    _write_yaml(
        home / ".ryu" / "config.yml",
        """
        packages:
          opus:
            backend: bedrock
            model: haiku
    """,
    )
    monkeypatch.setattr(Path, "home", lambda: home)
    cfg = Config.load(project_config_path=tmp_path / "absent.yml")
    assert cfg.packages["opus"].model == "haiku"


def test_load_packages_merge(tmp_path, monkeypatch):
    home = tmp_path / "home"
    _write_yaml(
        home / ".ryu" / "config.yml",
        """
        packages:
          fast:
            backend: bedrock
            model: haiku
    """,
    )
    proj = tmp_path / "proj" / ".ryu" / "config.yml"
    _write_yaml(
        proj,
        """
        packages:
          prime:
            backend: bedrock
            model: opus
    """,
    )
    monkeypatch.setattr(Path, "home", lambda: home)
    cfg = Config.load(project_config_path=proj)
    assert "fast" in cfg.packages and "prime" in cfg.packages
    assert cfg.packages["fast"].model == "haiku"
    assert cfg.packages["prime"].model == "opus"


@pytest.mark.parametrize("bad", ["10", "[x]", "{a: 1}"])
@pytest.mark.parametrize("key", ["log_level", "backend", "model", "tool_set"])
def test_wrongly_typed_string_field_falls_back_to_default(tmp_path, monkeypatch, caplog, key, bad):
    """Task 96: `log_level: 10` or `backend: [x]` crashed Config.load with AttributeError."""
    home = tmp_path / "home"
    _write_yaml(home / ".ryu" / "config.yml", f"{key}: {bad}\n")
    monkeypatch.setattr(Path, "home", lambda: home)
    cfg = Config.load(project_config_path=tmp_path / "absent.yml")
    assert getattr(cfg, key) == getattr(Config(), key)
    assert key in caplog.text


@pytest.mark.parametrize("body", ['packages: {foo: "anthropic"}', "packages: {foo: {model: m, max_tokens: lots}}"])
def test_malformed_package_is_tolerated(tmp_path, monkeypatch, caplog, body):
    home = tmp_path / "home"
    _write_yaml(home / ".ryu" / "config.yml", body + "\n")
    monkeypatch.setattr(Path, "home", lambda: home)
    cfg = Config.load(project_config_path=tmp_path / "absent.yml")
    assert "foo" in caplog.text
    pkg = cfg.packages.get("foo")
    assert pkg is None or pkg.max_tokens is None
