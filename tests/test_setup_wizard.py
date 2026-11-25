"""Tests for ryu-setup (ryu_ai/setup_wizard.py).

The wizard is driven non-interactively by feeding scripted answers through
``input_fn``. Verification is exercised with a monkeypatched backend factory
so no network is touched.
"""

from __future__ import annotations

from pathlib import Path

import yaml

from ryu_ai import setup_wizard as sw
from ryu_ai.config import Config


def scripted(answers: list[str]):
    it = iter(answers)

    def _input(prompt: str) -> str:
        try:
            return next(it)
        except StopIteration:
            return ""

    return _input


def test_build_config_includes_all_token_limits():
    data = sw.build_config("anthropic-aws", "claude-opus-4-8", {"anthropic_api_key": "sk-ant-x"})
    defaults = Config()
    assert data["backend"] == "anthropic-aws"
    assert data["model"] == "claude-opus-4-8"
    assert data["anthropic_api_key"] == "sk-ant-x"
    assert data["max_tokens"] == defaults.max_tokens
    assert data["max_context_token_count"] == defaults.max_context_token_count
    assert data["max_response_token_count"] == defaults.max_response_token_count
    assert data["max_compaction_token_count"] == defaults.max_compaction_token_count


def test_build_config_compat_key_nested_under_provider():
    data = sw.build_config(
        "compat",
        "kimi-k2-thinking",
        {"provider": "moonshot", "compat_api_key": "mk-123"},
    )
    assert data["provider"] == "moonshot"
    assert data["compat_api_keys"] == {"moonshot": "mk-123"}
    assert "compat_api_key" not in data


def test_build_config_omits_empty_credentials():
    data = sw.build_config("bedrock", "claude-sonnet-4-6", {"aws_access_key_id": ""})
    assert "aws_access_key_id" not in data


def test_write_config_refuses_existing_without_force(tmp_path: Path):
    p = tmp_path / "config.yml"
    p.write_text("backend: openrouter\n")
    assert sw.write_config(p, {"backend": "google"}) is False
    assert "openrouter" in p.read_text()
    assert sw.write_config(p, {"backend": "google"}, force=True) is True
    assert yaml.safe_load(p.read_text())["backend"] == "google"


def test_write_config_sets_restrictive_mode(tmp_path: Path):
    p = tmp_path / "config.yml"
    sw.write_config(p, {"backend": "openrouter", "openrouter_api_key": "sk"})
    assert (p.stat().st_mode & 0o777) == 0o600


def test_wizard_anthropic_aws_end_to_end(tmp_path: Path, capsys):
    path = tmp_path / "config.yml"
    rc = sw.run_wizard(
        input_fn=scripted(
            [
                "anthropic-aws",
                "sk-ant-test",
                "",
                "opus",
            ]
        ),
        config_path=path,
        skip_verify=True,
    )
    assert rc == 0
    data = yaml.safe_load(path.read_text())
    assert data["backend"] == "anthropic-aws"
    assert data["model"] == "claude-opus-4-8", "alias must be resolved"
    assert data["anthropic_api_key"] == "sk-ant-test"
    for field in ("max_tokens", "max_context_token_count", "max_response_token_count", "max_compaction_token_count"):
        assert isinstance(data[field], int) and data[field] > 0


def test_wizard_openrouter_end_to_end(tmp_path: Path):
    path = tmp_path / "config.yml"
    rc = sw.run_wizard(
        input_fn=scripted(
            [
                "openrouter",
                "sk-or-test",
                "",
            ]
        ),
        config_path=path,
        skip_verify=True,
    )
    assert rc == 0
    data = yaml.safe_load(path.read_text())
    assert data["backend"] == "openrouter"
    assert data["openrouter_api_key"] == "sk-or-test"
    assert data["model"]


def test_wizard_declines_overwrite(tmp_path: Path):
    path = tmp_path / "config.yml"
    path.write_text("backend: claude-code\n")
    rc = sw.run_wizard(
        input_fn=scripted(["n"]),
        config_path=path,
        skip_verify=True,
    )
    assert rc == 0
    assert yaml.safe_load(path.read_text())["backend"] == "claude-code"


def test_wizard_required_field_reprompts(tmp_path: Path):
    path = tmp_path / "config.yml"
    rc = sw.run_wizard(
        input_fn=scripted(
            [
                "openrouter",
                "",
                "sk-or-2",
                "",
            ]
        ),
        config_path=path,
        skip_verify=True,
    )
    assert rc == 0
    assert yaml.safe_load(path.read_text())["openrouter_api_key"] == "sk-or-2"


def test_wizard_unknown_backend_fails_cleanly(tmp_path: Path):
    rc = sw.run_wizard(
        input_fn=scripted(["nonsense-backend"]),
        config_path=tmp_path / "config.yml",
        skip_verify=True,
    )
    assert rc == 1
    assert not (tmp_path / "config.yml").exists()


def test_verify_config_success(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("HOME", str(tmp_path))
    (tmp_path / ".ryu").mkdir()
    (tmp_path / ".ryu" / "config.yml").write_text("backend: openrouter\nmodel: test-model\nopenrouter_api_key: sk-or\n")
    monkeypatch.chdir(tmp_path)

    class FakeApi:
        backend_name = "fake"

        def send_message(self, messages, system=None, tools_override=None):
            return {"content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn"}

    import ryu_ai.backends as backends

    monkeypatch.setattr(backends, "create_backend", lambda cfg: FakeApi())
    ok, msg = sw.verify_config()
    assert ok, msg
    assert "ok" in msg


def test_verify_config_failure(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("HOME", str(tmp_path))
    (tmp_path / ".ryu").mkdir()
    (tmp_path / ".ryu" / "config.yml").write_text("backend: openrouter\nmodel: test-model\nopenrouter_api_key: sk-or\n")
    monkeypatch.chdir(tmp_path)

    class BoomApi:
        backend_name = "boom"

        def send_message(self, *a, **k):
            raise RuntimeError("401 invalid key")

    import ryu_ai.backends as backends

    monkeypatch.setattr(backends, "create_backend", lambda cfg: BoomApi())
    ok, msg = sw.verify_config()
    assert not ok
    assert "401" in msg


def test_wizard_defaults_to_the_shipped_venice_package(tmp_path: Path):
    """Accepting every default must land on `venice`, not `claude-code`.

    The wizard's first catalog row is what a bare Enter selects, and the
    loader honours an explicit `backend:` over `default_package`. So a first run
    that accepted the default wrote `backend: claude-code` and pinned the
    machine to Anthropic for good -- the venice default package never applied
    again, with nothing on screen to say so.
    """
    from ryu_ai.config import DEFAULT_PACKAGES

    path = tmp_path / "config.yml"
    rc = sw.run_wizard(
        input_fn=scripted(["", "vk-test", ""]),  # Enter, key, Enter (model default)
        config_path=path,
        skip_verify=True,
    )

    assert rc == 0
    data = yaml.safe_load(path.read_text())
    assert data["backend"] == "venice", f"default backend is not the shipped one: {data.get('backend')}"
    assert data["model"] == DEFAULT_PACKAGES["venice"]["model"], "wizard default model drifted from the package"
    assert data["venice_api_key"] == "vk-test"


def test_wizard_venice_default_model_matches_the_package():
    """One source for "the default model": the package the loader applies."""
    from ryu_ai.config import DEFAULT_PACKAGES

    entry = sw.backend_entry("venice")
    assert entry is not None, "venice must be selectable, or the default cannot be expressed"
    assert entry["default_model"] == DEFAULT_PACKAGES["venice"]["model"]


def test_wizard_venice_config_applies_the_same_package_defaults(tmp_path: Path, monkeypatch):
    """What the wizard writes must resolve to the same backend the package picks."""
    from ryu_ai.config import Config

    path = tmp_path / ".ryu" / "config.yml"
    sw.run_wizard(
        input_fn=scripted(["", "vk-test", ""]),
        config_path=path,
        skip_verify=True,
    )
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)

    cfg = Config.load()
    assert cfg.backend == "venice"
    assert cfg.model == "deepseek-v4-1-flash-1017"
