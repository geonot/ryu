"""Unit tests for Claude Code OAuth credential discovery and refresh.

No network, no real credentials: the token endpoint is stubbed and every file
operation is confined to ``tmp_path``.
"""

from __future__ import annotations

import json
import os
import stat
import time

import pytest

from ryu_ai import claude_code_auth as cca
from ryu_ai.claude_code_auth import (
    ClaudeCodeAuthError,
    ClaudeCodeCredentials,
    ensure_fresh,
    load_credentials,
    read_credentials_file,
    refresh_credentials,
)
from ryu_ai.config import Config


def _ms(seconds_from_now: float) -> int:
    return int((time.time() + seconds_from_now) * 1000)


def _write_creds(path, *, access="sk-ant-oat01-aaa", refresh="sk-ant-ort01-bbb", expires_in=3600, extra=None):
    blob = {
        "accessToken": access,
        "refreshToken": refresh,
        "expiresAt": _ms(expires_in),
        "scopes": ["user:inference", "user:profile"],
        "subscriptionType": "max",
    }
    data = {"claudeAiOauth": blob}
    if extra:
        data.update(extra)
    path.write_text(json.dumps(data))
    return path


def test_read_credentials_file_parses_oauth_blob(tmp_path):
    p = _write_creds(tmp_path / ".credentials.json")
    creds = read_credentials_file(p)
    assert creds is not None
    assert creds.access_token == "sk-ant-oat01-aaa"
    assert creds.refresh_token == "sk-ant-ort01-bbb"
    assert creds.subscription_type == "max"
    assert creds.source == "file"
    assert creds.path == p


def test_read_credentials_file_missing_returns_none(tmp_path):
    assert read_credentials_file(tmp_path / "nope.json") is None


def test_read_credentials_file_malformed_returns_none(tmp_path):
    p = tmp_path / ".credentials.json"
    p.write_text("{not json")
    assert read_credentials_file(p) is None


def test_read_credentials_file_without_oauth_key_returns_none(tmp_path):
    p = tmp_path / ".credentials.json"
    p.write_text(json.dumps({"somethingElse": {}}))
    assert read_credentials_file(p) is None


def test_env_token_wins_over_file(tmp_path, monkeypatch):
    p = _write_creds(tmp_path / ".credentials.json")
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "sk-ant-oat01-from-env")
    creds = load_credentials(path=p)
    assert creds.access_token == "sk-ant-oat01-from-env"
    assert creds.source == "env"


def test_explicit_override_wins_over_env(tmp_path, monkeypatch):
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "sk-ant-oat01-from-env")
    creds = load_credentials(token_override="sk-ant-oat01-explicit", path=tmp_path / "x.json")
    assert creds.access_token == "sk-ant-oat01-explicit"


def test_load_credentials_raises_when_nothing_found(tmp_path, monkeypatch):
    monkeypatch.delenv("CLAUDE_CODE_OAUTH_TOKEN", raising=False)
    monkeypatch.setattr(cca, "read_keychain_credentials", lambda: None)
    with pytest.raises(ClaudeCodeAuthError, match="No Claude Code credentials"):
        load_credentials(path=tmp_path / "absent.json")


def test_claude_code_backend_does_not_block_startup_when_credentials_missing(monkeypatch):
    monkeypatch.setattr(
        "ryu_ai.backends.ClaudeCodeBackend._import_anthropic",
        lambda self, name: type(
            "FakeAnthropic",
            (),
            {"Anthropic": staticmethod(lambda **kwargs: object())},
        )(),
    )
    monkeypatch.setattr(
        "ryu_ai.claude_code_auth.load_credentials",
        lambda **kwargs: (_ for _ in ()).throw(ClaudeCodeAuthError("No Claude Code credentials found.")),
    )

    backend = __import__("ryu_ai.backends", fromlist=["ClaudeCodeBackend"]).ClaudeCodeBackend(Config())
    # One backend, two credential modes: the name is the endpoint, not the auth.
    assert backend.backend_name == "anthropic"
    assert backend.auth == "subscription"
    with pytest.raises(RuntimeError, match="No Claude Code credentials"):
        backend._prepare_request()


def test_unknown_expiry_is_never_stale():
    creds = ClaudeCodeCredentials(access_token="t", source="env")
    assert creds.expires_in == float("inf")
    assert creds.stale is False


def test_token_within_skew_window_is_stale():
    creds = ClaudeCodeCredentials(access_token="t", expires_at=_ms(60))
    assert creds.stale is True


def test_token_beyond_skew_window_is_fresh():
    creds = ClaudeCodeCredentials(access_token="t", expires_at=_ms(cca.EXPIRY_SKEW_SECONDS + 600))
    assert creds.stale is False


def test_describe_never_leaks_token_material():
    creds = ClaudeCodeCredentials(
        access_token="sk-ant-oat01-secret",
        refresh_token="sk-ant-ort01-secret",
        expires_at=_ms(3600),
        subscription_type="max",
        source="file",
    )
    text = creds.describe()
    assert "secret" not in text
    assert "plan=max" in text


class _FakeResponse:
    def __init__(self, status_code=200, payload=None):
        self.status_code = status_code
        self._payload = payload if payload is not None else {}

    def json(self):
        return self._payload


def test_refresh_without_refresh_token_raises():
    creds = ClaudeCodeCredentials(access_token="t", source="env")
    with pytest.raises(ClaudeCodeAuthError, match="no refresh token"):
        refresh_credentials(creds)


def test_refresh_rotates_tokens_and_writes_back(tmp_path, monkeypatch):
    p = _write_creds(tmp_path / ".credentials.json", expires_in=-60, extra={"otherTool": {"keep": "me"}})
    creds = read_credentials_file(p)

    captured = {}

    def _fake_post(url, json=None, headers=None, timeout=None):
        captured["url"] = url
        captured["body"] = json
        return _FakeResponse(
            200,
            {
                "access_token": "sk-ant-oat01-new",
                "refresh_token": "sk-ant-ort01-new",
                "expires_in": 28800,
            },
        )

    monkeypatch.setattr(cca.httpx, "post", _fake_post)
    refreshed = refresh_credentials(creds)

    assert captured["url"] == cca.TOKEN_URL
    assert captured["body"]["grant_type"] == "refresh_token"
    assert captured["body"]["refresh_token"] == "sk-ant-ort01-bbb"
    assert captured["body"]["client_id"] == cca.CLIENT_ID

    assert refreshed.access_token == "sk-ant-oat01-new"
    assert refreshed.refresh_token == "sk-ant-ort01-new"
    assert refreshed.stale is False

    on_disk = json.loads(p.read_text())
    assert on_disk["claudeAiOauth"]["accessToken"] == "sk-ant-oat01-new"
    assert on_disk["claudeAiOauth"]["refreshToken"] == "sk-ant-ort01-new"
    assert on_disk["otherTool"] == {"keep": "me"}
    assert on_disk["claudeAiOauth"]["subscriptionType"] == "max"


def test_write_back_is_owner_only(tmp_path, monkeypatch):
    p = _write_creds(tmp_path / ".credentials.json", expires_in=-60)
    creds = read_credentials_file(p)
    monkeypatch.setattr(
        cca.httpx,
        "post",
        lambda *a, **k: _FakeResponse(200, {"access_token": "new", "expires_in": 100}),
    )
    refresh_credentials(creds)
    assert stat.S_IMODE(os.stat(p).st_mode) == 0o600


def test_write_back_can_be_disabled(tmp_path, monkeypatch):
    p = _write_creds(tmp_path / ".credentials.json", expires_in=-60)
    creds = read_credentials_file(p)
    monkeypatch.setattr(
        cca.httpx,
        "post",
        lambda *a, **k: _FakeResponse(200, {"access_token": "new-token", "expires_in": 100}),
    )
    refreshed = refresh_credentials(creds, write_back=False)
    assert refreshed.access_token == "new-token"
    assert json.loads(p.read_text())["claudeAiOauth"]["accessToken"] == "sk-ant-oat01-aaa"


def test_refresh_keeps_old_refresh_token_when_response_omits_one(tmp_path, monkeypatch):
    p = _write_creds(tmp_path / ".credentials.json", expires_in=-60)
    creds = read_credentials_file(p)
    monkeypatch.setattr(
        cca.httpx,
        "post",
        lambda *a, **k: _FakeResponse(200, {"access_token": "new", "expires_in": 100}),
    )
    assert refresh_credentials(creds).refresh_token == "sk-ant-ort01-bbb"


def test_refresh_http_error_raises_auth_error(tmp_path, monkeypatch):
    p = _write_creds(tmp_path / ".credentials.json", expires_in=-60)
    creds = read_credentials_file(p)
    monkeypatch.setattr(cca.httpx, "post", lambda *a, **k: _FakeResponse(400, {}))
    with pytest.raises(ClaudeCodeAuthError, match="HTTP 400"):
        refresh_credentials(creds)


def test_refresh_network_error_raises_auth_error(tmp_path, monkeypatch):
    p = _write_creds(tmp_path / ".credentials.json", expires_in=-60)
    creds = read_credentials_file(p)

    def _boom(*a, **k):
        raise cca.httpx.ConnectError("down")

    monkeypatch.setattr(cca.httpx, "post", _boom)
    with pytest.raises(ClaudeCodeAuthError, match="token endpoint"):
        refresh_credentials(creds)


def test_ensure_fresh_is_a_noop_for_a_live_token(tmp_path, monkeypatch):
    creds = ClaudeCodeCredentials(access_token="t", expires_at=_ms(7200), source="file")
    monkeypatch.setattr(cca.httpx, "post", lambda *a, **k: pytest.fail("must not refresh"))
    assert ensure_fresh(creds) is creds


def test_ensure_fresh_prefers_an_externally_rotated_token(tmp_path, monkeypatch):
    """The CLI may refresh underneath us; re-reading avoids burning a rotation."""
    p = _write_creds(tmp_path / ".credentials.json", expires_in=-60)
    stale = read_credentials_file(p)
    _write_creds(p, access="sk-ant-oat01-rotated", expires_in=7200)

    monkeypatch.setattr(cca.httpx, "post", lambda *a, **k: pytest.fail("must not refresh"))
    fresh = ensure_fresh(stale, path=p)
    assert fresh.access_token == "sk-ant-oat01-rotated"


def test_ensure_fresh_refreshes_when_the_store_is_also_stale(tmp_path, monkeypatch):
    p = _write_creds(tmp_path / ".credentials.json", expires_in=-60)
    creds = read_credentials_file(p)
    monkeypatch.setattr(
        cca.httpx,
        "post",
        lambda *a, **k: _FakeResponse(200, {"access_token": "sk-ant-oat01-fresh", "expires_in": 28800}),
    )
    assert ensure_fresh(creds, path=p).access_token == "sk-ant-oat01-fresh"
