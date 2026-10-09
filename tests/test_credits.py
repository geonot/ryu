"""Tests for ``/credits`` — live provider balance queries, hermetically.

The command hits real billing endpoints (Venice ``billing/balance``,
OpenRouter ``/credits``), so every network touchpoint here is monkeypatched
per conftest's no-network rule. The formatters are pinned against payloads
captured from the live endpoints on 2026-10-09: if a vendor changes its
response shape, these tests fail loudly instead of /credits printing
garbage in the TUI.

Why /credits is NOT added to test_slash_dispatch's read-only parametrize:
that fixture does not scrub provider env vars, and on a dev machine with
OPENROUTER_API_KEY exported a bare /credits would make a real HTTP call
from the test suite. These tests control the key environment explicitly.

Outcome, not mechanism (the recurring bug class): each dispatch test
asserts on the FORMATTED OUTPUT the user sees, never on "a call was made".
"""

from __future__ import annotations

import httpx
import pytest

from ryu_ai import commands as cmdreg
from ryu_ai.core import Ryu

# --- payloads captured from the live endpoints, 2026-10-09 -----------------

VENICE_PAYLOAD = {
    "canConsume": True,
    "consumptionCurrency": "BUNDLED_CREDITS",
    "balances": {"diem": None, "usd": 5, "bundledCredits": 224.40755861, "earnedCredits": None},
    "diemEpochAllocation": 0,
}

OPENROUTER_PAYLOAD = {"data": {"total_credits": 60.2, "total_usage": 54.911947849}}


@pytest.fixture
def ryu(base_config):
    """A minimal Ryu: /credits touches only self.config, so no backend needed."""
    r = object.__new__(Ryu)
    r.config = base_config
    return r


def _fake_get(payload=None, status=200, exc=None):
    """An httpx.get stand-in that records calls and never touches the network."""
    calls: list[dict] = []

    def _get(url, headers=None, timeout=None):
        calls.append({"url": url, "headers": dict(headers or {})})
        if exc is not None:
            raise exc
        return httpx.Response(status, json=payload, request=httpx.Request("GET", url))

    return _get, calls


def _no_keys(monkeypatch):
    monkeypatch.delenv("VENICE_API_KEY", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)


# --- formatters: pinned against the captured wire payloads ------------------


def test_venice_formatter_pins_captured_payload():
    from ryu_ai.core import _fmt_venice_credits

    out = _fmt_venice_credits(VENICE_PAYLOAD)
    assert "Venice AI" in out
    assert "BUNDLED_CREDITS" in out
    assert "can consume: yes" in out
    assert "224.41" in out
    assert "$5.00" in out
    # null fields are omitted, not printed as "None"
    assert "None" not in out
    assert "earned" not in out
    assert "diem" not in out


def test_venice_formatter_omits_absent_fields_entirely():
    from ryu_ai.core import _fmt_venice_credits

    out = _fmt_venice_credits({})
    assert out.strip() == "Venice AI"


def test_openrouter_formatter_pins_captured_payload():
    from ryu_ai.core import _fmt_openrouter_credits

    out = _fmt_openrouter_credits(OPENROUTER_PAYLOAD)
    assert "OpenRouter" in out
    assert "$60.20" in out
    assert "$54.91" in out  # 54.911947849 rounds to 54.91
    assert "$5.29" in out  # 60.2 - 54.911947849 = 5.288... rounds to 5.29


# --- dispatch: outcome assertions on the text the user sees ------------------


def test_bare_credits_with_no_keys_reports_per_provider(ryu, monkeypatch):
    _no_keys(monkeypatch)
    ryu.config.compat_api_keys = {}

    def _boom(*a, **kw):  # any network attempt is a test failure
        raise AssertionError("network call attempted with no key configured")

    monkeypatch.setattr("ryu_ai.core.httpx.get", _boom)
    out = ryu.handle_slash_command("/credits")
    assert isinstance(out, str)
    assert "no key found" in out
    assert "VENICE_API_KEY" in out and "OPENROUTER_API_KEY" in out


def test_credits_venice_formats_balance_and_keeps_the_key_out_of_output(ryu, monkeypatch):
    _no_keys(monkeypatch)
    monkeypatch.setenv("VENICE_API_KEY", "k-test-secret")
    get, calls = _fake_get(payload=VENICE_PAYLOAD)
    monkeypatch.setattr("ryu_ai.core.httpx.get", get)

    out = ryu.handle_slash_command("/credits venice")
    assert "Venice AI" in out
    assert "224.41" in out
    assert "$5.00" in out
    # key travels in the header only — never echoed (the v324 audit-leak class)
    assert "k-test-secret" not in out
    assert calls[0]["url"] == "https://api.venice.ai/api/v1/billing/balance"
    assert calls[0]["headers"]["Authorization"] == "Bearer k-test-secret"


def test_credits_all_behaves_like_bare(ryu, monkeypatch):
    _no_keys(monkeypatch)
    monkeypatch.setenv("OPENROUTER_API_KEY", "k-or")
    get, calls = _fake_get(payload=OPENROUTER_PAYLOAD)
    monkeypatch.setattr("ryu_ai.core.httpx.get", get)

    out = ryu.handle_slash_command("/credits all")
    assert "OpenRouter" in out
    assert "$5.29" in out
    assert len(calls) == 1  # only the provider with a key was queried


def test_credits_reports_auth_failure_as_text(ryu, monkeypatch):
    _no_keys(monkeypatch)
    monkeypatch.setenv("VENICE_API_KEY", "k-rejected")
    get, _ = _fake_get(status=401)
    monkeypatch.setattr("ryu_ai.core.httpx.get", get)

    out = ryu.handle_slash_command("/credits venice")
    assert "authentication failed" in out
    assert "401" in out


def test_credits_reports_network_errors_as_text(ryu, monkeypatch):
    _no_keys(monkeypatch)
    monkeypatch.setenv("VENICE_API_KEY", "k-offline")
    get, _ = _fake_get(exc=httpx.ConnectError("no route to host"))
    monkeypatch.setattr("ryu_ai.core.httpx.get", get)

    out = ryu.handle_slash_command("/credits venice")
    assert "query failed" in out
    assert "ConnectError" in out


def test_credits_unknown_provider_names_the_known_ones(ryu, monkeypatch):
    _no_keys(monkeypatch)
    out = ryu.handle_slash_command("/credits deepseek")
    assert "No credits endpoint for 'deepseek'" in out
    assert "venice" in out and "openrouter" in out


# --- key resolution: config map → dedicated field → env --------------------


def test_config_map_wins_over_env(ryu, monkeypatch):
    _no_keys(monkeypatch)
    monkeypatch.setenv("VENICE_API_KEY", "env-key")
    ryu.config.compat_api_keys = {"venice": "cfg-key"}
    get, calls = _fake_get(payload=VENICE_PAYLOAD)
    monkeypatch.setattr("ryu_ai.core.httpx.get", get)

    ryu.handle_slash_command("/credits venice")
    assert calls[0]["headers"]["Authorization"] == "Bearer cfg-key"


def test_config_map_accepts_the_env_var_name_as_key(ryu, monkeypatch):
    """CompatBackend._find_key checks both spellings; /credits must match."""
    _no_keys(monkeypatch)
    monkeypatch.setenv("VENICE_API_KEY", "env-key")
    ryu.config.compat_api_keys = {"VENICE_API_KEY": "cfg-key"}
    get, calls = _fake_get(payload=VENICE_PAYLOAD)
    monkeypatch.setattr("ryu_ai.core.httpx.get", get)

    ryu.handle_slash_command("/credits venice")
    assert calls[0]["headers"]["Authorization"] == "Bearer cfg-key"


def test_openrouter_dedicated_field_wins_over_env(ryu, monkeypatch):
    _no_keys(monkeypatch)
    monkeypatch.setenv("OPENROUTER_API_KEY", "env-key")
    ryu.config.openrouter_api_key = "field-key"
    get, calls = _fake_get(payload=OPENROUTER_PAYLOAD)
    monkeypatch.setattr("ryu_ai.core.httpx.get", get)

    ryu.handle_slash_command("/credits openrouter")
    assert calls[0]["headers"]["Authorization"] == "Bearer field-key"


def test_env_is_the_fallback(ryu, monkeypatch):
    _no_keys(monkeypatch)
    monkeypatch.setenv("OPENROUTER_API_KEY", "env-key")
    get, calls = _fake_get(payload=OPENROUTER_PAYLOAD)
    monkeypatch.setattr("ryu_ai.core.httpx.get", get)

    ryu.handle_slash_command("/credits openrouter")
    assert calls[0]["headers"]["Authorization"] == "Bearer env-key"


# --- registry shape --------------------------------------------------------


def test_credits_is_registered_in_the_project_group():
    cmd = cmdreg.get("credits")
    assert cmd is not None
    assert cmd.group == "project"
    assert cmd.handler == "_cmd_credits"


def test_credits_completes_from_cre():
    out = dict(cmdreg.completions("/cre"))
    assert "/credits " in out
