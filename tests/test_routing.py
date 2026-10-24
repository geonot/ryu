"""`routing:` (OpenRouter provider preferences) and legacy endpoint resolution.

Two behaviours are pinned here, both of which fail *silently* in production:

1. A malformed ``routing:`` block. OpenRouter does not reject an unknown
   provider key -- it serves the request from an upstream that the intended
   preference would have excluded, and the only symptom is a different vendor
   on the bill. So validation happens at config load, and these tests assert
   that a typo raises rather than no-ops.
2. Legacy endpoint names. ``backend: moonshot`` must reach Moonshot's base URL.
   The failure mode is subtle: resolving through ``CompatBackend`` re-derives
   the name from ``config.provider``, which is empty when the name came from
   ``backend:``, and lands on Venice's endpoint while sending a Kimi model ID.
"""

from __future__ import annotations

import textwrap
from pathlib import Path

import pytest

from ryu_ai.config import Config
from ryu_ai.profiles import (
    LEGACY_ALIASES,
    PROFILES,
    ROUTING,
    get_endpoint,
    normalise_routing,
)


def _write_yaml(path: Path, body: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(body))


def _load(tmp_path, monkeypatch, body: str) -> Config:
    home = tmp_path / "home"
    _write_yaml(home / ".ryu" / "config.yml", body)
    monkeypatch.setattr(Path, "home", lambda: home)
    return Config.load(project_config_path=tmp_path / "absent.yml")


# ---------------------------------------------------------------------------
# normalise_routing — pure
# ---------------------------------------------------------------------------


def test_routing_accepts_the_documented_keys():
    out = normalise_routing(
        {"order": ["anthropic", "google"], "allow_fallbacks": False, "only": ["anthropic"]}
    )
    assert out == {
        "order": ["anthropic", "google"],
        "allow_fallbacks": False,
        "only": ["anthropic"],
    }


def test_routing_empty_and_none_are_both_absent():
    assert normalise_routing(None) is None
    assert normalise_routing({}) is None


def test_unknown_routing_key_raises():
    """A dropped key is worse than a crash: the request still succeeds."""
    with pytest.raises(ValueError, match="unknown key 'providers'"):
        normalise_routing({"providers": ["anthropic"]})


def test_routing_key_names_are_case_insensitive():
    assert normalise_routing({"ORDER": ["anthropic"]}) == {"order": ["anthropic"]}


def test_routing_rejects_wrong_type():
    with pytest.raises(ValueError, match="expected.*list"):
        normalise_routing({"order": "anthropic"})
    with pytest.raises(ValueError, match="expected bool"):
        normalise_routing({"allow_fallbacks": ["no"]})


def test_routing_rejects_empty_list_filters():
    """An empty `only: []` reads as 'allow everything', which is never intent."""
    with pytest.raises(ValueError, match="at least one upstream"):
        normalise_routing({"only": []})


def test_routing_rejects_non_mapping():
    with pytest.raises(ValueError, match="must be a mapping"):
        normalise_routing(["anthropic"])


def test_routing_rejects_unknown_sort_and_data_collection():
    with pytest.raises(ValueError, match="routing.sort"):
        normalise_routing({"sort": "cheapest"})
    with pytest.raises(ValueError, match="data_collection"):
        normalise_routing({"data_collection": "maybe"})


# ---------------------------------------------------------------------------
# Config.load integration
# ---------------------------------------------------------------------------


def test_routing_loads_from_config(tmp_path, monkeypatch):
    cfg = _load(
        tmp_path,
        monkeypatch,
        """
        backend: openrouter
        model: anthropic/claude-sonnet-4.5
        default_package: ""
        routing:
          order: [anthropic, google]
          allow_fallbacks: false
        """,
    )
    assert cfg.routing == {"order": ["anthropic", "google"], "allow_fallbacks": False}


def test_config_without_routing_defaults_to_empty(tmp_path, monkeypatch):
    cfg = _load(tmp_path, monkeypatch, "backend: venice\ndefault_package: \"\"\n")
    assert cfg.routing == {}


def test_invalid_routing_fails_at_load_not_at_request(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="Invalid `routing:` block"):
        _load(
            tmp_path,
            monkeypatch,
            """
            backend: openrouter
            default_package: ""
            routing:
              order: [anthropic]
              allow_fallbakcs: false
            """,
        )


# ---------------------------------------------------------------------------
# Wire format
# ---------------------------------------------------------------------------


def test_encode_emits_routing_as_extra_body():
    """Top-level keys outside `extra_body` are dropped by the OpenAI SDK."""
    from ryu_ai.dialects.openai import OpenAIDialect

    kwargs = OpenAIDialect.encode(
        [{"role": "user", "content": "hi"}],
        None,
        [],
        "anthropic/claude-sonnet-4.5",
        100,
        routing={"order": ["anthropic"], "allow_fallbacks": False},
    )
    assert kwargs["extra_body"] == {"provider": {"order": ["anthropic"], "allow_fallbacks": False}}
    assert "provider" not in kwargs


def test_encode_omits_extra_body_without_routing():
    from ryu_ai.dialects.openai import OpenAIDialect

    kwargs = OpenAIDialect.encode(
        [{"role": "user", "content": "hi"}], None, [], "m", 100, routing=None
    )
    assert "extra_body" not in kwargs


class _Profile:
    """Minimal stand-in: only the feature check is exercised."""

    def __init__(self, features=()):
        self.features = features

    def has(self, feature):
        return feature in self.features


def _backend_stub(features=()):
    from types import SimpleNamespace

    from ryu_ai.backends import OpenAIBackend

    be = object.__new__(OpenAIBackend)
    be.profile = _Profile(features)
    be.config = SimpleNamespace(
        model="m", max_tokens=100, tools=[], reasoning_effort="", routing={"order": ["anthropic"]}
    )
    be.supports_tools = True
    return be


def test_backend_sends_routing_when_profile_advertises_it():
    req = _backend_stub((ROUTING,))._build_request([{"role": "user", "content": "x"}], None, None)
    assert req["extra_body"]["provider"] == {"order": ["anthropic"]}


def test_backend_drops_routing_on_a_profile_without_the_feature():
    """Venice has no per-request routing; sending it would be rejected or mis-billed."""
    req = _backend_stub(())._build_request([{"role": "user", "content": "x"}], None, None)
    assert "extra_body" not in req


def test_openrouter_profile_advertises_routing():
    assert PROFILES["openrouter"].has(ROUTING)
    assert not PROFILES["venice"].has(ROUTING)
    assert not PROFILES["openai"].has(ROUTING)


def test_decode_captures_the_serving_upstream():
    """Routing is undebuggable without observing which upstream answered."""
    from types import SimpleNamespace

    from ryu_ai.dialects.openai import OpenAIDialect

    resp = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content="ok", tool_calls=None),
                finish_reason="stop",
            )
        ],
        usage=None,
        provider="Anthropic",
    )
    assert OpenAIDialect.decode(resp)["serving_provider"] == "Anthropic"


# ---------------------------------------------------------------------------
# Legacy endpoints (replaces providers.py)
# ---------------------------------------------------------------------------


def test_legacy_endpoint_names_resolve():
    assert get_endpoint("moonshot").base_url == "https://api.moonshot.ai/v1"
    assert get_endpoint("kimi").name == "moonshot"  # alias
    assert get_endpoint("ollama").base_url.startswith("http://127.0.0.1")


def test_profiles_win_over_legacy_rows():
    assert get_endpoint("venice") is PROFILES["venice"]
    assert get_endpoint("veniceai") is PROFILES["venice"]


def test_unknown_endpoint_is_none():
    assert get_endpoint("doesnotexist") is None


def test_every_legacy_alias_targets_a_real_endpoint():
    for alias, target in LEGACY_ALIASES.items():
        resolved = get_endpoint(alias)
        assert resolved is not None, f"alias '{alias}' -> unknown '{target}'"
        assert resolved.name == target


def test_backend_moonshot_uses_moonshots_base_url(tmp_path, monkeypatch):
    """Regression: resolving via CompatBackend re-derived the name from
    ``config.provider`` (empty here) and pointed a Kimi model at Venice."""
    from ryu_ai.backends import create_backend

    cfg = _load(
        tmp_path,
        monkeypatch,
        """
        backend: moonshot
        model: kimi-k2-thinking
        default_package: ""
        compat_api_keys:
          moonshot: mk-test
        """,
    )
    be = create_backend(cfg)
    assert be.backend_name == "moonshot"
    assert "moonshot.ai" in be.profile.base_url


def test_compat_plus_provider_still_resolves(tmp_path, monkeypatch):
    from ryu_ai.backends import create_backend

    cfg = _load(
        tmp_path,
        monkeypatch,
        """
        backend: compat
        provider: deepseek
        default_package: ""
        compat_api_keys:
          deepseek: dk-test
        """,
    )
    # Config.load folds provider into backend.
    assert cfg.backend == "deepseek"
    be = create_backend(cfg)
    assert be.backend_name == "deepseek"
    assert "deepseek.com" in be.profile.base_url


def test_local_endpoint_needs_no_api_key(tmp_path, monkeypatch):
    from ryu_ai.backends import create_backend

    cfg = _load(
        tmp_path, monkeypatch, "backend: ollama\ndefault_package: \"\"\ncompat_api_keys: {}\n"
    )
    be = create_backend(cfg)
    assert be.backend_name == "ollama"
    assert be.profile.needs_key is False


def test_unknown_backend_lists_the_supported_set():
    from ryu_ai.backends import create_backend

    cfg = Config()
    cfg.backend = "nope"
    with pytest.raises(ValueError, match="Available"):
        create_backend(cfg)


# ---------------------------------------------------------------------------
# Generic OpenAI-compatible endpoint (base_url)
# ---------------------------------------------------------------------------


def test_base_url_repoints_the_selected_backend():
    from ryu_ai.backends import create_backend

    cfg = Config()
    cfg.backend = "venice"
    cfg.base_url = "https://gw.internal/v1"
    cfg.compat_api_keys = {"venice": "k"}
    be = create_backend(cfg)
    assert be.profile.base_url == "https://gw.internal/v1"
    # Identity stays venice: the backend still means dialect + credential shape.
    assert be.backend_name == "venice"


def test_base_url_does_not_require_an_api_key():
    """A keyless gateway must not be rejected with "No API key for backend
    'venice'" -- which names a vendor the request is not going to."""
    from ryu_ai.backends import create_backend

    cfg = Config()
    cfg.backend = "openai"
    cfg.base_url = "http://127.0.0.1:8001/v1"
    cfg.openai_api_key = ""
    be = create_backend(cfg)
    assert be.profile.base_url == "http://127.0.0.1:8001/v1"


def test_base_url_still_sends_a_configured_key():
    from ryu_ai.backends import create_backend

    cfg = Config()
    cfg.backend = "openai"
    cfg.base_url = "https://gw.internal/v1"
    cfg.openai_api_key = "gw-key"
    be = create_backend(cfg)
    assert be._find_key() == "gw-key"


def test_base_url_rejects_a_bare_host():
    from ryu_ai.profiles import get_profile, with_base_url

    with pytest.raises(ValueError, match="http"):
        with_base_url(get_profile("openai"), "gw.internal/v1")


def test_base_url_rejects_stray_quotes():
    from ryu_ai.profiles import get_profile, with_base_url

    with pytest.raises(ValueError, match="fragment|space"):
        with_base_url(get_profile("openai"), "https://gw.internal/v1 '")


def test_empty_base_url_leaves_the_profile_untouched():
    from ryu_ai.profiles import get_profile, with_base_url

    p = get_profile("venice")
    assert with_base_url(p, "") is p


def test_base_url_from_config_file(tmp_path, monkeypatch):
    cfg = _load(
        tmp_path,
        monkeypatch,
        """
        backend: openai
        model: qwen3-coder
        base_url: https://gw.internal/v1
        default_package: ""
        """,
    )
    assert cfg.base_url == "https://gw.internal/v1"


def test_trailing_slash_is_preserved_verbatim():
    """No URL rewriting: /v1 and /v1/ differ at some gateways, and guessing
    which one the user meant is how base URLs get silently broken."""
    from ryu_ai.profiles import get_profile, with_base_url

    assert with_base_url(get_profile("openai"), "https://gw.internal/v1/").base_url.endswith("/")
