"""Tests for tiktoken-based token counting (task 1).

Covers both required paths:
  * tiktoken installed  -> counts come from the cl100k_base encoder
  * tiktoken missing    -> falls back to the char heuristic, no crash

Isolation notes
---------------
* The encoder cache lives on ``Backend`` as *class* state, so every test
  resets it via the ``reset_tokenizer_cache`` fixture. Without that, a test
  that simulates "tiktoken missing" would poison later tests through the
  ``_tiktoken_failed`` flag.
* Backends are instantiated with ``__new__`` rather than ``__init__``:
  ``OpenRouterBackend.__init__`` requires an API key *and* mutates the
  process-global ``MODEL_ALIASES`` dict. Token counting touches neither.
"""

from __future__ import annotations

import builtins
import json
from typing import Any

import pytest

from ryu_ai.backends import Backend, GoogleBackend, OpenRouterBackend

tiktoken = pytest.importorskip("tiktoken")


@pytest.fixture(autouse=True)
def reset_tokenizer_cache():
    """Class-level encoder cache must not leak between tests."""
    Backend._tiktoken_encoder = None
    Backend._tiktoken_failed = False
    yield
    Backend._tiktoken_encoder = None
    Backend._tiktoken_failed = False


class _Bare(Backend):
    """Concrete Backend using only the inherited counting implementation."""

    def send_message(self, messages, system=None, tools_override=None) -> dict[str, Any]:
        return {"content": [], "stop_reason": "end_turn"}

    @property
    def backend_name(self) -> str:
        return "bare"


def _msgs(text: str) -> list[dict[str, Any]]:
    return [{"role": "user", "content": text}]


def _openrouter() -> OpenRouterBackend:
    return OpenRouterBackend.__new__(OpenRouterBackend)


def _google() -> GoogleBackend:
    return GoogleBackend.__new__(GoogleBackend)


# ── the tiktoken path ─────────────────────────────────────────────────────


@pytest.mark.parametrize("make", [_openrouter, _google], ids=["openrouter", "google"])
def test_estimate_matches_tiktoken_exactly(make) -> None:
    """Both backends must return the encoder's count, not the heuristic."""
    backend = make()
    msgs = _msgs("Explain the eviction scoring function in detail.")
    enc = tiktoken.get_encoding("cl100k_base")
    assert backend.count_tokens_estimate(msgs) == len(enc.encode(json.dumps(msgs)))


@pytest.mark.parametrize("make", [_openrouter, _google], ids=["openrouter", "google"])
def test_differs_from_char_heuristic(make) -> None:
    """Guards against the override silently not being wired up."""
    backend = make()
    msgs = _msgs("def score(t):\n    return 0.5 * t.age - 0.2 * len(t.content)\n" * 10)
    assert backend.count_tokens_estimate(msgs) != Backend.count_tokens_estimate(backend, msgs)


def test_corrects_undercount_on_non_ascii() -> None:
    """The heuristic under-counts CJK by ~47%; that risks real overflow."""
    backend = _openrouter()
    msgs = _msgs("日本語のトークン数を数える必要があります。" * 10)
    heuristic = Backend.count_tokens_estimate(backend, msgs)
    assert backend.count_tokens_estimate(msgs) > heuristic


def test_encoder_is_cached_across_calls() -> None:
    """get_encoding() reads a BPE table; it must not run per call."""
    backend = _openrouter()
    backend.count_tokens_estimate(_msgs("warm the cache"))
    first = Backend._tiktoken_encoder
    assert first is not None
    backend.count_tokens_estimate(_msgs("second call"))
    assert Backend._tiktoken_encoder is first


def test_empty_messages_count_is_small() -> None:
    assert _openrouter().count_tokens_estimate([]) < 10


# ── the fallback path ─────────────────────────────────────────────────────


@pytest.fixture
def no_tiktoken(monkeypatch):
    """Simulate tiktoken not being installed."""
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "tiktoken":
            raise ImportError("No module named 'tiktoken'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    Backend._tiktoken_encoder = None
    Backend._tiktoken_failed = False


@pytest.mark.parametrize("make", [_openrouter, _google], ids=["openrouter", "google"])
def test_falls_back_to_heuristic_without_tiktoken(make, no_tiktoken) -> None:
    """tiktoken is an optional extra; absence must not break counting."""
    backend = make()
    msgs = _msgs("some conversation text that needs counting")
    assert backend.count_tokens_estimate(msgs) == Backend.count_tokens_estimate(backend, msgs)


def test_missing_tiktoken_failure_is_cached(no_tiktoken) -> None:
    """Without the flag, every call would re-raise ImportError."""
    backend = _openrouter()
    backend.count_tokens_estimate(_msgs("x"))
    assert Backend._tiktoken_failed is True


def test_encode_error_falls_back(monkeypatch) -> None:
    """A broken encoder must not take down the agent loop."""

    class Boom:
        def encode(self, _text):
            raise RuntimeError("encoder exploded")

    monkeypatch.setattr(Backend, "_tiktoken_encoder", Boom())
    backend = _openrouter()
    msgs = _msgs("text")
    assert backend.count_tokens_estimate(msgs) == Backend.count_tokens_estimate(backend, msgs)


def test_no_infinite_recursion_when_tiktoken_missing(no_tiktoken) -> None:
    """Regression: count_tokens_local() must not dispatch dynamically.

    Subclasses override count_tokens_estimate() to call count_tokens_local().
    If the fallback inside count_tokens_local() calls
    self.count_tokens_estimate() instead of Backend.count_tokens_estimate(),
    the two bounce off each other and blow the stack the moment tiktoken is
    absent -- i.e. on every machine that skipped the optional extra.
    """
    backend = _openrouter()
    try:
        backend.count_tokens_estimate(_msgs("no stack overflow please"))
    except RecursionError:  # pragma: no cover - the bug this test pins
        pytest.fail("count_tokens_local() recursed via dynamic dispatch")


def test_bare_backend_still_uses_heuristic() -> None:
    """Only OpenRouter/Google opted in; the base class is unchanged."""
    backend = _Bare()
    msgs = _msgs("unchanged behaviour for other backends")
    assert backend.count_tokens_estimate(msgs) == int(len(json.dumps(msgs)) / 4 * 1.18)


def test_base_count_tokens_still_returns_none() -> None:
    """count_tokens() signals 'no provider-side counter' for these backends."""
    assert _openrouter().count_tokens(_msgs("x")) is None
    assert _google().count_tokens(_msgs("x")) is None
