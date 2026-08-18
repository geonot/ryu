"""Regression tests for OpenRouter cost extraction (v308).

THE BUG: `_openai_format_response` read cost from
``resp.x_openrouter.generation_price``. The OpenAI SDK exposes no such
attribute — ``hasattr(resp, "x_openrouter")`` is False on every response — so
the branch NEVER executed and every OpenRouter call was traced as cost=0.

Blast radius: session cost, `/cost`, `.ryu/trace` telemetry, and
`bench/model_bench.py`'s cost-per-solved-instance metric all silently read
zero. A benchmark whose headline is "$/patch" would have reported $0.00 for
every model and ranked them all as infinitely efficient.

This is the 5th confirmed instance of `instrumentation_confirms_mechanism_not_effect`:
the code LOOKED like it collected cost, and nothing ever checked that a
nonzero value came out the other end.

Verified live against the API: cost lives at ``usage.cost`` (1.07e-06 on a
10-token call), alongside ``usage.cost_details``.

No network here — these use fakes shaped like real SDK responses.
"""

from __future__ import annotations

from types import SimpleNamespace

from ryu_ai.backends import _openai_format_response


def _resp(**usage_kw):
    """Build a fake OpenAI-SDK-shaped response."""
    usage = SimpleNamespace(
        prompt_tokens=usage_kw.pop("prompt_tokens", 100),
        completion_tokens=usage_kw.pop("completion_tokens", 50),
        prompt_tokens_details=SimpleNamespace(
            cached_tokens=usage_kw.pop("cached_tokens", 0)
        ),
        **usage_kw,
    )
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                finish_reason="stop",
                message=SimpleNamespace(content="hi", tool_calls=None),
            )
        ],
        usage=usage,
    )


def test_cost_is_extracted_from_usage_cost():
    """The whole point: a real cost must survive into the result dict."""
    out = _openai_format_response(_resp(cost=1.07e-06))
    assert out["cost"]["total_cost"] == 1.07e-06


def test_cost_is_nonzero_when_provider_reports_nonzero():
    """Pins the exact failure mode: cost silently collapsing to zero."""
    out = _openai_format_response(_resp(cost=0.0042))
    assert out.get("cost", {}).get("total_cost", 0) > 0, "cost must not be zeroed"


def test_x_openrouter_attribute_is_not_relied_on():
    """The old code path read an attribute the SDK never sets.

    A response with NO `x_openrouter` (i.e. every real response) must still
    yield cost. If this fails, someone reintroduced the phantom attribute.
    """
    r = _resp(cost=9.9e-05)
    assert not hasattr(r, "x_openrouter")
    assert _openai_format_response(r)["cost"]["total_cost"] == 9.9e-05


def test_missing_cost_field_is_tolerated():
    """Non-OpenRouter OpenAI-compatible providers omit `cost` entirely.

    `_openai_format_response` is shared by CompatBackend and the Gemini
    backend, so absence must degrade gracefully rather than raise.
    """
    out = _openai_format_response(_resp())
    assert "cost" not in out
    assert out["usage"]["input_tokens"] == 100


def test_cache_read_tokens_are_reported():
    """Cached prompt tokens were also being dropped on the floor."""
    out = _openai_format_response(_resp(cost=1e-06, cached_tokens=64))
    assert out["usage"]["cache_read_tokens"] == 64


def test_zero_cost_free_model_is_preserved_not_dropped():
    """A genuinely free model reports cost=0.0 — that is DATA, not absence.

    It must round-trip as 0.0 rather than vanishing, so a free model is
    distinguishable from a provider that does not report cost at all.
    """
    out = _openai_format_response(_resp(cost=0.0))
    assert out["cost"]["total_cost"] == 0.0


# ---------------------------------------------------------------------------
# v309: in-band provider errors (HTTP 200 + choices=None)
# ---------------------------------------------------------------------------


def test_inband_provider_error_raises_classifiable_message():
    """OpenRouter reports upstream failures IN-BAND: 200 OK, choices=None.

    Indexing choices[0] raised "'NoneType' object is not subscriptable", an
    opaque crash that bench run hype1 scored as MODEL FAILURE: qwen3.8-27b
    logged 0/7 while the provider was actually returning 504. The error must
    name the provider and code so it is classifiable as infrastructure.
    """
    resp = SimpleNamespace(
        choices=None,
        model_extra={"error": {"message": "The operation was aborted", "code": 504}},
    )
    try:
        _openai_format_response(resp)
    except Exception as e:
        msg = str(e)
        assert "provider error" in msg
        assert "504" in msg
    else:
        raise AssertionError("must raise on choices=None")


def test_empty_choices_list_also_raises():
    resp = SimpleNamespace(choices=[], model_extra={})
    try:
        _openai_format_response(resp)
    except Exception as e:
        assert "provider error" in str(e)
    else:
        raise AssertionError("must raise on empty choices")


def test_bench_classifies_inband_provider_error_as_unmeasured():
    """The paired half of the fix: such a crash is NOT model incapability."""
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "bench"))
    import model_bench as mb

    class _R:
        error = "'NoneType' object is not subscriptable"
        stop_reason = "api_error"
        empty_patch = True
        timed_out = False

    assert mb.classify(_R())[0] == mb.UNMEASURED
