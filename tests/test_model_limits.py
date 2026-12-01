"""Per-model context/output ceilings.

THE BUG CLASS: the token budget was two global numbers
(``max_context_token_count`` / ``max_response_token_count`` / ``max_tokens``)
with no relationship to the model actually answering. Every model inherited
whatever was typed once, so a 128k model could be run with a 200k window and a
64k output cap -- both of which the provider rejects, the second one outright.

The contract pinned here:
  * ceilings clamp the budget DOWN, and never raise it;
  * the clamp is re-derived from the operator's base on every model switch, so
    moving to a bigger model restores headroom (no one-way ratchet);
  * an unknown model is left alone AND reported as unknown;
  * the reservation can never swallow the window, even for an unknown model.
"""

from __future__ import annotations

from ryu_ai.config import Config
from ryu_ai.limits import (
    KNOWN_LIMITS,
    MIN_USABLE_WINDOW,
    ModelLimit,
    apply_limits,
    budget_report,
    lookup,
    resolve_limit,
)


def _cfg(ctx: int = 200_000, reserved: int = 64_000, max_tokens: int = 64_000) -> Config:
    cfg = Config()
    cfg.max_context_token_count = ctx
    cfg.max_response_token_count = reserved
    cfg.max_tokens = max_tokens
    return cfg


# --------------------------------------------------------------------------
# Lookup
# --------------------------------------------------------------------------


def test_lookup_is_longest_prefix_not_first_match():
    """``deepseek-v4-1-flash-1017-ultrafast`` caps at 131k output while the
    plain ``-1017`` allows 262k. First-match would hand the ultrafast variant
    the larger cap, which is the unsafe direction."""
    assert lookup("deepseek-v4-1-flash-1017-ultrafast").max_output == 131_072
    assert lookup("deepseek-v4-1-flash-1017").max_output == 262_144


def test_lookup_is_case_insensitive_and_unknown_is_none():
    assert lookup("DeepSeek-V4-1-Flash-1017") is not None
    assert lookup("some-model-nobody-published") is None
    assert lookup("") is None


def test_limits_are_plausible():
    """A guard on the table itself: output can never exceed context, and no
    entry may be zero -- a zero would silently mean 'unconstrained' downstream."""
    for name, limit in KNOWN_LIMITS.items():
        assert limit.context > 0, name
        assert limit.max_output > 0, name
        assert limit.max_output <= limit.context, name


def test_resolve_prefers_live_catalogue_over_the_table():
    class _M:
        id = "vendor/model"
        context_length = 300_000
        max_completion_tokens = 9_000

    class _Reg:
        models = {_M.id: _M}

        def get(self, _mid):
            return None  # exact miss -> prefix path

    limit = resolve_limit("openrouter", "vendor/model-v2", _Reg())
    assert limit.context == 300_000 and limit.max_output == 9_000
    assert limit.source == "live catalogue"


# --------------------------------------------------------------------------
# Clamping
# --------------------------------------------------------------------------


def test_the_model_window_BECOMES_the_budget():
    """The point of the whole module: a 1M model is budgeted at 1M, not at
    whatever number was typed into config.yml once. Clamping *down to* the
    config value left 1M models evicting at 78% of a fifth of their capacity."""
    cfg = _cfg()
    notes = apply_limits(cfg, lookup("deepseek-v4-1-flash-1017"))
    assert cfg.max_context_token_count == 1_000_000
    assert any("raised" in n for n in notes)
    # Output is not raised: 64k < the 262k the model can emit, so we keep asking
    # for 64k. Spare output capacity is not a reason to request more.
    assert cfg.max_tokens == 64_000
    assert cfg.max_response_token_count == 64_000


def test_the_window_lowers_to_a_smaller_model_and_back():
    """No one-way ratchet: 1M -> 128k -> 1M."""
    cfg = _cfg()
    apply_limits(cfg, lookup("deepseek-v4-1-flash-1017"))
    assert cfg.max_context_token_count == 1_000_000
    apply_limits(cfg, lookup("venice-uncensored-1-2"))
    assert cfg.max_context_token_count == 128_000
    apply_limits(cfg, lookup("deepseek-v4-1-flash-1017"))
    assert cfg.max_context_token_count == 1_000_000


def test_small_context_model_lowers_the_window():
    cfg = _cfg()
    apply_limits(cfg, lookup("venice-uncensored-1-2"))
    assert cfg.max_context_token_count == 128_000
    # 8k output ceiling on that model: both the reservation and the request cap.
    assert cfg.max_response_token_count == 8_192
    assert cfg.max_tokens == 8_192


def test_output_cap_is_clamped_independently_of_context():
    """A model can share a large window but advertise a small output cap."""
    cfg = _cfg()
    apply_limits(cfg, ModelLimit(1_000_000, 16_384, "test"))
    assert cfg.max_context_token_count == 1_000_000  # window raised to the model
    assert cfg.max_tokens == 16_384


def test_output_cap_applies_when_catalogue_has_no_window():
    """An entry with only max_completion_tokens must still clamp max_tokens."""
    from types import SimpleNamespace as NS

    reg = NS(get=lambda k: NS(context_length=0, max_completion_tokens=16384), models={})
    cfg = _cfg(max_tokens=64_000)
    apply_limits(cfg, resolve_limit("openrouter", "x/y", reg))
    assert cfg.max_tokens == 16384
    assert cfg.max_context_token_count == 200_000


def test_normalise_keeps_variant_suffix_and_strips_backend_prefix():
    from ryu_ai.limits import _normalise

    assert _normalise("qwen3-coder:free") == "qwen3-coder:free"
    assert _normalise("venice:deepseek-v4") == "deepseek-v4"
    assert lookup("gpt-4o:extended") == lookup("gpt-4o") is not None


def test_apply_model_limits_docstring_matches_raise_behaviour():
    from ryu_ai.core import Ryu

    doc = Ryu._apply_model_limits.__doc__ or ""
    assert "Only ever lowers" not in doc and "raised or lowered" in doc


def test_unknown_model_is_left_alone():
    cfg = _cfg()
    assert apply_limits(cfg, None) == []
    assert (cfg.max_context_token_count, cfg.max_tokens) == (200_000, 64_000)
    assert "unknown" in " ".join(budget_report(cfg, None))


def test_reservation_cannot_swallow_the_window_even_when_the_model_is_unknown():
    """Regression: the sanity guard used to sit inside ``if limit is not None``,
    so the unknown-model path -- the common one -- could keep a 64k reservation
    on a 10k window, leaving a negative usable budget for eviction to divide by.
    """
    cfg = _cfg(ctx=10_000, reserved=64_000, max_tokens=64_000)
    notes = apply_limits(cfg, None)
    assert notes and cfg.max_response_token_count < cfg.max_context_token_count
    usable = cfg.max_context_token_count - cfg.max_response_token_count
    assert usable > 0
    assert any("too small" in n for n in notes)


def test_usable_window_floor_is_respected_for_a_normal_model():
    """A reservation huge relative to a known window shrinks, and the result
    clears the minimum usable window whenever the model is big enough for it."""
    cfg = _cfg(ctx=200_000, reserved=199_000, max_tokens=64_000)
    apply_limits(cfg, ModelLimit(200_000, 64_000, "test"))
    assert cfg.max_context_token_count - cfg.max_response_token_count >= MIN_USABLE_WINDOW


# --------------------------------------------------------------------------
# Wiring: the budget follows the model
# --------------------------------------------------------------------------


def _ryu_with_limits(tmp_path, monkeypatch, model="deepseek-v4-1-flash-1017", ctx_yaml=""):
    import textwrap

    from ryu_ai.core import Ryu

    home = tmp_path / "home"
    (home / ".ryu").mkdir(parents=True)
    (home / ".ryu" / "config.yml").write_text(
        textwrap.dedent(
            f"""
            log_level: ERROR
            backend: venice
            model: {model}
{ctx_yaml}
            max_response_token_count: 64000
            max_tokens: 64000
            default_package: ""
            compat_api_keys:
              venice: VENICE_ADMIN_KEY_test
            """
        )
    )
    monkeypatch.setattr("pathlib.Path.home", lambda: home)
    monkeypatch.chdir(tmp_path)
    return Ryu(allow_user_input=False)


def test_construction_clamps_to_the_active_model(tmp_path, monkeypatch):
    ryu = _ryu_with_limits(tmp_path, monkeypatch, model="venice-uncensored-1-2")
    assert ryu.config.max_context_token_count == 128_000
    assert ryu.config.max_tokens == 8_192


def test_switching_model_derives_the_window_each_time(tmp_path, monkeypatch):
    """The window is re-derived from the model on every switch: 1M -> 128k -> 1M.
    Deriving from the previous value rather than the base would ratchet it down.

    The fixture sets no ``max_context_token_count`` on purpose: the value this
    test overrides must be the *inherited default*, which is the stale leftover
    the rule is about. An explicit operator ceiling is a different case and has
    its own test below.
    """
    ryu = _ryu_with_limits(tmp_path, monkeypatch)
    assert ryu.config.max_context_token_count == 1_000_000

    out = ryu._cmd_model("uncensored")  # -> venice-uncensored-1-2 (128k / 8k out)
    assert ryu.config.max_context_token_count == 128_000
    assert ryu.config.max_tokens == 8_192
    assert "budget:" in out

    ryu._cmd_model("deepseek-v4-1-flash-1017")
    assert ryu.config.max_context_token_count == 1_000_000, "window was not restored"
    assert ryu.config.max_tokens == 64_000


def test_explicit_smaller_window_is_a_cost_ceiling_not_a_leftover(tmp_path, monkeypatch):
    """An operator who WRITES 200k next to a 1M model is buying a smaller bill,
    not leaving a stale number behind. Raising it here spent ~6.9x the context
    per request: every turn re-paid a prefix the operator had already capped."""
    ryu = _ryu_with_limits(
        tmp_path, monkeypatch, ctx_yaml="            max_context_token_count: 200000"
    )
    assert ryu.config.max_context_token_count == 200_000
    assert "kept at 200,000" in ryu._limit_notes()


def test_package_max_tokens_becomes_the_new_base(tmp_path, monkeypatch):
    """A package's explicit max_tokens is an operator choice, so it must not be
    immediately clamped back to the previous base on the next re-derive."""
    from ryu_ai.config import Package

    ryu = _ryu_with_limits(tmp_path, monkeypatch)
    ryu._apply_package(Package(name="small", max_tokens=4_096))
    assert ryu.config.max_tokens == 4_096
    ryu._apply_model_limits()
    assert ryu.config.max_tokens == 4_096
