"""Behavioral tests for the freebie subpackage (network-free paths only).

Covers the pure logic of:
  * models.py   — dataclass serialization round-trips, unknown-key handling, __lt__
  * store.py    — JSON persistence, filtering, blacklist, session failures, helpers
  * ranker.py   — pure scorer factories and dict->model transforms (no network)

No HTTP / LLM calls are exercised here; refresh_free_models / _fetch_model_list
and the async probe pipeline are intentionally out of scope.
"""

from __future__ import annotations

import pytest

from ryu_ai.freebie import ranker
from ryu_ai.freebie.models import PROBE_VERSION, ProbeDetail, RankedFreeModel
from ryu_ai.freebie.store import FreeModelStore, _human_age, _is_text_only


def test_probe_detail_round_trip():
    pd = ProbeDetail(
        quality_raw=7.5,
        quality_responses=["a", "b"],
        ttft_ms=123.4,
        tokens_per_sec=42.0,
        output_tokens=10,
        responded=True,
        error="",
    )
    restored = ProbeDetail.from_dict(pd.to_dict())
    assert restored == pd


def test_ranked_model_round_trip_preserves_nested_probe():
    m = RankedFreeModel(
        id="meta/llama-3.1-8b:free",
        name="Llama 3.1 8B",
        context_length=8192,
        max_completion_tokens=2048,
        supports_tools=True,
        modality="text->text",
        quality_score=8.0,
        throughput_score=5.0,
        availability_score=10.0,
        composite_score=7.8,
        last_tested=1000.0,
        probe=ProbeDetail(quality_raw=8.0, tokens_per_sec=40.0, responded=True),
    )
    restored = RankedFreeModel.from_dict(m.to_dict())
    assert restored.id == m.id
    assert restored.name == m.name
    assert restored.context_length == m.context_length
    assert restored.supports_tools is True
    assert restored.composite_score == 7.8
    assert restored.probe_version == PROBE_VERSION
    assert isinstance(restored.probe, ProbeDetail)
    assert restored.probe.quality_raw == 8.0
    assert restored.probe.tokens_per_sec == 40.0
    assert restored.probe.responded is True


def test_from_dict_drops_unknown_keys():
    d = RankedFreeModel(id="x/y:free", composite_score=3.0).to_dict()
    d["bogus_unexpected_key"] = "should be ignored"
    d["another_garbage"] = 999
    restored = RankedFreeModel.from_dict(d)
    assert restored.id == "x/y:free"
    assert restored.composite_score == 3.0
    assert not hasattr(restored, "bogus_unexpected_key")


def test_ranked_model_lt_orders_by_composite():
    low = RankedFreeModel(id="low", composite_score=2.0)
    high = RankedFreeModel(id="high", composite_score=9.0)
    assert low < high
    assert not (high < low)
    assert [m.id for m in sorted([high, low])] == ["low", "high"]
    assert [m.id for m in sorted([low, high], reverse=True)] == ["high", "low"]


def _model(mid, composite=5.0, tools=False, modality="text->text"):
    return RankedFreeModel(
        id=mid,
        name=mid,
        context_length=8192,
        supports_tools=tools,
        modality=modality,
        composite_score=composite,
    )


def test_store_save_load_round_trip(tmp_path):
    path = tmp_path / "freebie_models.json"
    store = FreeModelStore(path=path)
    models = [_model("a:free", 8.0), _model("b:free", 4.0)]
    store.save(models)
    assert path.exists()

    store2 = FreeModelStore(path=path)
    store2.load()
    loaded = store2.get_all_ranked()
    assert {m.id for m in loaded} == {"a:free", "b:free"}
    assert [m.id for m in loaded] == ["a:free", "b:free"]


def test_load_missing_file_is_empty(tmp_path):
    store = FreeModelStore(path=tmp_path / "does_not_exist.json")
    store.load()
    assert store.is_empty()
    assert store.get_all_ranked() == []


def test_get_ranked_tools_required_filters(tmp_path):
    store = FreeModelStore(path=tmp_path / "s.json")
    store.save(
        [
            _model("withtools:free", 5.0, tools=True),
            _model("notools:free", 9.0, tools=False),
        ]
    )
    all_ids = [m.id for m in store.get_ranked(tools_required=False)]
    assert all_ids == ["notools:free", "withtools:free"]
    tool_ids = [m.id for m in store.get_ranked(tools_required=True)]
    assert tool_ids == ["withtools:free"]


def test_get_ranked_excludes_non_text_modality(tmp_path):
    store = FreeModelStore(path=tmp_path / "s.json")
    store.save(
        [
            _model("text:free", 5.0, modality="text->text"),
            _model("vision:free", 9.0, modality="text+image->text"),
        ]
    )
    ids = [m.id for m in store.get_ranked()]
    assert ids == ["text:free"]


def test_is_empty_and_is_stale(tmp_path):
    store = FreeModelStore(path=tmp_path / "s.json")
    assert store.is_empty() is True
    assert store.is_stale() is True
    store.save([_model("a:free", 5.0)])
    assert store.is_empty() is False
    assert store.is_stale() is False


def test_blacklist_add_check_clear_and_exclusion(tmp_path):
    store = FreeModelStore(path=tmp_path / "s.json")
    store.save([_model("bad:free", 5.0), _model("good:free", 6.0)])
    assert store.is_blacklisted("bad:free") is False

    store.blacklist_model("bad:free", "kept erroring")
    assert store.is_blacklisted("bad:free") is True
    assert store.blacklisted == {"bad:free": "kept erroring"}
    assert store.get_cached_model("bad:free") is None
    assert store.get_cached_model("good:free") is not None

    store.clear_blacklist()
    assert store.is_blacklisted("bad:free") is False
    assert store.blacklisted == {}


def test_blacklist_persists_across_save_load(tmp_path):
    path = tmp_path / "s.json"
    store = FreeModelStore(path=path)
    store.blacklist_model("bad:free", "reason")
    store.save([_model("good:free", 6.0)])

    store2 = FreeModelStore(path=path)
    store2.load()
    assert store2.is_blacklisted("bad:free") is True


def test_session_failures(tmp_path):
    store = FreeModelStore(path=tmp_path / "s.json")
    store.save([_model("a:free", 8.0), _model("b:free", 4.0)])
    assert store.session_failures == frozenset()

    store.mark_session_failure("a:free")
    assert "a:free" in store.session_failures
    assert [m.id for m in store.get_ranked()] == ["b:free"]
    assert {m.id for m in store.get_all_ranked()} == {"a:free", "b:free"}

    store.clear_session_failures()
    assert store.session_failures == frozenset()
    assert {m.id for m in store.get_ranked()} == {"a:free", "b:free"}


def test_is_text_only_helper():
    assert _is_text_only("text->text") is True
    assert _is_text_only("") is True
    assert _is_text_only("text+image->text") is False
    assert _is_text_only("text->audio") is False
    assert _is_text_only("video->text") is False


def test_human_age_helper():
    assert _human_age(30) == "30s"
    assert _human_age(120) == "2m"
    assert _human_age(7200) == "2h"
    assert _human_age(2 * 86400) == "2d"


def test_scorer_exact():
    check = ranker._exact(["foo", "bar"])
    assert check("foo and bar present") == 1.0
    assert check("only foo here") == 0.0


def test_scorer_any_of():
    check = ranker._any_of(["au", "gold"])
    assert check("the symbol is au") == 1.0
    assert check("silver") == 0.0


def test_scorer_not_contains():
    check = ranker._not_contains(bad=["wrong"], good=["right"])
    assert check("this is right") == 1.0
    assert check("this is right but also wrong") == 0.0
    assert check("nothing relevant") == 0.0


def test_scorer_number_close():
    check = ranker._number_close(42.0, tolerance=0.01)
    assert check("the answer is 42") == 1.0
    assert check("about 42.3 maybe") == 1.0
    assert check("the answer is 100") == 0.0
    assert check("no number at all") == 0.0


def test_scorer_water_jug_graduated():
    check = ranker._graduated_water_jug()
    strong = "fill 5 liter jug, pour into 3, empty the 3, leaves 4"
    assert check(strong) == 1.0
    approach = "fill 5 liter, pour into the other, empty it"
    assert check(approach) == 0.7
    partial = "pour and empty"
    assert check(partial) == 0.4
    assert check("i don't know") == 0.0


def test_scorer_paradox_graduated():
    check = ranker._graduated_paradox()
    assert check("this is a paradox due to self-reference") == 1.0
    assert check("it is a paradox") == 0.5
    assert check("it is neither true nor false") == 0.3
    assert check("the answer is true") == 0.0


def _raw(id="vendor/model:free", prompt="0", completion="0", ctx=8192, modality="text->text", supported=None):
    return {
        "id": id,
        "name": "Some Model",
        "pricing": {"prompt": prompt, "completion": completion},
        "context_length": ctx,
        "architecture": {"modality": modality},
        "supported_parameters": supported if supported is not None else [],
        "top_provider": {"max_completion_tokens": 4096},
    }


def test_is_free_accepts_zero_cost_text_model():
    assert ranker._is_free(_raw(prompt="0", completion="0")) is True


def test_is_free_rejects_paid_model():
    assert ranker._is_free(_raw(prompt="0.0005", completion="0.001")) is False


def test_is_free_rejects_multimodal():
    assert ranker._is_free(_raw(modality="text+image->text")) is False


def test_is_free_rejects_tiny_context():
    assert ranker._is_free(_raw(ctx=1024)) is False


def test_is_free_rejects_blocklisted_vendor():
    assert ranker._is_free(_raw(id="huggingface:foo:free")) is False


def test_raw_to_base_maps_fields():
    m = ranker._raw_to_base(_raw(id="vendor/model:free", ctx=16384, supported=["tools", "temperature"]))
    assert isinstance(m, RankedFreeModel)
    assert m.id == "vendor/model:free"
    assert m.context_length == 16384
    assert m.supports_tools is True
    assert m.modality == "text->text"
    assert m.max_completion_tokens == 4096
    assert m.probe_version == PROBE_VERSION


def test_raw_to_base_no_tools():
    m = ranker._raw_to_base(_raw(supported=["temperature"]))
    assert m.supports_tools is False


def test_rank_without_probe_sets_ctx_proxy_and_sorts():
    raws = [
        _raw(id="small:free", ctx=4096),
        _raw(id="big:free", ctx=16384),
    ]
    ranked = ranker._rank_without_probe(raws)
    assert [m.id for m in ranked] == ["big:free", "small:free"]
    assert ranked[0].composite_score == 5.0
    assert ranked[1].composite_score == 1.25
    assert ranked[0].quality_score == 0.0
    assert ranked[0].availability_score == 0.0


def test_apply_scores_unresponsive_is_all_zero():
    m = RankedFreeModel(id="x:free")
    detail = ProbeDetail(responded=False, quality_raw=9.0, tokens_per_sec=80.0)
    ranker._apply_scores(m, detail)
    assert m.quality_score == 0.0
    assert m.throughput_score == 0.0
    assert m.availability_score == 0.0
    assert m.composite_score == 0.0


def test_apply_scores_composite_formula():
    m = RankedFreeModel(id="x:free")
    detail = ProbeDetail(responded=True, quality_raw=8.0, tokens_per_sec=80.0)
    ranker._apply_scores(m, detail)
    assert m.availability_score == 10.0
    assert m.quality_score == 8.0
    assert m.throughput_score == 10.0
    assert m.composite_score == 8.8


def test_apply_scores_clamps_quality_and_throughput():
    m = RankedFreeModel(id="x:free")
    detail = ProbeDetail(responded=True, quality_raw=15.0, tokens_per_sec=500.0)
    ranker._apply_scores(m, detail)
    assert m.quality_score == 10.0
    assert m.throughput_score == 10.0
    assert m.composite_score == 10.0


# ── v343 hardening: cooldown, account errors, token clamp ──────────────────


def test_session_failure_is_a_cooldown_not_a_ban(tmp_path, monkeypatch):
    import ryu_ai.freebie.store as st

    now = [1000.0]
    monkeypatch.setattr(st.time, "time", lambda: now[0])
    store = FreeModelStore(path=tmp_path / "s.json")
    store.save([_model("a:free", 8.0), _model("b:free", 4.0)])
    cd = store.mark_session_failure("a:free")
    assert cd == st.COOLDOWN_BASE
    assert [m.id for m in store.get_ranked()] == ["b:free"]
    assert store.next_retry_in() == pytest.approx(cd)
    now[0] += cd + 1
    assert [m.id for m in store.get_ranked()] == ["a:free", "b:free"]
    # second strike doubles
    assert store.mark_session_failure("a:free") == 2 * st.COOLDOWN_BASE
    store.mark_success("a:free")
    assert "a:free" not in store.session_failures
    assert store.mark_session_failure("a:free") == st.COOLDOWN_BASE


def test_cooldown_is_capped(tmp_path):
    import ryu_ai.freebie.store as st

    store = FreeModelStore(path=tmp_path / "s.json")
    for _ in range(20):
        cd = store.mark_session_failure("x:free")
    assert cd == st.COOLDOWN_MAX


def test_persistent_blacklist_excluded_from_ranked(tmp_path):
    store = FreeModelStore(path=tmp_path / "s.json")
    store.save([_model("a:free", 8.0), _model("b:free", 4.0)])
    store.blacklist_model("a:free", "dead")
    assert [m.id for m in store.get_ranked()] == ["b:free"]


def test_account_errors_abort_model_errors_advance():
    from ryu_ai.freebie.client import _is_account_error

    assert _is_account_error(401, "x") and _is_account_error(402, "x")
    assert _is_account_error(0, "Insufficient credits")
    for code, msg in [(404, "No endpoints found"), (400, "tools not supported"), (429, "rate"), (503, "down")]:
        assert not _is_account_error(code, msg)


def test_max_tokens_clamped_to_model_cap():
    from ryu_ai.freebie.client import _clamp_tokens

    m = _model("a:free", 8.0)
    m.max_completion_tokens = 8192
    assert _clamp_tokens(64000, m) == 8192
    assert _clamp_tokens(2048, m) == 2048
    m.max_completion_tokens = 0
    assert _clamp_tokens(64000, m) == 64000


def test_waterfall_skips_delisted_model(tmp_path, monkeypatch):
    """A 404'd (retired) model in a stale ranking must not kill the waterfall."""
    import httpx

    from ryu_ai.freebie.client import FreebieClient

    store = FreeModelStore(path=tmp_path / "s.json")
    store.save([_model("gone:free", 9.0), _model("ok:free", 5.0)])
    seen = []

    def post(url, json, headers, timeout):
        seen.append((json["model"], json["max_tokens"]))
        if json["model"] == "gone:free":
            return httpx.Response(404, text="No endpoints found", request=httpx.Request("POST", url))
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "hi"}, "finish_reason": "stop"}], "usage": {}},
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr(httpx, "post", post)
    c = FreebieClient("k", store=store)
    out = c.complete([{"role": "user", "content": "x"}])
    assert out["model_used"] == "ok:free"
    assert [s[0] for s in seen] == ["gone:free", "ok:free"]
    assert "gone:free" in store.session_failures


def test_waterfall_aborts_on_out_of_credit(tmp_path, monkeypatch):
    import httpx

    from ryu_ai.freebie.client import FreebieClient

    store = FreeModelStore(path=tmp_path / "s.json")
    store.save([_model("a:free", 9.0), _model("b:free", 5.0)])
    calls = []

    def post(url, json, headers, timeout):
        calls.append(json["model"])
        return httpx.Response(402, text="no credit", request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx, "post", post)
    with pytest.raises(RuntimeError, match="402"):
        FreebieClient("k", store=store).complete([{"role": "user", "content": "x"}])
    assert calls == ["a:free"]
