"""Behavioral tests for the freebie subpackage (network-free paths only).

Covers the pure logic of:
  * models.py   — dataclass serialization round-trips, unknown-key handling, __lt__
  * store.py    — JSON persistence, filtering, blacklist, session failures, helpers
  * ranker.py   — pure scorer factories and dict->model transforms (no network)

No HTTP / LLM calls are exercised here; refresh_free_models / _fetch_model_list
and the async probe pipeline are intentionally out of scope.
"""

from __future__ import annotations

from ryu_ai.freebie.models import PROBE_VERSION, ProbeDetail, RankedFreeModel
from ryu_ai.freebie.store import FreeModelStore, _human_age, _is_text_only
from ryu_ai.freebie import ranker


# ──────────────────────────────────────────────────────────────────────────
# models.py
# ──────────────────────────────────────────────────────────────────────────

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
    # All top-level fields preserved.
    assert restored.id == m.id
    assert restored.name == m.name
    assert restored.context_length == m.context_length
    assert restored.supports_tools is True
    assert restored.composite_score == 7.8
    assert restored.probe_version == PROBE_VERSION
    # Nested probe preserved as a ProbeDetail, not a raw dict.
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
    # __lt__ compares composite_score: low < high.
    assert low < high
    assert not (high < low)
    # Ascending sort puts lowest first; reverse puts highest first.
    assert [m.id for m in sorted([high, low])] == ["low", "high"]
    assert [m.id for m in sorted([low, high], reverse=True)] == ["high", "low"]


# ──────────────────────────────────────────────────────────────────────────
# store.py
# ──────────────────────────────────────────────────────────────────────────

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

    # Fresh store loads the same data back.
    store2 = FreeModelStore(path=path)
    store2.load()
    loaded = store2.get_all_ranked()
    assert {m.id for m in loaded} == {"a:free", "b:free"}
    # get_all_ranked sorts best-first by composite.
    assert [m.id for m in loaded] == ["a:free", "b:free"]


def test_load_missing_file_is_empty(tmp_path):
    store = FreeModelStore(path=tmp_path / "does_not_exist.json")
    store.load()
    assert store.is_empty()
    assert store.get_all_ranked() == []


def test_get_ranked_tools_required_filters(tmp_path):
    store = FreeModelStore(path=tmp_path / "s.json")
    store.save([
        _model("withtools:free", 5.0, tools=True),
        _model("notools:free", 9.0, tools=False),
    ])
    # tools_required=False returns all (best-first by composite).
    all_ids = [m.id for m in store.get_ranked(tools_required=False)]
    assert all_ids == ["notools:free", "withtools:free"]
    # tools_required=True keeps only tool-capable models.
    tool_ids = [m.id for m in store.get_ranked(tools_required=True)]
    assert tool_ids == ["withtools:free"]


def test_get_ranked_excludes_non_text_modality(tmp_path):
    store = FreeModelStore(path=tmp_path / "s.json")
    store.save([
        _model("text:free", 5.0, modality="text->text"),
        _model("vision:free", 9.0, modality="text+image->text"),
    ])
    ids = [m.id for m in store.get_ranked()]
    assert ids == ["text:free"]  # multimodal filtered out


def test_is_empty_and_is_stale(tmp_path):
    store = FreeModelStore(path=tmp_path / "s.json")
    # Fresh, unpopulated store.
    assert store.is_empty() is True
    assert store.is_stale() is True  # empty is considered stale
    # After saving, not empty; freshly saved is not stale.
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
    # Blacklisted model excluded from get_cached_model.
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
    # Session-failed model excluded from get_ranked but present in get_all_ranked.
    assert [m.id for m in store.get_ranked()] == ["b:free"]
    assert {m.id for m in store.get_all_ranked()} == {"a:free", "b:free"}

    store.clear_session_failures()
    assert store.session_failures == frozenset()
    assert {m.id for m in store.get_ranked()} == {"a:free", "b:free"}


def test_is_text_only_helper():
    assert _is_text_only("text->text") is True
    assert _is_text_only("") is True  # empty defaults to text->text
    assert _is_text_only("text+image->text") is False
    assert _is_text_only("text->audio") is False
    assert _is_text_only("video->text") is False


def test_human_age_helper():
    assert _human_age(30) == "30s"
    assert _human_age(120) == "2m"
    assert _human_age(7200) == "2h"
    assert _human_age(2 * 86400) == "2d"


# ──────────────────────────────────────────────────────────────────────────
# ranker.py — pure scorers (note: matching is case-sensitive substring)
# ──────────────────────────────────────────────────────────────────────────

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
    assert check("this is right but also wrong") == 0.0  # bad token vetoes
    assert check("nothing relevant") == 0.0  # no good token


def test_scorer_number_close():
    check = ranker._number_close(42.0, tolerance=0.01)
    assert check("the answer is 42") == 1.0
    assert check("about 42.3 maybe") == 1.0  # within 0.01*42 = 0.42 tolerance
    assert check("the answer is 100") == 0.0
    assert check("no number at all") == 0.0


def test_scorer_water_jug_graduated():
    check = ranker._graduated_water_jug()
    # Strong solution: fill 5, pour, empty, and final answer 4 → 1.0
    strong = "fill 5 liter jug, pour into 3, empty the 3, leaves 4"
    assert check(strong) == 1.0
    # Approach without the '4' answer: 3 matches but no has_4 → 0.7
    approach = "fill 5 liter, pour into the other, empty it"
    assert check(approach) == 0.7
    # Two concepts only → 0.4
    partial = "pour and empty"
    assert check(partial) == 0.4
    # Nothing → 0.0
    assert check("i don't know") == 0.0


def test_scorer_paradox_graduated():
    check = ranker._graduated_paradox()
    # paradox + good explanation → 1.0
    assert check("this is a paradox due to self-reference") == 1.0
    # paradox alone → 0.5
    assert check("it is a paradox") == 0.5
    # 'neither' without paradox → 0.3
    assert check("it is neither true nor false") == 0.3
    # nothing → 0.0
    assert check("the answer is true") == 0.0


# ──────────────────────────────────────────────────────────────────────────
# ranker.py — pure transforms
# ──────────────────────────────────────────────────────────────────────────

def _raw(id="vendor/model:free", prompt="0", completion="0", ctx=8192,
         modality="text->text", supported=None):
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
    assert ranker._is_free(_raw(ctx=1024)) is False  # below 2048 minimum


def test_is_free_rejects_blocklisted_vendor():
    assert ranker._is_free(_raw(id="huggingface:foo:free")) is False


def test_raw_to_base_maps_fields():
    m = ranker._raw_to_base(_raw(
        id="vendor/model:free", ctx=16384, supported=["tools", "temperature"]
    ))
    assert isinstance(m, RankedFreeModel)
    assert m.id == "vendor/model:free"
    assert m.context_length == 16384
    assert m.supports_tools is True  # "tools" in supported_parameters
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
    # Bigger context → higher composite (ctx proxy), sorted best-first.
    assert [m.id for m in ranked] == ["big:free", "small:free"]
    # Biggest model: ctx_score = (16384/16384)*10 = 10; composite = 10*0.5 = 5.0
    assert ranked[0].composite_score == 5.0
    # Smaller: (4096/16384)*10 = 2.5; composite = 1.25
    assert ranked[1].composite_score == 1.25
    # quality/throughput/availability are all zero in the no-probe path.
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
    # responded; quality 8.0; tps 80 == _MAX_TOKENS_PER_SEC → throughput 10.0
    detail = ProbeDetail(responded=True, quality_raw=8.0, tokens_per_sec=80.0)
    ranker._apply_scores(m, detail)
    assert m.availability_score == 10.0
    assert m.quality_score == 8.0
    assert m.throughput_score == 10.0
    # composite = 8.0*0.60 + 10.0*0.20 + 10.0*0.20 = 4.8 + 2.0 + 2.0 = 8.8
    assert m.composite_score == 8.8


def test_apply_scores_clamps_quality_and_throughput():
    m = RankedFreeModel(id="x:free")
    # quality_raw > 10 clamps to 10; tps > ceiling clamps to 10 throughput.
    detail = ProbeDetail(responded=True, quality_raw=15.0, tokens_per_sec=500.0)
    ranker._apply_scores(m, detail)
    assert m.quality_score == 10.0
    assert m.throughput_score == 10.0
    # composite = 10*0.6 + 10*0.2 + 10*0.2 = 10.0
    assert m.composite_score == 10.0
