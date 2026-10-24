"""Regression tests for ryu_ai/modelrank.py and bench/model_bench.py.

Every test here pins a defect that was FOUND IN THE BUILD at v307 by
disbelieving the tool's own output. All three are instances of the recurring
`instrumentation_confirms_mechanism_not_effect` bug class, so they are pinned
rather than trusted:

1. Impossible throughput (6799 tok/s) — TTFT measured at first *content*
   delta while completion_tokens counted reasoning tokens, so numerator and
   denominator covered different spans.
2. An unmeasured (HTTP 429) model ranked 6th/12 BY VALUE, i.e. a failure
   scoring as "cheap".
3. Measurement is TRI-STATE: a model can answer the speed probe while every
   tool call 429s, and printing "Cap 0.0" beside a real tok/s reads as
   "scored zero" rather than "never measured".

No network is exercised; only pure scoring/formatting logic.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

from ryu_ai import modelrank as mr

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "bench"))


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _measured(model_id: str = "good/m", **kw) -> mr.RankedModel:
    """A fully-probed model: both batteries ran to completion."""
    m = mr.RankedModel(
        id=model_id,
        responded=True,
        tool_calls_total=len(mr._TOOL_BATTERY),
        tool_calls_ok=len(mr._TOOL_BATTERY),
        quality_probes_ok=len(mr._QUALITY_BATTERY),
        tokens_per_sec=kw.pop("tokens_per_sec", 100.0),
        cost_per_probe=kw.pop("cost_per_probe", 0.0008),
    )
    m.tool_score = 10.0
    m.quality_score = 10.0
    for k, v in kw.items():
        setattr(m, k, v)
    mr._finalise(m)
    return m


# ---------------------------------------------------------------------------
# defect 2 + 3: unmeasured must be unrankable, not "zero"
# ---------------------------------------------------------------------------


def test_partial_probe_is_unmeasured_not_zero_scored():
    """Speed probe OK but every tool call 429'd => UNMEASURED, not 0.0.

    This is the real qwen3.8-27b case. `responded` was True because the
    streaming probe returned, but tool_calls_total was 0.
    """
    m = mr.RankedModel(
        id="qwen/qwen3.8-27b",
        responded=True,
        tool_calls_total=0,
        quality_probes_ok=len(mr._QUALITY_BATTERY),
        tokens_per_sec=29.2,
        cost_per_probe=0.0015,
        error="HTTP 429: Provider returned error",
    )
    m.quality_score = 5.0
    mr._finalise(m)

    assert m.capability_measured is False
    assert m.capability == 0.0
    assert m.value == 0.0
    assert any("unmeasured" in n for n in m.notes)


def test_full_probe_is_measured():
    m = _measured()
    assert m.capability_measured is True
    assert m.capability == 10.0
    assert m.value > 0


def test_incomplete_quality_battery_is_unmeasured():
    """Partial quality coverage must not yield a capability score."""
    m = mr.RankedModel(
        id="half/m",
        responded=True,
        tool_calls_total=len(mr._TOOL_BATTERY),
        tool_calls_ok=3,
        quality_probes_ok=1,  # only 1 of 4 quality probes returned
        tokens_per_sec=50.0,
        cost_per_probe=0.001,
    )
    m.tool_score = 10.0
    m.quality_score = 2.5
    mr._finalise(m)
    assert m.capability_measured is False
    assert m.capability == 0.0


def test_unmeasured_sorts_last_under_every_ordering():
    """Including price — where a cheap failure would otherwise LEAD the table."""
    dead = mr.RankedModel(
        id="dead/m", responded=False, tool_calls_total=0, error="HTTP 429", cost_per_probe=0.0
    )
    mr._finalise(dead)
    live = _measured("live/m")

    for sort in ("capability", "value", "speed", "price"):
        table = mr.format_table([dead, live], sort)
        rows = [ln for ln in table.splitlines() if "/m" in ln and ln.strip()[0].isdigit()]
        assert "live/m" in rows[0], f"{sort}: measured model should rank first"
        assert "UNMEASURED" in rows[1], f"{sort}: unmeasured model should rank last"


def test_unmeasured_row_prints_dashes_never_zero():
    """A zero is a score. Absence of measurement is not a score."""
    m = mr.RankedModel(
        id="qwen/qwen3.8-27b",
        responded=True,
        tool_calls_total=0,
        quality_probes_ok=0,
        tokens_per_sec=29.2,
        error="HTTP 429",
    )
    mr._finalise(m)
    row = next(ln for ln in mr.format_table([m]).splitlines() if "qwen" in ln)

    assert "UNMEASURED" in row
    assert "0.0" not in row.split("qwen/qwen3.8-27b")[1].split("29.2")[0]
    assert "29.2" in row, "a real measured tok/s should still be shown"


# ---------------------------------------------------------------------------
# defect 1: throughput accounting
# ---------------------------------------------------------------------------


def test_stale_record_is_not_reported_as_unmeasured(tmp_path):
    """A record from an older probe version is STALE, not a model failure.

    Found at v307: the cache was written before `capability_measured` existed,
    so every legacy record deserialised to False and the table rendered the
    whole ranking as UNMEASURED — stale data silently libelling the models.
    Stale is a third state: measured correctly under older rules, but with
    numbers not comparable to current ones.
    """
    import json

    old = _measured("old/m")
    payload = old.to_dict()
    payload["probe_version"] = "0"  # predates current semantics
    p = tmp_path / "ranks.json"
    p.write_text(json.dumps({"fetched_at": 0, "models": [payload]}))

    loaded = mr.load(p)
    assert len(loaded) == 1
    m = loaded[0]
    assert m.stale is True
    assert m.capability_measured is False, "stale data must not pass as measured"

    row = next(ln for ln in mr.format_table(loaded).splitlines() if "old/m" in ln)
    assert "STALE" in row
    assert "UNMEASURED" not in row, "stale must not be reported as model failure"


def test_current_version_record_is_not_stale(tmp_path):
    import json

    m = _measured("cur/m")
    p = tmp_path / "ranks.json"
    p.write_text(json.dumps({"fetched_at": 0, "models": [m.to_dict()]}))
    loaded = mr.load(p)[0]
    assert loaded.stale is False
    assert loaded.capability_measured is True


def test_speed_score_saturates_at_ceiling():
    """Speed cannot exceed 10/10; guards against the 6799 tok/s explosion."""
    fast = _measured("fast/m", tokens_per_sec=99999.0)
    assert fast.speed_score == 10.0


def test_capability_excludes_speed():
    """A fast model that cannot call tools is useless for an agent loop.

    Averaging speed into capability would hide exactly that, so capability
    must be tool+quality only.
    """
    m = mr.RankedModel(
        id="fast_dumb/m",
        responded=True,
        tool_calls_total=len(mr._TOOL_BATTERY),
        tool_calls_ok=0,
        quality_probes_ok=len(mr._QUALITY_BATTERY),
        tokens_per_sec=900.0,
        cost_per_probe=0.001,
    )
    m.tool_score = 0.0
    m.quality_score = 10.0
    mr._finalise(m)
    assert m.capability == 5.0
    assert m.speed_score == 10.0  # fast...
    assert m.capability < 10.0  # ...but that buys it nothing


def test_ttft_starts_on_reasoning_tokens_not_content():
    """The v307 fix: reasoning deltas must start the TTFT clock.

    Pinned at source level because the bug lived in stream accounting, and a
    unit test cannot easily replay an SSE stream. If this assertion fails,
    someone reverted the fix and throughput will silently explode again.
    """
    import inspect

    src = inspect.getsource(mr._chat)
    assert 'delta.get("reasoning")' in src
    assert "reasoning_content" in src
    assert "if (thinking or piece) and ttft is None" in src


# ---------------------------------------------------------------------------
# scoring invariants
# ---------------------------------------------------------------------------


def test_advertised_tools_but_failed_verification_is_flagged():
    """supports_tools is advertised metadata; this module verifies it."""
    m = mr.RankedModel(
        id="liar/m",
        responded=True,
        advertised_tools=True,
        tool_calls_total=len(mr._TOOL_BATTERY),
        tool_calls_ok=1,
        quality_probes_ok=len(mr._QUALITY_BATTERY),
        tokens_per_sec=50.0,
        cost_per_probe=0.001,
    )
    m.tool_score = 3.33
    m.quality_score = 10.0
    mr._finalise(m)
    assert any("advertises tools" in n for n in m.notes)


def test_value_is_capability_per_cost():
    cheap = _measured("cheap/m", cost_per_probe=0.0008)
    pricey = _measured("pricey/m", cost_per_probe=0.008)
    assert cheap.value > pricey.value
    # and the inputs remain visible alongside the derived number
    assert cheap.capability == pricey.capability == 10.0


def test_round_trip_serialisation():
    m = _measured()
    assert mr.RankedModel.from_dict(m.to_dict()) == m


def test_default_candidates_span_price_range():
    """The set must include a frontier anchor; a cheap model scoring 10/10
    is uninterpretable without a known-good ceiling on the same battery."""
    ids = mr.DEFAULT_CANDIDATES
    assert len(ids) == 12
    assert any("claude" in i for i in ids)
    assert any("deepseek-v4-flash" in i for i in ids)
    assert any("qwen3.8" in i for i in ids)


# ---------------------------------------------------------------------------
# bench/model_bench.py — the same tri-state lesson, carried forward
# ---------------------------------------------------------------------------


@dataclass
class _Res:
    error: str = ""
    stop_reason: str = ""
    empty_patch: bool = False
    timed_out: bool = False


def test_bench_classifies_infra_failure_as_unmeasured():
    """Rate limits and setup errors are NOT model incapability."""
    import model_bench as mb

    for res in (
        _Res(error="HTTP 429: Provider returned error"),
        _Res(error="setup: clone failed"),
        _Res(error="upstream overloaded"),
        _Res(stop_reason="503"),
        _Res(timed_out=True),
    ):
        bucket, _ = mb.classify(res)
        assert bucket == mb.UNMEASURED, res


def test_bench_classifies_empty_patch_as_failure():
    import model_bench as mb

    assert mb.classify(_Res(empty_patch=True))[0] == mb.FAILED
    assert mb.classify(_Res(empty_patch=False))[0] == mb.SOLVED


def test_bench_excludes_unmeasured_from_rate_denominator():
    """A model whose every run 429'd has NO rate — not a damning 0%."""
    import model_bench as mb

    recs = [
        {"model": "rl/m", "rep": 0, "bucket": mb.UNMEASURED, "reason": "429", "cost_usd": 0}
        for _ in range(3)
    ]
    out = mb.summarise(recs)
    assert "NO GRADEABLE RUNS" in out
    assert "0%" not in out


def test_bench_rate_uses_gradeable_runs_only():
    import model_bench as mb

    recs = [
        {"model": "m", "rep": 0, "bucket": mb.SOLVED, "cost_usd": 0.01, "api_calls": 5, "wall_s": 30},
        {"model": "m", "rep": 0, "bucket": mb.FAILED, "cost_usd": 0.01, "api_calls": 5, "wall_s": 30},
        {"model": "m", "rep": 0, "bucket": mb.UNMEASURED, "cost_usd": 0.0, "api_calls": 0, "wall_s": 1},
    ]
    out = mb.summarise(recs)
    assert "1/2" in out and "50%" in out  # unmeasured run excluded


def test_bench_spread_is_na_without_repeats():
    """A single run cannot distinguish model effect from sampling noise."""
    import model_bench as mb

    recs = [{"model": "m", "rep": 0, "bucket": mb.SOLVED, "cost_usd": 0.01, "api_calls": 1, "wall_s": 5}]
    assert "n/a" in mb.summarise(recs, repeats=1)


# ---------------------------------------------------------------------------
# price_index / cheapest — the replacement for the deleted Provider price table
# ---------------------------------------------------------------------------


def _priced(model_id: str, price_in: float, price_out: float, tools: bool = True) -> mr.RankedModel:
    return mr.RankedModel(
        id=model_id,
        price_in=price_in,
        price_out=price_out,
        advertised_tools=tools,
        responded=True,
    )


def test_cheapest_sorts_by_input_price():
    models = [
        _priced("a/expensive", 5.0, 20.0),
        _priced("b/cheap", 0.3, 1.2),
        _priced("c/mid", 1.0, 3.0),
    ]
    assert [m.id for m in mr.cheapest(models=models)] == ["b/cheap", "c/mid", "a/expensive"]


def test_cheapest_excludes_unpriced_rather_than_calling_it_free():
    """`price_in == 0` is 'unpriced' as often as it is 'free'.

    The v307 defect ranked an unmeasured model first BY VALUE because zero cost
    read as maximally cheap. The replacement API must refuse to rank a model it
    has no price for, not rank it at $0.
    """
    models = [_priced("free/unpriced", 0.0, 0.0), _priced("paid/cheap", 0.3, 1.2)]
    assert [m.id for m in mr.cheapest(models=models)] == ["paid/cheap"]


def test_cheapest_tool_only_filters_non_tool_callers():
    models = [_priced("no/tools", 0.01, 0.02, tools=False), _priced("has/tools", 0.3, 1.2)]
    assert [m.id for m in mr.cheapest(models=models)] == ["has/tools"]
    # ...and the filter is opt-out for a plain price listing.
    assert len(mr.cheapest(models=models, tool_only=False)) == 2


def test_cheapest_respects_the_limit():
    models = [_priced(f"m/{i}", 0.1 * (i + 1), 0.2, tools=True) for i in range(10)]
    assert len(mr.cheapest(limit=3, models=models)) == 3


def test_cheapest_empty_without_measurements():
    assert mr.cheapest(models=[]) == []


def test_price_index_keys_by_model_id():
    models = [_priced("x/y", 1.0, 2.0)]
    assert mr.price_index(models)["x/y"].price_in == 1.0
