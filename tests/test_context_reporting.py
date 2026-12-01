"""Regression tests for context-usage *reporting* consistency.

These exist because the harness used to describe the same conversation three
different ways:

* the per-turn status tail divided by ``max_context_token_count`` (the hard
  limit), while
* ``/status``, ``/context budget``, ``context_status`` and eviction feedback
  divided by ``max_context - max_response`` (the usable window),

and the two surfaces also used *different counters* (a provider-side count vs.
a local estimate).  Same usage, ~47% disagreement, silently, in the unsafe
direction: the status tail overstated the model's remaining headroom.

The invariant pinned here is single-sourcing: every figure derives from one
:class:`ContextUsage` snapshot -- one counter, one denominator -- so the
surfaces can never drift apart again.
"""

from __future__ import annotations

from ryu_ai.context import ContextManager, ContextUsage


def _user(text: str):
    return {"role": "user", "content": [{"type": "text", "text": text}]}


def _assistant_tool(tid: str, name: str = "bash"):
    return {"role": "assistant", "content": [{"type": "tool_use", "id": tid, "name": name, "input": {}}]}


def _tool_result(tid: str, content: str = "ok"):
    return {"role": "user", "content": [{"type": "tool_result", "tool_use_id": tid, "content": content}]}


class _CountingBackend:
    """Backend stub: accurate counter optional, call counts tracked."""

    def __init__(self, accurate: int | None = None) -> None:
        self._accurate = accurate
        self.accurate_calls = 0

    def send_message(self, messages, system=None, tools_override=None):
        return {"content": [{"type": "text", "text": ""}], "stop_reason": "end_turn"}

    def count_tokens(self, messages, system=None, tools=None):
        self.accurate_calls += 1
        return self._accurate

    def count_tokens_estimate(self, messages):
        import json

        return int(len(json.dumps(messages)) / 4 * 1.18)

    @property
    def backend_name(self):
        return "counting"


# --------------------------------------------------------------------------
# Denominator: one basis for everything (the usable window)
# --------------------------------------------------------------------------


def test_usage_denominator_is_the_usable_window(base_config, fake_backend):
    """``usable`` must equal the window eviction budgets against, not the raw
    maximum.  ``base_config`` is 100_000 ctx / 8_000 resp -> 92_000 usable."""
    mgr = ContextManager(base_config, fake_backend)
    msgs = [_user("hello")]
    usage = mgr.context_usage(msgs)
    assert usage.window == 100_000
    assert usage.reserved == 8_000
    assert usage.usable == 92_000
    assert usage.usable == mgr._available_tokens()


def test_pct_uses_usable_not_window(base_config, fake_backend):
    """A usage number that reads 10% of the window is ~11% of the usable window;
    the reported percentage must be the latter (the actionable one)."""
    usage = ContextUsage.from_config(base_config, 46_000, "est")
    assert usage.pct == 50.0  # 46_000 / 92_000, not 46_000 / 100_000
    assert usage.window == 100_000 and usage.usable == 92_000


def test_should_evict_matches_auto_evict_trigger(base_config, fake_backend):
    """``should_evict`` and ``auto_evict`` must agree on the threshold."""
    mgr = ContextManager(base_config, fake_backend)
    avail = mgr._available_tokens()
    # Just under the trigger: neither evicts.
    assert mgr.AUTO_EVICT_TRIGGER == mgr.pressure_at == 0.25
    assert avail * mgr.pressure_at == 92_000 * 0.25
    assert not mgr.should_evict([_user("x" * 10)])


def test_legacy_soft_hard_thresholds_removed(base_config, fake_backend):
    """The old split thresholds (SOFT 0.65 / HARD 0.80) are gone; keeping them
    around invites a second, disagreeing definition of 'full'."""
    assert not hasattr(ContextManager, "SOFT_THRESHOLD")
    assert not hasattr(ContextManager, "HARD_THRESHOLD")


# --------------------------------------------------------------------------
# Counter: provenance is reported, never silently mixed
# --------------------------------------------------------------------------


def test_counter_source_is_exact_when_provider_counts(base_config):
    backend = _CountingBackend(accurate=4242)
    mgr = ContextManager(base_config, backend)
    used, source = mgr.count_tokens_with_source([_user("hi")])
    assert used == 4242 and source == "exact"
    assert mgr.context_usage([_user("hi")]).counter == "exact"
    assert mgr.context_usage([_user("hi")]).source_note == ""


def test_counter_source_is_est_on_fallback(base_config):
    backend = _CountingBackend(accurate=None)
    mgr = ContextManager(base_config, backend)
    used, source = mgr.count_tokens_with_source([_user("hi")])
    assert used > 0 and source == "est"
    assert mgr.context_usage([_user("hi")]).counter == "est"
    assert mgr.context_usage([_user("hi")]).source_note == ", est"


def test_count_tokens_still_returns_plain_int(base_config):
    """Backward compatibility: the old single-value accessor is unchanged."""
    mgr = ContextManager(base_config, _CountingBackend(accurate=99))
    assert mgr.count_tokens([_user("hi")]) == 99


# --------------------------------------------------------------------------
# Report: rows and tables reconcile to the headline total
# --------------------------------------------------------------------------


def _multi_turn_messages(n: int, tool_each: bool = True):
    msgs = []
    for i in range(n):
        msgs.append(_user(f"request number {i} " + "x" * 200))
        if tool_each:
            msgs.append(_assistant_tool(f"t{i}", name="bash"))
            msgs.append(_tool_result(f"t{i}", "y" * 200))
        msgs.append({"role": "assistant", "content": [{"type": "text", "text": "z" * 200}]})
    return msgs


def test_reconciled_costs_sum_exactly_to_total(base_config, fake_backend):
    mgr = ContextManager(base_config, fake_backend)
    msgs = _multi_turn_messages(6)
    mgr.index_turns(msgs)
    usage = mgr.context_usage(msgs)
    costs = mgr._reconciled_costs(usage.used)
    assert sum(costs) == usage.used


def test_report_rows_sum_to_headline(base_config, fake_backend):
    """Per-turn rows must sum to the headline total, even though the headline
    may use a different counter than the per-turn estimates."""
    mgr = ContextManager(base_config, fake_backend)
    msgs = _multi_turn_messages(5)
    report = mgr.get_context_report(msgs)
    usage = mgr.context_usage(msgs)

    rows = [ln for ln in report.splitlines() if ln[:2] in ("  ", "x ", "P ")]
    # rows look like: "<flag><id:>3>  <tokens:>8,>  <score>  <cat> ..."
    total = 0
    parsed = 0
    for ln in rows:
        parts = ln[3:].split()
        if len(parts) >= 2 and parts[0].isdigit() and parts[1].replace(",", "").isdigit():
            total += int(parts[1].replace(",", ""))
            parsed += 1
    assert parsed >= 3, f"expected parseable rows, got {rows!r}"
    assert total == usage.used


def test_tool_table_sums_to_headline_when_every_turn_has_a_tool(base_config, fake_backend):
    """Tool attribution splits each turn across its tools, so with one tool per
    turn the table sums to the total (the old code credited the WHOLE turn to
    EACH tool, inflating the table ~Nx)."""
    mgr = ContextManager(base_config, fake_backend)
    msgs = _multi_turn_messages(6, tool_each=True)
    report = mgr.get_context_report(msgs)
    usage = mgr.context_usage(msgs)

    table = []
    in_table = False
    for ln in report.splitlines():
        if ln.startswith("Top tools"):
            in_table = True
            continue
        if in_table and ln.startswith("  ") and ln.rstrip().endswith("tokens"):
            table.append(int(ln.split()[-2].replace(",", "")))
    assert table, "expected a tool table"
    assert sum(table) == usage.used


def test_tool_table_does_not_exceed_total(base_config, fake_backend):
    """Even with several tools per turn the table can never exceed the total."""
    mgr = ContextManager(base_config, fake_backend)
    msgs = []
    for i in range(6):
        msgs.append(_user(f"req {i} " + "x" * 200))
        msgs.append(_assistant_tool(f"a{i}", name="bash"))
        msgs.append(_tool_result(f"a{i}"))
        msgs.append(_assistant_tool(f"b{i}", name="multi_file_read"))
        msgs.append(_tool_result(f"b{i}"))
        msgs.append({"role": "assistant", "content": [{"type": "text", "text": "done"}]})
    report = mgr.get_context_report(msgs)
    usage = mgr.context_usage(msgs)

    in_table = False
    total = 0
    for ln in report.splitlines():
        if ln.startswith("Top tools"):
            in_table = True
            continue
        if in_table and ln.startswith("  ") and ln.rstrip().endswith("tokens"):
            total += int(ln.split()[-2].replace(",", ""))
    assert 0 < total <= usage.used


# --------------------------------------------------------------------------
# Cross-surface: the status tail and the tool agree
# --------------------------------------------------------------------------


def test_live_and_short_agree_on_one_snapshot(base_config):
    """The status tail (``live``) and the command/report line (``short``) are
    rendered from the same snapshot, so their used/usable figures match."""
    usage = ContextUsage.from_config(base_config, 46_000, "est")
    assert "46,000 / 92,000" in usage.live()
    assert "46,000 / 92,000" in usage.short()
    assert f"{usage.pct:.0f}%" in usage.live()
    assert f"{usage.pct:.1f}%" in usage.short()
