"""Free-model failover is WIRED INTO THE SEND PATH.

THE BUG THIS FILE EXISTS TO PREVENT (review.md §1, CHANGELOG [283], task 12):

    ``free_auto_failover`` was a DEAD FLAG. It was defined in config, set by
    ``/free auto on``, and asserted by three tests — and READ BY NOTHING on
    any send path. ``FreebieClient`` (418 LOC, a complete waterfall) was never
    constructed outside its own docstrings. The user was told failover was on;
    no failover code ran.

    The tests that "covered" it certified STATE MUTATION rather than EFFECT:
    they checked ``config.free_auto_failover is True``, never that a failing
    send changed behaviour. That is the bug behind the bug, and it is why a
    green suite concealed a non-functional headline feature.

So every test below asserts an OUTCOME on the send path, not a flag value.
The headline test (``test_flag_changes_send_path_behavior``) fails if the flag
is ever disconnected from behaviour again.

No network: the waterfall is faked at the ``FreebieClient`` boundary.
"""

from __future__ import annotations

from typing import Any

import pytest

from ryu_ai.context import ContextManager
from ryu_ai.core import Ryu
from ryu_ai.freebie.client import to_ryu_response
from ryu_ai.freebie.models import RankedFreeModel
from ryu_ai.sessions import SessionManager

from .conftest import FakeBackend

# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------


class Transient(Exception):
    """Stands in for a 429: the shape failover must absorb."""

    status_code = 429


class FailingBackend(FakeBackend):
    """A primary backend whose every send raises a transient error."""

    def __init__(self, exc: BaseException | None = None) -> None:
        super().__init__()
        self.exc = exc or Transient("429 Too Many Requests")
        self.send_count = 0

    def send_message(self, messages, system=None, tools_override=None):
        self.send_count += 1
        raise self.exc

    @property
    def backend_name(self) -> str:
        return "openrouter"


class EmptyBackend(FakeBackend):
    """A primary backend that returns a 200 carrying no text and no tool call."""

    def __init__(self) -> None:
        super().__init__()
        self.send_count = 0

    def send_message(self, messages, system=None, tools_override=None):
        self.send_count += 1
        return {"content": [{"type": "text", "text": ""}], "stop_reason": "end_turn"}

    @property
    def backend_name(self) -> str:
        return "openrouter"


class FakeStore:
    """A non-empty ranked store; enough for ``_free_failover_available``."""

    def __init__(self, empty: bool = False) -> None:
        self._empty = empty
        self.failures: set[str] = set()

    def is_empty(self) -> bool:
        return self._empty

    def get_ranked(self, tools_required: bool = False):
        return [RankedFreeModel(id="free/model-a", composite_score=8.0)]

    def get_all_ranked(self):
        return [RankedFreeModel(id="free/model-a", composite_score=8.0)]

    @property
    def session_failures(self) -> frozenset[str]:
        return frozenset(self.failures)

    def is_stale(self) -> bool:
        return False

    def mark_session_failure(self, model_id: str) -> None:
        self.failures.add(model_id)

    def clear_session_failures(self) -> None:
        self.failures.clear()


class FakeFreebieClient:
    """Records the call and returns a canned ryu-format result.

    Patched in at the ``ryu_ai.freebie`` boundary so no HTTP happens.
    """

    last: FakeFreebieClient | None = None
    response: dict[str, Any] = {"content": "hello from a free model"}
    raises: BaseException | None = None

    def __init__(self, api_key: str, *, store=None, tools_required: bool = False, **kw) -> None:
        self.api_key = api_key
        self.store = store
        self.tools_required = tools_required
        self.calls: list[dict[str, Any]] = []
        FakeFreebieClient.last = self

    def complete(self, messages, system=None, *, max_tokens=2048, temperature=0.7, tools=None, stream=False):
        self.calls.append(
            {"messages": messages, "system": system, "tools": tools, "max_tokens": max_tokens}
        )
        if FakeFreebieClient.raises is not None:
            raise FakeFreebieClient.raises
        return dict(FakeFreebieClient.response)


@pytest.fixture
def ryu(base_config, chdir_tmp, monkeypatch) -> Ryu:
    """A hermetic Ryu with an OpenRouter-shaped primary and a fake waterfall."""
    r = object.__new__(Ryu)
    r.config = base_config
    r.config.tools = [{"name": "bash", "description": "run", "input_schema": {"type": "object"}}]
    r.config.openrouter_api_key = "sk-or-test"
    r.api = FailingBackend()
    r.session_cost = 0.0
    r.sessions = SessionManager(ContextManager(base_config, r.api))
    r.messages = []
    r.tracer = None

    monkeypatch.setattr("ryu_ai.freebie.FreebieClient", FakeFreebieClient)
    # Pre-seed the cache rather than replacing ``_freebie_store`` itself, so
    # the real caching method runs and a shared instance is returned. A
    # ``lambda: FakeStore()`` here would hand every call a fresh store -- the
    # exact anti-pattern the shared-store tests exist to catch, smuggled in
    # by the fixture.
    r._freebie_store_cache = FakeStore()
    monkeypatch.setattr(Ryu, "_openrouter_key", lambda self: "sk-or-test")
    FakeFreebieClient.response = {"content": "hello from a free model"}
    FakeFreebieClient.raises = None
    return r


def _enable(r: Ryu) -> None:
    r.config.free_auto_failover = True


# ---------------------------------------------------------------------------
# THE HEADLINE TEST: the flag must change behaviour, not just state
# ---------------------------------------------------------------------------


def test_flag_changes_send_path_behavior(ryu):
    """Same failing backend. Flag off => raises; flag on => served.

    If this ever fails, ``free_auto_failover`` has become a dead flag again
    and every state-mutation test in the suite is worthless.
    """
    ryu.config.free_auto_failover = False
    with pytest.raises(Transient):
        ryu._send_message([{"role": "user", "content": [{"type": "text", "text": "hi"}]}])

    _enable(ryu)
    resp = ryu._send_message([{"role": "user", "content": [{"type": "text", "text": "hi"}]}])
    assert resp["content"][0]["text"] == "hello from a free model"


def test_primary_backend_is_tried_first(ryu):
    """Failover is a fallback, not a bypass: the primary must be attempted."""
    _enable(ryu)
    ryu._send_message([{"role": "user", "content": [{"type": "text", "text": "hi"}]}])
    assert ryu.api.send_count == 1


# ---------------------------------------------------------------------------
# Transient vs. hard errors
# ---------------------------------------------------------------------------


def test_hard_error_does_not_fail_over(ryu):
    """A 401 is not recoverable by rotating models; it must surface."""
    ryu.api = FailingBackend(exc=ValueError("invalid API key"))
    _enable(ryu)
    with pytest.raises(ValueError):
        ryu._send_message([{"role": "user", "content": [{"type": "text", "text": "hi"}]}])


@pytest.mark.parametrize(
    "exc",
    [
        Transient("429 Too Many Requests"),
        TimeoutError("request timed out"),
        ConnectionError("connection reset by peer"),
    ],
)
def test_transient_shapes_are_classified(ryu, exc):
    ryu.api = FailingBackend(exc=exc)
    _enable(ryu)
    resp = ryu._send_message([{"role": "user", "content": [{"type": "text", "text": "hi"}]}])
    assert resp["content"][0]["text"] == "hello from a free model"


def test_transient_classifier_status_and_name():
    """Unit-pin the classifier itself, SDK-free (duck-typed on purpose)."""

    class RateLimitError(Exception):
        pass

    assert Ryu._is_transient_error(Transient("x")) is True
    assert Ryu._is_transient_error(RateLimitError("x")) is True
    assert Ryu._is_transient_error(TimeoutError("x")) is True
    assert Ryu._is_transient_error(ValueError("invalid key")) is False


# ---------------------------------------------------------------------------
# Empty completions
# ---------------------------------------------------------------------------


def test_empty_response_fails_over_when_enabled(ryu):
    """A 200 that says nothing is the transient shape that never raises."""
    ryu.api = EmptyBackend()
    _enable(ryu)
    resp = ryu._send_message([{"role": "user", "content": [{"type": "text", "text": "hi"}]}])
    assert resp["content"][0]["text"] == "hello from a free model"


def test_empty_response_passes_through_when_disabled(ryu):
    ryu.api = EmptyBackend()
    ryu.config.free_auto_failover = False
    resp = ryu._send_message([{"role": "user", "content": [{"type": "text", "text": "hi"}]}])
    assert resp["content"][0]["text"] == ""


# ---------------------------------------------------------------------------
# Tool preservation through the waterfall (a fallback must not break the loop)
# ---------------------------------------------------------------------------


def test_failover_preserves_tool_use(ryu):
    """A mid-loop failover must still drive the agent loop."""
    FakeFreebieClient.response = {
        "content": "",
        "tool_calls": [{"id": "t1", "name": "bash", "input": {"command": "ls"}}],
        "finish_reason": "tool_calls",
    }
    _enable(ryu)
    resp = ryu._send_message([{"role": "user", "content": [{"type": "text", "text": "go"}]}])
    assert resp["stop_reason"] == "tool_use"
    tool_blocks = [b for b in resp["content"] if b["type"] == "tool_use"]
    assert tool_blocks[0]["name"] == "bash"
    assert tool_blocks[0]["input"] == {"command": "ls"}


def test_tools_are_passed_to_the_waterfall(ryu):
    """A fallback that drops tool schemas would silently break the loop."""
    _enable(ryu)
    ryu._send_message([{"role": "user", "content": [{"type": "text", "text": "go"}]}])
    assert FakeFreebieClient.last.calls[0]["tools"]  # config.tools non-empty


def test_freebie_build_messages_preserves_tool_calls():
    """The encoder must keep assistant tool_calls, not drop them.

    Dropping them leaves the following ``role: tool`` result referencing a
    ``tool_call_id`` no message declared — the request is then rejected.
    """
    from ryu_ai.freebie.client import FreebieClient

    msgs = [
        {"role": "user", "content": [{"type": "text", "text": "go"}]},
        {
            "role": "assistant",
            "content": [
                {"type": "text", "text": "running"},
                {"type": "tool_use", "id": "t1", "name": "bash", "input": {"command": "ls"}},
            ],
        },
        {
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "ok"}],
        },
    ]
    out = FreebieClient._build_messages(None, msgs, None)
    assistant = next(m for m in out if m["role"] == "assistant")
    assert assistant["tool_calls"][0]["id"] == "t1"
    tool = next(m for m in out if m["role"] == "tool")
    assert tool["tool_call_id"] == "t1"


# ---------------------------------------------------------------------------
# Availability gating + honest reporting
# ---------------------------------------------------------------------------


def test_failover_works_with_non_openrouter_primary(ryu, monkeypatch):
    """FreebieClient has its own OpenRouter key and HTTP client, so a Venice
    primary must fail over too. Requiring an OpenRouter primary made the
    flag dead for the default configuration."""

    class _VeniceBackend(FailingBackend):
        @property
        def backend_name(self) -> str:
            return "venice"

    ryu.api = _VeniceBackend()
    _enable(ryu)
    assert ryu._free_failover_available() is True
    resp = ryu._send_message([{"role": "user", "content": [{"type": "text", "text": "hi"}]}])
    assert "free model" in resp["content"][0]["text"]


def test_failover_unavailable_without_key(ryu, monkeypatch):
    monkeypatch.setattr(Ryu, "_openrouter_key", lambda self: "")
    _enable(ryu)
    assert ryu._free_failover_available() is False


def test_failover_unavailable_without_rankings(ryu, monkeypatch):
    monkeypatch.setattr(Ryu, "_openrouter_key", lambda self: "sk-or-test")
    monkeypatch.setattr(ryu, "_freebie_store", lambda: FakeStore(empty=True))
    _enable(ryu)
    assert ryu._free_failover_available() is False


def test_auto_on_reports_inactive_when_unwired(ryu, monkeypatch):
    """Turning it on must say when it will NOT run — the dead-flag lesson."""
    monkeypatch.setattr(Ryu, "_openrouter_key", lambda self: "")
    out = ryu.handle_slash_command("/free auto on")
    assert "inactive" in out.lower()
    assert "key" in out.lower()


def test_auto_status_reports_active_when_wired(ryu):
    _enable(ryu)
    out = ryu.handle_slash_command("/free auto")
    assert "active" in out.lower()


def test_status_surfaces_failover_state(ryu):
    _enable(ryu)
    out = ryu.handle_slash_command("/free status")
    assert "failover" in out.lower()


# ---------------------------------------------------------------------------
# Converter unit tests
# ---------------------------------------------------------------------------


def test_to_ryu_response_text():
    out = to_ryu_response({"content": "hi", "finish_reason": "stop"})
    assert out["content"] == [{"type": "text", "text": "hi"}]
    assert out["stop_reason"] == "end_turn"
    assert out["cost"]["total_cost"] == 0.0


def test_to_ryu_response_empty_is_not_none():
    out = to_ryu_response({"content": ""})
    assert out["content"] == [{"type": "text", "text": ""}]
    assert out["stop_reason"] == "end_turn"


def test_to_ryu_response_tool_calls_force_tool_use_stop():
    out = to_ryu_response(
        {"content": "", "tool_calls": [{"id": "t1", "name": "bash", "input": {}}], "finish_reason": "stop"}
    )
    assert out["stop_reason"] == "tool_use"


def test_to_ryu_response_records_serving_model():
    out = to_ryu_response({"content": "x", "model_used": "free/model-a", "tried": ["free/model-a"]})
    assert out["_freebie"]["model_used"] == "free/model-a"


# ---------------------------------------------------------------------------
# Exhaustion + local terminal fallback
# ---------------------------------------------------------------------------


def test_exhaustion_reraise_original_error(ryu):
    """When every free model fails, the ORIGINAL error is more useful."""
    from ryu_ai.freebie import FreebieExhaustedError

    FakeFreebieClient.raises = FreebieExhaustedError(["free/model-a"])
    _enable(ryu)
    with pytest.raises(Transient):
        ryu._send_message([{"role": "user", "content": [{"type": "text", "text": "hi"}]}])


def test_local_fallback_off_by_default(ryu):
    from ryu_ai.freebie import FreebieExhaustedError

    FakeFreebieClient.raises = FreebieExhaustedError(["free/model-a"])
    _enable(ryu)
    assert ryu.config.free_fallback_local is False
    with pytest.raises(Transient):
        ryu._send_message([{"role": "user", "content": [{"type": "text", "text": "hi"}]}])


# ---------------------------------------------------------------------------
# The store must be SHARED between the send path and the slash commands
# ---------------------------------------------------------------------------


def test_slash_commands_share_the_failover_store(ryu):
    """A fresh store per slash command reports an empty blacklist.

    THE DEFECT (same class as the dead flag, found by wiring failover live):
    ``/free status`` and ``/free reset`` each built their OWN FreeModelStore.
    The session blacklist is in-memory state on that object, so ``/free
    status`` reported ``[]`` while the store ``FreebieClient`` actually obeys
    had accumulated failures, and ``/free reset`` cleared a throwaway -- the
    user was told the blacklist was cleared and nothing was.

    Pins that both the command and the send path see the SAME object.
    """
    store = ryu._freebie_store()
    store.mark_session_failure("free/model-a")  # what FreebieClient does on a 429

    out = ryu.handle_slash_command("/free status")
    assert "free/model-a" in out, "status must report the blacklist failover obeys"

    assert "cleared" in ryu.handle_slash_command("/free reset").lower()
    assert store.session_failures == frozenset(), "/free reset must clear the LIVE store"


def test_freebie_store_is_cached_across_calls(ryu):
    """One instance per Ryu; re-creating it per call would lose the blacklist."""
    assert ryu._freebie_store() is ryu._freebie_store()


def test_store_reuses_the_ryu_wide_instance(ryu):
    """``_free_failover`` must consult the same store the commands mutate."""
    ryu._freebie_store().mark_session_failure("free/model-a")
    assert "free/model-a" in ryu._freebie_store().session_failures


def test_exhaustion_waits_for_cooldown_within_budget(ryu, monkeypatch):
    """All models cooling: wait for the soonest, then succeed -- don't fail the turn."""
    from ryu_ai.freebie import FreebieExhaustedError

    _enable(ryu)
    ryu.config.free_max_wait = 10
    calls = {"n": 0}
    orig = FakeFreebieClient.complete

    def flaky(self, *a, **k):
        calls["n"] += 1
        if calls["n"] == 1:
            raise FreebieExhaustedError(["free/model-a"], retry_in=1.0)
        return orig(self, *a, **k)

    slept = []
    monkeypatch.setattr(FakeFreebieClient, "complete", flaky)
    monkeypatch.setattr("time.sleep", lambda s: slept.append(s))
    resp = ryu._send_message([{"role": "user", "content": [{"type": "text", "text": "hi"}]}])
    assert calls["n"] == 2 and slept and slept[0] >= 1.0
    assert "free model" in resp["content"][0]["text"]


def test_exhaustion_beyond_budget_raises(ryu, monkeypatch):
    from ryu_ai.freebie import FreebieExhaustedError

    _enable(ryu)
    ryu.config.free_max_wait = 5
    FakeFreebieClient.raises = FreebieExhaustedError(["free/model-a"], retry_in=600.0)
    monkeypatch.setattr("time.sleep", lambda s: pytest.fail("must not wait past budget"))
    with pytest.raises(Transient):  # primary's original error is re-raised
        ryu._send_message([{"role": "user", "content": [{"type": "text", "text": "hi"}]}])


# ---------------------------------------------------------------------------
# Failure observability: every recovery path lands in the trace (task 97 prereq)
# ---------------------------------------------------------------------------


def _capture(r: Ryu) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    r._emit_trace = lambda kind, **kw: events.append({"kind": kind, **kw})  # type: ignore[method-assign]
    return events


def _turn_ryu(base_config, exc: BaseException | None = None, responses=None):
    from .eval.conftest import make_eval_ryu

    r = make_eval_ryu(base_config, responses or [])
    if exc is not None:
        r.api = FailingBackend(exc=exc)
    return r, _capture(r)


def test_failed_send_emits_one_transient_api_error(base_config, chdir_tmp, monkeypatch):
    monkeypatch.setattr(Ryu, "_build_system_blocks", lambda self: "SYSTEM")
    r, events = _turn_ryu(base_config, Transient("429 Too Many Requests"))
    result = r.send_user_message("hi")
    assert result.error
    errors = [e for e in events if e["kind"] == "api_error"]
    assert len(errors) == 1
    assert errors[0]["status_code"] == 429
    assert errors[0]["transient"] is True
    assert errors[0]["error_type"] == "Transient"
    assert errors[0]["label"] == "API error"
    assert {"duration_s", "backend", "model", "error"} <= set(errors[0])
    assert not [e for e in events if e["kind"] == "api_call"]


def test_non_transient_error_is_marked_not_transient(base_config, chdir_tmp, monkeypatch):
    monkeypatch.setattr(Ryu, "_build_system_blocks", lambda self: "SYSTEM")
    r, events = _turn_ryu(base_config, ValueError("invalid API key"))
    r.send_user_message("hi")
    (err,) = [e for e in events if e["kind"] == "api_error"]
    assert err["transient"] is False
    assert "status_code" not in err


def test_success_path_emits_api_call_and_no_api_error(base_config, chdir_tmp, monkeypatch):
    monkeypatch.setattr(Ryu, "_build_system_blocks", lambda self: "SYSTEM")
    r, events = _turn_ryu(
        base_config, responses=[{"content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn"}]
    )
    r.send_user_message("hi")
    kinds = [e["kind"] for e in events]
    assert "api_call" in kinds
    assert "api_error" not in kinds


def test_failover_on_429_emits_free_failover_record(ryu):
    events = _capture(ryu)
    FakeFreebieClient.response = {"content": "hi", "model_used": "free/model-a", "tried": ["free/model-a"]}
    _enable(ryu)
    ryu._send_message([{"role": "user", "content": [{"type": "text", "text": "hi"}]}])
    (fo,) = [e for e in events if e["kind"] == "free_failover"]
    assert fo["reason"] == "primary_error"
    assert fo["outcome"] == "served"
    assert fo["primary_error_type"] == "Transient"
    assert fo["primary_status_code"] == 429
    assert fo["model_used"] == "free/model-a"


def test_empty_completion_failover_names_its_reason(ryu):
    events = _capture(ryu)
    ryu.api = EmptyBackend()
    _enable(ryu)
    ryu._send_message([{"role": "user", "content": [{"type": "text", "text": "hi"}]}])
    (fo,) = [e for e in events if e["kind"] == "free_failover"]
    assert fo["reason"] == "empty_completion"
    assert "primary_error_type" not in fo


def test_exhausted_failover_is_one_api_error_not_one_per_layer(base_config, chdir_tmp, monkeypatch):
    """Primary 429 -> waterfall exhausted -> turn fails: each layer traces under
    its own kind, and the failed request is exactly ONE api_error."""
    from ryu_ai.freebie import FreebieExhaustedError

    monkeypatch.setattr(Ryu, "_build_system_blocks", lambda self: "SYSTEM")
    monkeypatch.setattr("ryu_ai.freebie.FreebieClient", FakeFreebieClient)
    monkeypatch.setattr(Ryu, "_openrouter_key", lambda self: "sk-or-test")
    FakeFreebieClient.raises = FreebieExhaustedError(["free/model-a", "free/model-b"], retry_in=None)
    try:
        r, events = _turn_ryu(base_config, Transient("429"))
        r._freebie_store_cache = FakeStore()
        r.config.free_auto_failover = True
        r.send_user_message("hi")
    finally:
        FakeFreebieClient.raises = None
    kinds = [e["kind"] for e in events]
    assert kinds.count("api_error") == 1
    assert kinds.count("free_failover") == 1
    assert kinds.count("free_exhausted") == 1
    (fo,) = [e for e in events if e["kind"] == "free_failover"]
    assert fo["outcome"] == "exhausted"
    (ex,) = [e for e in events if e["kind"] == "free_exhausted"]
    assert ex["action"] == "stop" and ex["tried"] == ["free/model-a", "free/model-b"]


def test_exhaustion_wait_is_traced(ryu, monkeypatch):
    from ryu_ai.freebie import FreebieExhaustedError

    events = _capture(ryu)
    _enable(ryu)
    ryu.config.free_max_wait = 10
    calls = {"n": 0}
    orig = FakeFreebieClient.complete

    def flaky(self, *a, **k):
        calls["n"] += 1
        if calls["n"] == 1:
            raise FreebieExhaustedError(["free/model-a"], retry_in=1.0)
        return orig(self, *a, **k)

    monkeypatch.setattr(FakeFreebieClient, "complete", flaky)
    monkeypatch.setattr("time.sleep", lambda s: None)
    ryu._send_message([{"role": "user", "content": [{"type": "text", "text": "hi"}]}])
    (ex,) = [e for e in events if e["kind"] == "free_exhausted"]
    assert ex["action"] == "wait" and ex["retry_in_s"] == 1.0


def test_waterfall_cooldown_is_traced_per_model(monkeypatch):
    """Each model the waterfall puts on cooldown fires the hook once, with status."""
    from ryu_ai.freebie import client as fc

    class Store(FakeStore):
        def get_ranked(self, tools_required: bool = False):
            return [RankedFreeModel(id="free/a", composite_score=9.0), RankedFreeModel(id="free/b", composite_score=8.0)]

        def mark_session_failure(self, model_id: str) -> float:
            super().mark_session_failure(model_id)
            return 30.0

        def load(self) -> None:
            pass

    def fake_call(self, model_id, **kw):
        if model_id == "free/a":
            raise fc._TransientError("HTTP 429", status_code=429)
        return {"content": "ok", "model_used": model_id}

    monkeypatch.setattr(fc.FreebieClient, "_call", fake_call)
    monkeypatch.setattr(fc, "_note_success", lambda store, mid: None)
    seen: list[tuple[str, int | None, float | None]] = []
    client = fc.FreebieClient(
        "k", store=Store(), on_model_failure=lambda m, e, cd: seen.append((m, getattr(e, "status_code", None), cd))
    )
    out = client.complete([{"role": "user", "content": "hi"}])
    assert out["model_used"] == "free/b"
    assert seen == [("free/a", 429, 30.0)]


def test_backend_retry_backoff_is_traced(ryu, monkeypatch):
    """RetryPolicy sleeps inside the backend fire the observer the send installs."""
    from ryu_ai.policy import RetryPolicy

    events = _capture(ryu)
    policy = RetryPolicy(max_retries=2, backoff=[0, 0], label="openrouter")
    state = {"n": 0}

    class RetryingBackend(FakeBackend):
        def send_message(self, messages, system=None, tools_override=None):
            def attempt(n):
                state["n"] += 1
                if n < 2:
                    raise Transient("429")
                return {"content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn"}

            return policy.run(attempt, classify=lambda e, n: "retry")

    monkeypatch.setattr("time.sleep", lambda s: None)
    ryu.api = RetryingBackend()
    ryu._send_message([{"role": "user", "content": [{"type": "text", "text": "hi"}]}])
    retries = [e for e in events if e["kind"] == "api_retry"]
    assert [r["attempt"] for r in retries] == [1, 2]
    assert all(r["status_code"] == 429 and r["label"] == "openrouter" for r in retries)
    policy.run(lambda n: "x")  # outside a send: no observer, no event
    assert len([e for e in events if e["kind"] == "api_retry"]) == 2
