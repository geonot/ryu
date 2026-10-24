"""Unit tests for the shared retry policy.

The policy owns backoff, exhaustion and the once-per-request auth retry. It had
no tests at all before the credential-refresh refactor moved the "already
retried" decision from ``AnthropicBackend`` into the loop, so these pin the
invariants that change depended on.

No sleeping: every policy here uses ``backoff=[0]``.
"""

from __future__ import annotations

import pytest

from ryu_ai.policy import RETRYABLE_STATUS, RetryPolicy


def _policy(max_retries=3):
    return RetryPolicy(max_retries=max_retries, backoff=[0], label="test")


class _Flaky:
    """Fails with ``exc`` for the first ``failures`` attempts, then succeeds."""

    def __init__(self, failures: int, exc: BaseException):
        self.failures = failures
        self.exc = exc
        self.calls = 0

    def __call__(self, n: int):
        self.calls += 1
        if self.calls <= self.failures:
            raise self.exc
        return f"ok-{n}"


# ---------------------------------------------------------------------------
# Basics
# ---------------------------------------------------------------------------


def test_returns_the_first_result_without_retrying():
    assert _policy().run(lambda n: "fine") == "fine"


def test_retries_a_transient_failure_then_succeeds():
    attempt = _Flaky(2, RuntimeError("503"))
    assert _policy().run(attempt, classify=lambda e, n: "retry") == "ok-2"
    assert attempt.calls == 3


def test_reraises_when_the_classifier_says_raise():
    attempt = _Flaky(1, ValueError("bad request"))
    with pytest.raises(ValueError, match="bad request"):
        _policy().run(attempt, classify=lambda e, n: "raise")
    assert attempt.calls == 1, "a terminal verdict must not be retried"


def test_reraises_the_last_error_after_exhaustion():
    attempt = _Flaky(10, RuntimeError("always down"))
    with pytest.raises(RuntimeError, match="always down"):
        _policy(max_retries=3).run(attempt, classify=lambda e, n: "retry")
    assert attempt.calls == 4, "3 retries after the initial attempt = 4 attempts"


def test_max_retries_zero_means_one_attempt():
    """``max_retries`` is a retry count, not a total-attempt count. It used to
    be the latter, which made max_retries=1 mean "never retry" and left the
    last step of a three-entry backoff ladder unreachable."""
    attempt = _Flaky(1, RuntimeError("503"))
    with pytest.raises(RuntimeError):
        _policy(max_retries=0).run(attempt, classify=lambda e, n: "retry")
    assert attempt.calls == 1


def test_the_last_backoff_step_is_reachable():
    """backoff=[2, 5, 15] must actually sleep 15 at some point; the old
    off-by-one broke out before reaching it."""
    slept = []
    p = RetryPolicy(max_retries=3, backoff=[2, 5, 15], label="test")
    p.sleep_for = lambda n: slept.append(n) or 0
    attempt = _Flaky(10, RuntimeError("down"))
    with pytest.raises(RuntimeError):
        p.run(attempt, classify=lambda e, n: "retry")
    assert slept == [0, 1, 2], "all three backoff steps must be consumed"


def test_no_classifier_means_no_retry():
    attempt = _Flaky(1, RuntimeError("x"))
    with pytest.raises(RuntimeError):
        _policy().run(attempt)
    assert attempt.calls == 1


def test_before_runs_before_every_attempt():
    seen = []
    attempt = _Flaky(2, RuntimeError("503"))
    _policy().run(
        attempt,
        classify=lambda e, n: "retry",
        before=lambda: seen.append(len(seen)),
    )
    assert len(seen) == 3, "before must re-run on each attempt, not just the first"


# ---------------------------------------------------------------------------
# The auth contract
# ---------------------------------------------------------------------------


def test_auth_refresh_runs_at_most_once_per_request():
    """A second 401 is real: the loop's attempt index owns "already retried",
    so no backend needs a flag it must remember to reset on every entry point."""
    refreshes = []
    attempt = _Flaky(10, PermissionError("401"))

    with pytest.raises(PermissionError, match="401"):
        _policy(max_retries=5).run(
            attempt,
            classify=lambda e, n: "auth",
            on_auth=lambda: refreshes.append(1) or True,
        )

    assert len(refreshes) == 1
    assert attempt.calls == 2, "one attempt, one refresh, one retry, then stop"


def test_auth_is_retried_without_consuming_a_backoff_step():
    attempt = _Flaky(1, PermissionError("401"))
    assert _policy(max_retries=1).run(
        attempt,
        classify=lambda e, n: "auth",
        on_auth=lambda: True,
    ) == "ok-1", "max_retries=1 must still allow the single auth retry"


def test_failed_recovery_reraises_immediately():
    attempt = _Flaky(1, PermissionError("401"))
    with pytest.raises(PermissionError):
        _policy().run(attempt, classify=lambda e, n: "auth", on_auth=lambda: False)
    assert attempt.calls == 1


def test_auth_recovery_is_skipped_when_no_attempt_budget_remains():
    """A refresh-token rotation is destructive. Refreshing on the last
    iteration would rotate the token and then re-raise without ever using the
    new one, invalidating the Claude Code CLI's own copy for nothing."""
    refreshes = []
    attempt = _Flaky(10, PermissionError("401"))
    with pytest.raises(PermissionError):
        _policy(max_retries=0).run(
            attempt,
            classify=lambda e, n: "auth",
            on_auth=lambda: refreshes.append(1) or True,
        )
    assert refreshes == [], "must not rotate a token it cannot use"
    assert attempt.calls == 1


def test_auth_without_a_hook_is_terminal():
    attempt = _Flaky(1, PermissionError("401"))
    with pytest.raises(PermissionError):
        _policy().run(attempt, classify=lambda e, n: "auth")
    assert attempt.calls == 1


def test_before_reruns_after_a_successful_refresh():
    """The refreshed credential must reach the next request, which is built by
    ``before`` -- so it has to run again after recovery."""
    built = []
    attempt = _Flaky(1, PermissionError("401"))
    _policy().run(
        attempt,
        classify=lambda e, n: "auth",
        before=lambda: built.append(1),
        on_auth=lambda: True,
    )
    assert len(built) == 2


class _Terminal(Exception):
    """Stands in for the "usage window spent" error a classifier raises."""


def test_a_classifier_may_replace_the_error_and_that_is_terminal():
    """Raising from classify is declining with a better message, not a side
    effect: it must propagate immediately and stop the loop."""
    attempt = _Flaky(10, RuntimeError("429"))

    def classify(exc, n):
        raise _Terminal("usage window resets at 14:30")

    with pytest.raises(_Terminal, match="resets at 14:30"):
        _policy(max_retries=3).run(attempt, classify=classify)

    assert attempt.calls == 1, "a raise from classify must not be retried"


def test_a_classifier_raise_keeps_the_original_as_context():
    attempt = _Flaky(1, RuntimeError("429"))

    def classify(exc, n):
        raise _Terminal("spent") from exc

    with pytest.raises(_Terminal) as caught:
        _policy().run(attempt, classify=classify)
    assert isinstance(caught.value.__cause__, RuntimeError)


# ---------------------------------------------------------------------------
# Backoff
# ---------------------------------------------------------------------------


def test_sleep_for_clamps_to_the_last_step():
    p = RetryPolicy(backoff=[2, 5, 15])
    assert p.sleep_for(0) == 2
    assert p.sleep_for(1) == 5
    assert p.sleep_for(2) == 15
    assert p.sleep_for(99) == 15


def test_retryable_status_matches_what_the_backends_retry():
    assert RETRYABLE_STATUS == frozenset({500, 502, 503, 529})


# ---------------------------------------------------------------------------
# The classifier is a decision, not an action
# ---------------------------------------------------------------------------


class _FakeAuthError(Exception):
    pass


class _FakeRateLimitError(Exception):
    def __init__(self, wait=None):
        super().__init__("429")
        self._wait = wait


class _FakeAnthropic:
    AuthenticationError = _FakeAuthError
    RateLimitError = _FakeRateLimitError
    APIStatusError = type("APIStatusError", (Exception,), {"status_code": 0})
    APIConnectionError = type("APIConnectionError", (Exception,), {})
    APITimeoutError = type("APITimeoutError", (Exception,), {})


def _anthropic_backend(auth="subscription"):
    from ryu_ai.backends import AnthropicBackend

    be = object.__new__(AnthropicBackend)
    be._anthropic = _FakeAnthropic
    be.auth = auth
    return be


def test_classify_does_not_touch_credentials():
    """It used to refresh inside the classifier, which mutated state on paths
    that then re-raised."""
    be = _anthropic_backend("subscription")
    refreshed = []
    be._recover_auth_error = lambda: refreshed.append(1) or True

    assert be._classify(_FakeAuthError(), 0) == "auth"
    assert be._classify(_FakeAuthError(), 1) == "auth", "decision is stateless"
    assert refreshed == [], "classify must not perform the recovery"


def test_classify_says_raise_for_api_key_mode():
    """An Anthropic API key cannot be refreshed; only OAuth can."""
    be = _anthropic_backend("api_key")
    assert be._classify(_FakeAuthError(), 0) == "raise"


def test_classify_retries_connection_errors():
    be = _anthropic_backend()
    assert be._classify(_FakeAnthropic.APIConnectionError(), 0) == "retry"
