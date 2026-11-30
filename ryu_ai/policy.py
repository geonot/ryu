"""One retry policy for every backend.

There used to be three near-identical retry loops (OpenRouter, compat, and the
Anthropic ``_with_retries`` driver), each with its own backoff list and its own
list of "retryable" status codes. They had already drifted: the OpenAI-shaped
loops retried 500/502/503/529, the Anthropic one retried 502/503 only. A
throttle on 500 behaved differently depending on which backend happened to be
active.

This module owns that decision once. Backends supply the exception classifier
(they are the only things that know their SDK's exception hierarchy) and the
policy owns backoff, logging, and exhaustion.
"""

from __future__ import annotations

import logging
import time
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, Callable

log = logging.getLogger("ryu")

#: Status codes worth another attempt. 429 is handled via the rate-limit hook
#: because it usually carries a reset hint.
RETRYABLE_STATUS = frozenset({500, 502, 503, 529})


class RetryExhausted(RuntimeError):
    """Every attempt failed; carries the last underlying error."""


# Observer for backoff sleeps, set by the agent around one send so a retry is
# traced on the tracer of whoever is sending. A ContextVar rather than a
# policy attribute: backends are shared and subagent threads run their own
# sends in a copied context.
retry_observer: ContextVar[Callable[..., None] | None] = ContextVar("retry_observer", default=None)


@dataclass
class RetryPolicy:
    """Retry driver. One instance per backend, configured at construction."""

    max_retries: int = 3
    backoff: list[int] = field(default_factory=lambda: [2, 5, 15])
    label: str = "backend"

    def sleep_for(self, attempt: int) -> int:
        return self.backoff[min(attempt, len(self.backoff) - 1)]

    def run(
        self,
        attempt: Callable[[int], Any],
        classify: Callable[[BaseException, int], str] | None = None,
        before: Callable[[], None] | None = None,
        on_auth: Callable[[], bool] | None = None,
    ) -> Any:
        """Call ``attempt(n)`` until it succeeds or retries are exhausted.

        ``max_retries`` counts retries *after* the initial attempt, so the loop
        makes at most ``max_retries + 1`` attempts. It used to be a total-attempt
        count, which made ``max_retries=1`` mean zero retries and left the last
        entry of a three-step ``backoff`` ladder unreachable.

        ``classify(exc, attempt)`` returns one of:

        * ``"retry"``  -- transient, back off and try again
        * ``"auth"``   -- the credential is recoverable: ``on_auth()`` is
          called once, and on True the attempt is repeated without counting as
          a backoff step. One auth retry per request; a second 401 is real.
          Recovery is skipped when no attempt budget remains, because a
          refresh-token rotation is destructive -- burning one that cannot be
          followed by a retry invalidates the CLI's copy for nothing.
        * ``"raise"``  -- terminal; re-raise immediately

        ``classify`` answers "is this recoverable", never "recover it":
        credential mutation belongs in ``on_auth``, because a classifier that
        mutates state does so on paths that go on to re-raise, and because the
        retry budget is the loop's business.

        ``classify`` *may* raise to replace ``exc`` with a more actionable
        error. That is not a side effect -- it is declining with a better
        message -- and it is terminal: the raise propagates out of ``run``
        with the original exception as ``__context__``, and no further attempt
        is made. ``AnthropicBackend`` uses this to turn a spent five-hour
        usage window into "resets at 14:30, switch auth to api_key" instead of
        letting the loop burn three backoff steps to arrive at the same
        failure with nothing useful to say.
        """
        last_err: BaseException | None = None
        for n in range(self.max_retries + 1):
            try:
                if before is not None:
                    before()
                return attempt(n)
            except BaseException as exc:  # noqa: BLE001 — classifier decides
                verdict = classify(exc, n) if classify is not None else "raise"
                if verdict == "raise":
                    raise
                last_err = exc
                if verdict == "auth":
                    # One auth retry per request. The attempt index IS the
                    # state, so no backend needs an "already retried" flag it
                    # has to remember to reset on every entry point.
                    #
                    # ``n >= max_retries`` means there is no attempt left to
                    # spend: refreshing here would rotate the token and then
                    # re-raise without ever using the new one.
                    if n > 0 or on_auth is None or n >= self.max_retries:
                        raise
                    if not on_auth():
                        raise
                    log.warning("%s 401, re-authenticated and retrying", self.label)
                    continue
                if n >= self.max_retries:
                    break
                wait = self.sleep_for(n)
                observer = retry_observer.get()
                if observer is not None:
                    try:
                        observer(label=self.label, attempt=n + 1, wait_s=wait, exc=exc)
                    except Exception:
                        log.debug("retry observer failed", exc_info=True)
                log.warning(
                    "%s transient failure, retrying in %ds (attempt %d/%d): %s",
                    self.label,
                    wait,
                    n + 1,
                    self.max_retries,
                    exc,
                )
                time.sleep(wait)
        if last_err is not None:
            raise last_err
        raise RetryExhausted(f"{self.label} request failed after {self.max_retries} retries")
