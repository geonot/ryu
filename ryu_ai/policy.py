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
from dataclasses import dataclass, field
from typing import Any, Callable

log = logging.getLogger("ryu")

#: Status codes worth another attempt. 429 is handled via the rate-limit hook
#: because it usually carries a reset hint.
RETRYABLE_STATUS = frozenset({500, 502, 503, 529})


class RetryExhausted(RuntimeError):
    """Every attempt failed; carries the last underlying error."""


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
    ) -> Any:
        """Call ``attempt(n)`` until it succeeds or retries are exhausted.

        ``classify(exc, attempt)`` returns one of:

        * ``"retry"``  -- transient, back off and try again
        * ``"auth"``   -- credential may have been refreshed; ``before`` runs
          again and the attempt is repeated without counting as a fresh
          backoff step
        * ``"raise"``  -- terminal; re-raise immediately
        """
        last_err: BaseException | None = None
        for n in range(self.max_retries):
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
                    # One credential refresh per request; a second 401 is real.
                    if n == 0:
                        log.warning("%s 401, re-authenticated and retrying", self.label)
                        continue
                    raise
                if n == self.max_retries - 1:
                    break
                wait = self.sleep_for(n)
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
