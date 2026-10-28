"""Persistent store for the ranked free-model list.

Data lives at ``~/.ryu/freebie_models.json``.

The store is intentionally a thin wrapper around JSON so the file is human-
readable and easily edited or versioned.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any

from .models import RankedFreeModel

log = logging.getLogger("ryu.freebie")

STORE_PATH = Path.home() / ".ryu" / "freebie_models.json"
SCORE_TTL = 7 * 86_400

#: First cooldown after a transient failure; doubles per consecutive strike.
COOLDOWN_BASE = 60.0
COOLDOWN_MAX = 900.0


class FreeModelStore:
    """Load / save ranked free models and track per-session failures.

    Persistent blacklist:
        Models with 0.0 quality/throughput/availability are stored in the
        blacklist to skip probing them in future runs. The blacklist can be
        cleared by force_reprobe_all=True in refresh_free_models().
    """

    def __init__(self, path: Path = STORE_PATH) -> None:
        self.path = path
        self._models: list[RankedFreeModel] = []
        self._fetched_at: float = 0.0
        # model id -> epoch when it may be retried. A cooldown, not a
        # permanent ban: a 429 storm at 3am used to blacklist every model for
        # the rest of the process, so an overnight drive died for good the
        # first time the free tier throttled. Rate limits lift; so does this.
        self._session_failures: dict[str, float] = {}
        self._strikes: dict[str, int] = {}
        self._blacklisted: dict[str, str] = {}

    def load(self) -> None:
        """Load from disk.  Silently returns empty list if file missing/corrupt."""
        if not self.path.exists():
            log.debug("freebie store not found at %s", self.path)
            return
        try:
            raw: dict[str, Any] = json.loads(self.path.read_text())
            self._fetched_at = raw.get("fetched_at", 0.0)
            models_raw: list[dict] = raw.get("models", [])
            self._models = [RankedFreeModel.from_dict(m) for m in models_raw]
            self._blacklisted = raw.get("blacklisted", {})
            log.debug(
                "freebie store: loaded %d models, %d blacklisted",
                len(self._models),
                len(self._blacklisted),
            )
        except Exception as exc:
            log.warning("freebie store: failed to load %s: %s", self.path, exc)
            self._models = []
            self._blacklisted = {}

    def save(self, models: list[RankedFreeModel]) -> None:
        """Persist *models* (should already be sorted best-first) to disk."""
        self._models = models
        self._fetched_at = time.time()
        payload: dict[str, Any] = {
            "fetched_at": self._fetched_at,
            "version": "2",
            "models": [m.to_dict() for m in models],
            "blacklisted": self._blacklisted,
        }
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(payload, indent=2))
            log.info(
                "freebie store: saved %d models, %d blacklisted to %s",
                len(models),
                len(self._blacklisted),
                self.path,
            )
        except Exception as exc:
            log.warning("freebie store: failed to save: %s", exc)

    def get_ranked(self, tools_required: bool = False) -> list[RankedFreeModel]:
        """Return models sorted best-first, excluding session failures.

        Only text->text models are ever returned; multimodal endpoints are
        filtered at ranking time (``_is_free``) but we guard here as well
        so that any models stored under an older probe version are also
        excluded from active use.

        Args:
            tools_required: if True, only include models that advertise tool
                            support (supports_tools=True).
        """
        cooling = self._cooling()
        out = [
            m
            for m in self._models
            if m.id not in cooling
            and m.id not in self._blacklisted
            and (not tools_required or m.supports_tools)
            and _is_text_only(m.modality)
        ]
        return sorted(out, key=lambda m: m.composite_score, reverse=True)

    def get_all_ranked(self) -> list[RankedFreeModel]:
        """All text->text models sorted best-first (including session failures)."""
        return sorted(
            [m for m in self._models if _is_text_only(m.modality)],
            key=lambda m: m.composite_score,
            reverse=True,
        )

    def is_stale(self) -> bool:
        """True if scores are older than SCORE_TTL or the store is empty."""
        return not self._models or (time.time() - self._fetched_at > SCORE_TTL)

    def is_empty(self) -> bool:
        return not self._models

    def _cooling(self) -> set[str]:
        now = time.time()
        return {m for m, until in self._session_failures.items() if until > now}

    def mark_session_failure(self, model_id: str, cooldown: float | None = None) -> float:
        """Put *model_id* on cooldown; exponential per consecutive strike.

        Returns the cooldown applied, in seconds.
        """
        strikes = self._strikes.get(model_id, 0) + 1
        self._strikes[model_id] = strikes
        cd = cooldown if cooldown is not None else min(COOLDOWN_MAX, COOLDOWN_BASE * 2 ** (strikes - 1))
        self._session_failures[model_id] = time.time() + cd
        log.info("freebie: %s cooling down %.0fs (strike %d)", model_id, cd, strikes)
        return cd

    def mark_success(self, model_id: str) -> None:
        """A model served a request: reset its strike count."""
        self._strikes.pop(model_id, None)
        self._session_failures.pop(model_id, None)

    def next_retry_in(self) -> float | None:
        """Seconds until the soonest cooling model is usable again (None if none cooling)."""
        now = time.time()
        pending = [until - now for until in self._session_failures.values() if until > now]
        return min(pending) if pending else None

    def clear_session_failures(self) -> None:
        self._session_failures.clear()
        self._strikes.clear()

    @property
    def session_failures(self) -> frozenset[str]:
        """Models currently cooling down."""
        return frozenset(self._cooling())

    def is_blacklisted(self, model_id: str) -> bool:
        """Check if model_id is in the persistent blacklist."""
        return model_id in self._blacklisted

    def blacklist_model(self, model_id: str, reason: str) -> None:
        """Add model_id to persistent blacklist with reason."""
        self._blacklisted[model_id] = reason
        log.info("freebie: blacklisted %s → %s", model_id, reason)

    def clear_blacklist(self) -> None:
        """Clear persistent blacklist (used when force_reprobe_all=True)."""
        count = len(self._blacklisted)
        self._blacklisted.clear()
        if count:
            log.info("freebie: cleared %d blacklisted models", count)

    @property
    def blacklisted(self) -> dict[str, str]:
        """Read-only view of blacklisted models."""
        return dict(self._blacklisted)

    def get_cached_model(self, model_id: str) -> RankedFreeModel | None:
        """Return cached model by ID if it exists and is not blacklisted."""
        if model_id in self._blacklisted:
            return None
        for m in self._models:
            if m.id == model_id:
                return m
        return None

    def format_table(self, limit: int = 30, active_model: str = "") -> str:
        models = self.get_all_ranked()
        if not models:
            return "No free models ranked yet. Run /free-refresh to benchmark."
        age_s = int(time.time() - self._fetched_at)
        age_str = _human_age(age_s)
        lines = [f"Ranked free models ({len(models)} total, last refreshed {age_str} ago):"]
        lines.append(f"  {'#':>3}  {'Model':<52} {'Comp':>5} {'Qual':>5} {'Tput':>5} {'Avail':>5} {'Ctx':>6}")
        lines.append("  " + "-" * 85)
        for i, m in enumerate(models[:limit], 1):
            marker = " ←" if m.id == active_model else "  "
            fail_marker = " [FAIL]" if m.id in self.session_failures else ""
            ctx = f"{m.context_length // 1000}k" if m.context_length else "?"
            lines.append(
                f"  {i:>3}{marker} {m.id:<52} "
                f"{m.composite_score:>5.1f} {m.quality_score:>5.1f} "
                f"{m.throughput_score:>5.1f} {m.availability_score:>5.1f} "
                f"{ctx:>6}{fail_marker}"
            )
        if len(models) > limit:
            lines.append(f"  ... and {len(models) - limit} more")
        return "\n".join(lines)


def _is_text_only(modality: str) -> bool:
    """Return True iff the modality string represents pure text-in / text-out."""
    m = (modality or "text->text").lower()
    non_text = ("image", "audio", "video", "file")
    return not any(sig in m for sig in non_text)


def _human_age(seconds: float) -> str:
    if seconds < 60:
        return f"{int(seconds)}s"
    if seconds < 3600:
        return f"{int(seconds // 60)}m"
    if seconds < 86400:
        return f"{int(seconds // 3600)}h"
    return f"{int(seconds // 86400)}d"
