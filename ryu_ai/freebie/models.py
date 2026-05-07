"""Data models for the freebie free-model manager.

Every free model that passes the OpenRouter API filter gets a RankedFreeModel
entry.  After benchmarking, composite_score (0–10) drives the fallback order
inside FreebieClient.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any

# Bump this when the probe methodology changes so stale scores are invalidated.
# v5: Added persistent blacklist + caching of valid models to skip re-probing.
PROBE_VERSION = "5"


@dataclass
class ProbeDetail:
    """Per-probe breakdown stored alongside the composite score."""

    # Quality probe results
    quality_raw: float = 0.0          # 0–10 from the LLM judge
    quality_responses: list[str] = field(default_factory=list)

    # Throughput probe results
    ttft_ms: float = 0.0              # time-to-first-token in milliseconds
    tokens_per_sec: float = 0.0       # generation speed
    output_tokens: int = 0            # tokens generated in the throughput probe

    # Availability: did the model respond at all during ranking pass?
    responded: bool = False
    error: str = ""                   # last error message if probe failed

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ProbeDetail":
        return cls(
            quality_raw=d.get("quality_raw", 0.0),
            quality_responses=d.get("quality_responses", []),
            ttft_ms=d.get("ttft_ms", 0.0),
            tokens_per_sec=d.get("tokens_per_sec", 0.0),
            output_tokens=d.get("output_tokens", 0),
            responded=d.get("responded", False),
            error=d.get("error", ""),
        )


@dataclass
class RankedFreeModel:
    """A free OpenRouter model with ranking scores.

    Composite score formula (all sub-scores normalised 0–10):
        composite = quality * 0.60 + availability * 0.20 + throughput * 0.20

    Higher is better.  Models that failed to respond score 0 composite and
    are sorted to the bottom.
    """

    id: str                           # OpenRouter model ID, e.g. "meta-llama/llama-3.1-8b-instruct:free"
    name: str = ""
    context_length: int = 0
    max_completion_tokens: int = 0
    supports_tools: bool = False
    modality: str = "text->text"

    # Scores (0–10)
    quality_score: float = 0.0
    throughput_score: float = 0.0     # normalised tokens/sec
    availability_score: float = 0.0  # 10 if responded, 0 if not
    composite_score: float = 0.0

    last_tested: float = 0.0          # unix timestamp
    probe_version: str = PROBE_VERSION
    probe: ProbeDetail = field(default_factory=ProbeDetail)

    # ── serialisation ────────────────────────────────────────────────

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["probe"] = self.probe.to_dict()
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "RankedFreeModel":
        probe_raw = d.pop("probe", {})
        obj = cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})
        obj.probe = ProbeDetail.from_dict(probe_raw)
        return obj

    def __lt__(self, other: "RankedFreeModel") -> bool:
        """Higher composite_score ranks first (for sorted(..., reverse=True))."""
        return self.composite_score < other.composite_score
