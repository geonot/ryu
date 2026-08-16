"""Data models for the freebie free-model manager.

Every free model that passes the OpenRouter API filter gets a RankedFreeModel
entry.  After benchmarking, composite_score (0–10) drives the fallback order
inside FreebieClient.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

PROBE_VERSION = "5"


@dataclass
class ProbeDetail:
    """Per-probe breakdown stored alongside the composite score."""

    quality_raw: float = 0.0
    quality_responses: list[str] = field(default_factory=list)

    ttft_ms: float = 0.0
    tokens_per_sec: float = 0.0
    output_tokens: int = 0

    responded: bool = False
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ProbeDetail:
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

    id: str
    name: str = ""
    context_length: int = 0
    max_completion_tokens: int = 0
    supports_tools: bool = False
    modality: str = "text->text"

    quality_score: float = 0.0
    throughput_score: float = 0.0
    availability_score: float = 0.0
    composite_score: float = 0.0

    last_tested: float = 0.0
    probe_version: str = PROBE_VERSION
    probe: ProbeDetail = field(default_factory=ProbeDetail)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["probe"] = self.probe.to_dict()
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> RankedFreeModel:
        probe_raw = d.pop("probe", {})
        obj = cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})
        obj.probe = ProbeDetail.from_dict(probe_raw)
        return obj

    def __lt__(self, other: RankedFreeModel) -> bool:
        """Higher composite_score ranks first (for sorted(..., reverse=True))."""
        return self.composite_score < other.composite_score
