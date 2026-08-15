"""Secret redaction for anything ryu persists to disk.

Motivation, concretely: ``.ryu/audit.log`` grew to 5.7 MB of every tool call
ever made — full inputs plus a 500-char result preview — with no redaction and
no bound. It contained a live GitHub PAT, captured from a ``bash`` command
line, in plaintext, world-readable, forever. Gitignored, so never committed,
but trivially exfiltrated by any tool call that can read a file.

Design decisions worth stating:

* **Redact at WRITE time, not read time.** A read-time filter leaves the
  plaintext on disk; only write-time redaction means the secret was never
  persisted at all.
* **Pattern-based, not entropy-based.** Shannon-entropy heuristics fire on
  base64 blobs, minified JS, UUIDs and git hashes — all of which appear
  constantly in this log — and would gut the audit trail's usefulness while
  still missing structured-but-low-entropy tokens. Known credential shapes are
  high-precision; the residual risk is an unknown vendor format, which is
  cheaper to add than a false-positive storm is to debug.
* **Preserve a fingerprint.** ``<redacted:github_pat>`` keeps the audit trail
  legible ("a PAT was passed here") without the value. Length is not emitted:
  it narrows a brute-force search.
* **Never raise.** Redaction failing must not break a tool call, so
  :func:`redact` is total — on any internal error it returns a safe constant
  rather than the input.
"""

from __future__ import annotations

import re
from typing import Any

#: (label, compiled pattern). Order matters only for readability; every
#: pattern is applied. Patterns match the SECRET ITSELF so surrounding context
#: (the command that used it) survives in the log.
_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    # ── version-control / CI tokens ───────────────────────────────────
    ("github_pat", re.compile(r"github_pat_[A-Za-z0-9_]{20,}")),
    ("github_token", re.compile(r"gh[pousr]_[A-Za-z0-9]{16,}")),
    ("gitlab_token", re.compile(r"glpat-[A-Za-z0-9_\-]{16,}")),
    # ── model providers ───────────────────────────────────────────────
    # sk-ant-… before the generic sk-… so the specific label wins.
    ("anthropic_key", re.compile(r"sk-ant-[A-Za-z0-9_\-]{16,}")),
    ("openrouter_key", re.compile(r"sk-or-v?\d*-?[A-Za-z0-9_\-]{16,}")),
    ("openai_key", re.compile(r"sk-(?:proj-)?[A-Za-z0-9_\-]{20,}")),
    ("google_key", re.compile(r"AIza[A-Za-z0-9_\-]{30,}")),
    ("hf_token", re.compile(r"hf_[A-Za-z0-9]{20,}")),
    # ── cloud ─────────────────────────────────────────────────────────
    ("aws_access_key", re.compile(r"(?:AKIA|ASIA|AROA|AIDA)[0-9A-Z]{16}")),
    ("slack_token", re.compile(r"xox[abprs]-[A-Za-z0-9\-]{10,}")),
    ("stripe_key", re.compile(r"[sr]k_(?:live|test)_[A-Za-z0-9]{16,}")),
    ("npm_token", re.compile(r"npm_[A-Za-z0-9]{30,}")),
    # ── generic shapes ────────────────────────────────────────────────
    ("jwt", re.compile(r"eyJ[A-Za-z0-9_\-]{8,}\.eyJ[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}")),
    ("private_key", re.compile(
        r"-----BEGIN[ A-Z]*PRIVATE KEY-----.*?-----END[ A-Z]*PRIVATE KEY-----",
        re.DOTALL,
    )),
    # `Authorization: Bearer <tok>` / `-H "authorization: token <tok>"`.
    # Keeps the header name, drops the credential.
    ("auth_header", re.compile(
        r"(?i)(authorization\s*[:=]\s*)(?:bearer|token|basic)?\s*[A-Za-z0-9_\-\.=/+]{16,}"
    )),
    # KEY=value / KEY: value where the NAME says secret. Value may be quoted.
    # The negative lookahead stops the marker we just wrote from matching as a
    # value on a second pass — without it, redaction is not idempotent and
    # `has_secret()` reports a false positive on an already-clean file.
    ("env_secret", re.compile(
        r"(?i)\b([A-Z0-9_]*(?:SECRET|PASSWORD|PASSWD|TOKEN|API[_-]?KEY|ACCESS[_-]?KEY|CREDENTIAL)[A-Z0-9_]*)"
        r"(\s*[:=]\s*)"
        r"(?!\"?<redacted:)"
        r"(\"[^\"]{6,}\"|'[^']{6,}'|[^\s;&|'\"]{6,})"
    )),
]

#: Substituted when redaction itself fails — fail closed, never leak.
_FAILSAFE = "<redacted:error>"


def redact(text: str) -> str:
    """Return *text* with known credential shapes replaced by markers.

    Total function: never raises, never returns the input on failure.
    """
    if not text:
        return text
    try:
        for label, pattern in _PATTERNS:
            if label == "auth_header":
                text = pattern.sub(rf"\1<redacted:{label}>", text)
            elif label == "env_secret":
                text = pattern.sub(rf"\1\2<redacted:{label}>", text)
            else:
                text = pattern.sub(f"<redacted:{label}>", text)
        return text
    except Exception:
        return _FAILSAFE


def redact_obj(obj: Any, _depth: int = 0) -> Any:
    """Recursively redact strings inside dicts/lists/tuples.

    Depth-bounded: tool inputs are arbitrary JSON and a pathological nesting
    should degrade, not blow the stack during a log write.
    """
    if _depth > 12:
        return "<redacted:too-deep>"
    if isinstance(obj, str):
        return redact(obj)
    if isinstance(obj, dict):
        return {k: redact_obj(v, _depth + 1) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [redact_obj(v, _depth + 1) for v in obj]
    return obj


def has_secret(text: str) -> bool:
    """True if *text* contains anything :func:`redact` would remove."""
    return bool(text) and redact(text) != text
