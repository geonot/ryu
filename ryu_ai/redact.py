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

_SECRET_KEY = (
    r"[A-Z0-9_]*(?:SECRET|PASSWORD|PASSWD|(?<![A-Z0-9])PASS(?![A-Z0-9])|TOKEN"
    r"|API[_-]?KEY|ACCESS[_-]?KEY|CREDENTIAL)"
    # A key whose secret word is a *modifier* rather than the thing
    # being held is structural config, not a credential:
    # `max_context_token_count=180_000`, `credential_path=/etc/creds`.
    # Without this the audit log cannot record ryu's own context
    # settings, and `has_secret` fires on any doc quoting them.
    r"(?!_?(?:COUNT|LIMIT|BUDGET|PATH|FILE|DIR|URL|URI|NAME|LABEL|TYPE|MODE|FLAG|SIZE|LENGTH|LEN"
    r"|MAX|MIN|CAP|QUOTA|RATIO|PCT|PERCENT|WINDOW|THRESHOLD|TIMEOUT|TTL|EXPIRY|EXPIRES|AGE"
    r"|HEADER|FIELD|SOURCE|PATTERN|REGEX|PROMPT|PREFIX|SUFFIX|HINT|SCHEMA|COLUMN)\b)"
    r"[A-Z0-9_]*"
)
_SECRET_KEY_RE = re.compile(rf"(?i){_SECRET_KEY}")

_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("github_pat", re.compile(r"github_pat_[A-Za-z0-9_]{20,}")),
    ("github_token", re.compile(r"gh[pousr]_[A-Za-z0-9]{16,}")),
    ("gitlab_token", re.compile(r"glpat-[A-Za-z0-9_\-]{16,}")),
    ("anthropic_key", re.compile(r"sk-ant-[A-Za-z0-9_\-]{16,}")),
    ("openrouter_key", re.compile(r"sk-or-v?\d*-?[A-Za-z0-9_\-]{16,}")),
    # Venice keys are the whole string including the VENICE_ADMIN_KEY_ prefix
    # (the prefix behaves like `sk-`; the bare suffix 401s). The generic
    # env_secret rule below misses this when the variable is named `KEY`
    # rather than something containing API_KEY/TOKEN/SECRET — which is exactly
    # how it appeared in audit.log.
    ("venice_key", re.compile(r"VENICE_ADMIN_KEY_[A-Za-z0-9_\-]{16,}")),
    ("openai_key", re.compile(r"sk-(?:proj-)?[A-Za-z0-9_\-]{20,}")),
    ("google_key", re.compile(r"AIza[A-Za-z0-9_\-]{30,}")),
    ("hf_token", re.compile(r"hf_[A-Za-z0-9]{20,}")),
    ("aws_access_key", re.compile(r"(?:AKIA|ASIA|AROA|AIDA)[0-9A-Z]{16}")),
    ("slack_token", re.compile(r"xox[abprs]-[A-Za-z0-9\-]{10,}")),
    ("stripe_key", re.compile(r"[sr]k_(?:live|test)_[A-Za-z0-9]{16,}")),
    ("npm_token", re.compile(r"npm_[A-Za-z0-9]{30,}")),
    ("jwt", re.compile(r"eyJ[A-Za-z0-9_\-]{8,}\.eyJ[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}")),
    (
        "private_key",
        re.compile(
            r"-----BEGIN[ A-Z]*PRIVATE KEY-----(?:.*?-----END[ A-Z]*PRIVATE KEY-----|.*\Z)",
            re.DOTALL,
        ),
    ),
    ("auth_header", re.compile(r"(?i)(authorization[\"']?\s*[:=]\s*[\"']?)(?:bearer|token|basic)?\s*[A-Za-z0-9_\-\.=/+]{16,}")),
    (
        "env_secret",
        re.compile(
            rf"(?i)\b({_SECRET_KEY})"
            r"([\"']?\s*[:=]\s*)"
            r"(?!\"?<redacted:)"
            r"((?:bearer|token|basic)\s+[^\s;&|'\"]{6,}|\"[^\"]{6,}\"|'[^']{6,}'|[^\s;&|'\"]{6,})"
        ),
    ),
    ("url_creds", re.compile(r"(?i)(\b[a-z][a-z0-9+.\-]*://[^:/\s@]+:)(?!<redacted:)(?!\d+(?:/|$))[^@\s]+@")),
    (
        "cli_secret",
        re.compile(
            r"(?i)((?<!\S)(?:--?(?:password|passwd|pass|token|secret|api-key)(?:\s+|=)"
            r"|-u\s+[^:\s]+:))(?!<redacted:)(?:\"[^\"]{4,}\"|'[^']{4,}'|[^\s;&|]{4,})"
        ),
    ),
]

_TEMPLATES = {
    "auth_header": r"\1<redacted:auth_header>",
    "env_secret": r"\1\2<redacted:env_secret>",
    "url_creds": r"\1<redacted:url_creds>@",
    "cli_secret": r"\1<redacted:cli_secret>",
}

_FAILSAFE = "<redacted:error>"


def redact(text: str) -> str:
    """Return *text* with known credential shapes replaced by markers.

    Total function: never raises, never returns the input on failure.
    """
    if not text:
        return text
    try:
        for label, pattern in _PATTERNS:
            text = pattern.sub(_TEMPLATES.get(label, f"<redacted:{label}>"), text)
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
        return {
            k: "<redacted:key_secret>"
            if isinstance(v, str) and v and isinstance(k, str) and _SECRET_KEY_RE.fullmatch(k)
            else redact_obj(v, _depth + 1)
            for k, v in obj.items()
        }
    if isinstance(obj, (list, tuple)):
        return [redact_obj(v, _depth + 1) for v in obj]
    return obj


def has_secret(text: str) -> bool:
    """True if *text* contains anything :func:`redact` would remove."""
    return bool(text) and redact(text) != text
