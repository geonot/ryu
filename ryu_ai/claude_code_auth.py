"""OAuth credential handling for the Claude Code (Pro/Max subscription) backend.

Claude Code authenticates a Pro/Max subscription with an OAuth access token
rather than an API key.  Those credentials live in one of three places:

1. ``CLAUDE_CODE_OAUTH_TOKEN`` — a long-lived token minted by
   ``claude setup-token`` (the supported path for non-interactive use).
2. ``~/.claude/.credentials.json`` — written by the Claude Code CLI on Linux
   and Windows after ``claude login``.
3. The macOS Keychain, under the ``Claude Code-credentials`` service.

Access tokens from (2)/(3) are short-lived and ship with a refresh token.  We
prefer to let the Claude Code CLI own refresh (re-reading the file when it has
rotated underneath us) and only refresh ourselves when the token has actually
expired.  Because Anthropic *rotates* the refresh token on every exchange, a
refresh we perform must be persisted back to the credential store — otherwise
the copy Claude Code holds is invalidated and the user is forced to re-login.
Write-back is therefore atomic (temp file + ``os.replace``), 0600, and
preserves every key we did not author.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

log = logging.getLogger("ryu")

# Claude Code's public OAuth client identifier (not a secret — it is the
# well-known client ID the CLI itself presents at the token endpoint).
CLIENT_ID = "9d1c250a-e61b-44d9-88ed-5944d1962f5e"
TOKEN_URL = "https://console.anthropic.com/v1/oauth/token"

CREDENTIALS_PATH = Path.home() / ".claude" / ".credentials.json"
KEYCHAIN_SERVICE = "Claude Code-credentials"
OAUTH_KEY = "claudeAiOauth"

#: Refresh this many seconds before the token actually expires, so a long
#: request started just under the wire does not die mid-flight.
EXPIRY_SKEW_SECONDS = 300


class ClaudeCodeAuthError(RuntimeError):
    """Raised when Claude Code credentials are missing or unusable."""


@dataclass
class ClaudeCodeCredentials:
    """A resolved Claude Code OAuth credential.

    ``expires_at`` is epoch **milliseconds** (matching the on-disk format); ``0``
    means "unknown", which is how setup-token credentials present themselves —
    those are treated as non-expiring since we have no refresh token for them.
    """

    access_token: str
    refresh_token: str = ""
    expires_at: int = 0
    scopes: list[str] = field(default_factory=list)
    subscription_type: str = ""
    rate_limit_tier: str = ""
    #: Where this credential came from: ``env`` | ``file`` | ``keychain``.
    source: str = ""
    #: Path the credential was read from (``file`` source only).
    path: Path | None = None

    @property
    def expires_in(self) -> float:
        """Seconds until expiry; ``inf`` when the expiry is unknown."""
        if not self.expires_at:
            return float("inf")
        return self.expires_at / 1000.0 - time.time()

    @property
    def stale(self) -> bool:
        """True when the token is expired or close enough that we should refresh."""
        return self.expires_in <= EXPIRY_SKEW_SECONDS

    @property
    def refreshable(self) -> bool:
        return bool(self.refresh_token)

    def describe(self) -> str:
        """One-line human-readable summary (never includes token material)."""
        bits = [f"source={self.source}"]
        if self.subscription_type:
            bits.append(f"plan={self.subscription_type}")
        if self.expires_at:
            mins = max(0, int(self.expires_in // 60))
            bits.append(f"expires_in={mins}m")
        return ", ".join(bits)


# ── Reading ───────────────────────────────────────────────────────────────


def _from_oauth_blob(blob: dict[str, Any], source: str, path: Path | None = None) -> ClaudeCodeCredentials | None:
    """Build credentials from a ``claudeAiOauth`` object, or ``None`` if unusable."""
    token = str(blob.get("accessToken") or "").strip()
    if not token:
        return None
    raw_expiry = blob.get("expiresAt") or 0
    try:
        expires_at = int(raw_expiry)
    except (TypeError, ValueError):
        expires_at = 0
    scopes = blob.get("scopes") or []
    return ClaudeCodeCredentials(
        access_token=token,
        refresh_token=str(blob.get("refreshToken") or "").strip(),
        expires_at=expires_at,
        scopes=[str(s) for s in scopes] if isinstance(scopes, list) else [],
        subscription_type=str(blob.get("subscriptionType") or ""),
        rate_limit_tier=str(blob.get("rateLimitTier") or ""),
        source=source,
        path=path,
    )


def read_credentials_file(path: Path | None = None) -> ClaudeCodeCredentials | None:
    """Read credentials from Claude Code's JSON credential store."""
    path = path or CREDENTIALS_PATH
    try:
        data = json.loads(path.read_text())
    except FileNotFoundError:
        return None
    except (OSError, json.JSONDecodeError) as e:
        log.warning("Claude Code credentials at %s are unreadable: %s", path, e)
        return None
    blob = data.get(OAUTH_KEY)
    if not isinstance(blob, dict):
        return None
    return _from_oauth_blob(blob, source="file", path=path)


def read_keychain_credentials() -> ClaudeCodeCredentials | None:
    """Read credentials from the macOS Keychain (no-op on other platforms)."""
    if sys.platform != "darwin":
        return None
    try:
        out = subprocess.run(
            ["security", "find-generic-password", "-s", KEYCHAIN_SERVICE, "-w"],
            capture_output=True,
            text=True,
            timeout=15,
        )
    except (OSError, subprocess.SubprocessError) as e:
        log.debug("Keychain lookup failed: %s", e)
        return None
    if out.returncode != 0 or not out.stdout.strip():
        return None
    try:
        data = json.loads(out.stdout.strip())
    except json.JSONDecodeError:
        return None
    blob = data.get(OAUTH_KEY)
    if not isinstance(blob, dict):
        return None
    return _from_oauth_blob(blob, source="keychain")


def load_credentials(
    token_override: str = "",
    path: Path | None = None,
) -> ClaudeCodeCredentials:
    """Resolve Claude Code credentials, raising :class:`ClaudeCodeAuthError` if absent.

    Resolution order: explicit override → ``CLAUDE_CODE_OAUTH_TOKEN`` →
    credential file → macOS Keychain.
    """
    token = (token_override or os.environ.get("CLAUDE_CODE_OAUTH_TOKEN", "")).strip()
    if token:
        return ClaudeCodeCredentials(access_token=token, source="env")

    creds = read_credentials_file(path) or read_keychain_credentials()
    if creds:
        return creds

    raise ClaudeCodeAuthError(
        "No Claude Code credentials found.\n"
        "Sign in with the Claude Code CLI (`claude`, then `/login`) to create\n"
        f"{path or CREDENTIALS_PATH}, or mint a long-lived token with\n"
        "`claude setup-token` and export it as CLAUDE_CODE_OAUTH_TOKEN."
    )


# ── Refreshing ────────────────────────────────────────────────────────────


def refresh_credentials(
    creds: ClaudeCodeCredentials,
    *,
    write_back: bool = True,
    timeout: float = 30.0,
) -> ClaudeCodeCredentials:
    """Exchange the refresh token for a new access token.

    Raises :class:`ClaudeCodeAuthError` when there is no refresh token or the
    token endpoint rejects the exchange (the usual cause being a refresh token
    that has itself expired, which needs an interactive re-login).
    """
    if not creds.refreshable:
        raise ClaudeCodeAuthError(
            "Claude Code access token has expired and no refresh token is available.\n"
            "Run `claude` to re-authenticate, or mint a fresh long-lived token with\n"
            "`claude setup-token` and export it as CLAUDE_CODE_OAUTH_TOKEN."
        )

    try:
        resp = httpx.post(
            TOKEN_URL,
            json={
                "grant_type": "refresh_token",
                "refresh_token": creds.refresh_token,
                "client_id": CLIENT_ID,
            },
            headers={"Content-Type": "application/json"},
            timeout=timeout,
        )
    except httpx.HTTPError as e:
        raise ClaudeCodeAuthError(f"Could not reach the Claude OAuth token endpoint: {e}") from e

    if resp.status_code != 200:
        raise ClaudeCodeAuthError(
            f"Claude Code token refresh failed (HTTP {resp.status_code}). "
            "Run `claude` to re-authenticate."
        )

    try:
        payload = resp.json()
    except ValueError as e:
        raise ClaudeCodeAuthError(f"Malformed response from the token endpoint: {e}") from e

    access_token = str(payload.get("access_token") or "").strip()
    if not access_token:
        raise ClaudeCodeAuthError("Token endpoint returned no access_token.")

    try:
        expires_in = int(payload.get("expires_in") or 0)
    except (TypeError, ValueError):
        expires_in = 0

    refreshed = ClaudeCodeCredentials(
        access_token=access_token,
        # The endpoint rotates the refresh token; fall back to the old one only
        # when the response omits it entirely.
        refresh_token=str(payload.get("refresh_token") or "").strip() or creds.refresh_token,
        expires_at=int((time.time() + expires_in) * 1000) if expires_in else 0,
        scopes=creds.scopes,
        subscription_type=creds.subscription_type,
        rate_limit_tier=creds.rate_limit_tier,
        source=creds.source,
        path=creds.path,
    )

    if write_back and refreshed.source == "file":
        _write_credentials_file(refreshed)

    return refreshed


def _write_credentials_file(creds: ClaudeCodeCredentials) -> None:
    """Persist refreshed credentials back to the store, atomically and 0600.

    Failures are logged, never raised: a successful refresh that we could not
    persist still lets *this* process work, it only means Claude Code will have
    to re-login later.
    """
    path = creds.path or CREDENTIALS_PATH
    try:
        try:
            data = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            data = {}
        if not isinstance(data, dict):
            data = {}

        blob = data.get(OAUTH_KEY)
        blob = dict(blob) if isinstance(blob, dict) else {}
        blob["accessToken"] = creds.access_token
        blob["refreshToken"] = creds.refresh_token
        blob["expiresAt"] = creds.expires_at
        if creds.scopes:
            blob["scopes"] = creds.scopes
        if creds.subscription_type:
            blob["subscriptionType"] = creds.subscription_type
        data[OAUTH_KEY] = blob

        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=".credentials-", suffix=".tmp")
        try:
            os.fchmod(fd, 0o600)
            with os.fdopen(fd, "w") as fh:
                json.dump(data, fh, indent=2)
            os.replace(tmp_name, path)
        except BaseException:
            os.unlink(tmp_name)
            raise
        os.chmod(path, 0o600)
    except OSError as e:
        log.warning("Could not persist refreshed Claude Code credentials to %s: %s", path, e)


def ensure_fresh(
    creds: ClaudeCodeCredentials,
    *,
    write_back: bool = True,
    path: Path | None = None,
) -> ClaudeCodeCredentials:
    """Return a non-stale credential, re-reading the store before refreshing.

    The Claude Code CLI may have rotated the token in the background, so a
    re-read is tried first — it is free and avoids burning a refresh-token
    rotation that would invalidate the CLI's own copy.
    """
    if not creds.stale:
        return creds

    if creds.source in ("file", "keychain"):
        on_disk = read_credentials_file(path or creds.path) if creds.source == "file" else read_keychain_credentials()
        if on_disk and not on_disk.stale:
            log.debug("Claude Code token was refreshed externally; picked up the new one.")
            return on_disk
        if on_disk:
            creds = on_disk

    return refresh_credentials(creds, write_back=write_back)
