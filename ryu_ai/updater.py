"""`/update`: find out how ryu was installed, then upgrade it the same way.

Every external effect (HTTP, subprocess) goes through the injectable ``run``
and ``fetch`` parameters so tests never touch the network or the real
environment. The running process keeps the old code in memory whatever
happens here; the result always says so.
"""

from __future__ import annotations

import json
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse
from urllib.request import url2pathname

DIST = "ryu-ai"
PYPI_URL = f"https://pypi.org/pypi/{DIST}/json"
TIMEOUT_S = 180

Runner = Callable[..., subprocess.CompletedProcess]
Fetcher = Callable[[str], dict[str, Any]]
Progress = Callable[[str], None] | None


@dataclass
class Install:
    kind: str  # "editable" | "pipx" | "uv" | "pip"
    version: str
    source: Path | None = None


def _run(cmd: list[str], **kw: Any) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=TIMEOUT_S, **kw)


def _fetch(url: str) -> dict[str, Any]:
    import httpx

    resp = httpx.get(url, timeout=10.0, follow_redirects=True)
    resp.raise_for_status()
    return resp.json()


def is_newer(latest: str, current: str) -> bool:
    """True when *latest* is a strictly higher version than *current*."""
    try:
        from packaging.version import Version

        return Version(latest) > Version(current)
    except Exception:  # noqa: BLE001 - packaging absent or a non-PEP 440 string
        def key(v: str) -> tuple[int, ...]:
            return tuple(int(p) for p in v.strip().split(".") if p.isdigit())

        try:
            return key(latest) > key(current)
        except ValueError:
            return latest.strip() != current.strip()


def detect_install(dist: Any = None, code_root: Path | None = None) -> Install:
    """How the running ryu was installed, from its dist-info and where its code lives.

    Code imported from a git checkout with a ``pyproject.toml`` is a source
    install whatever the metadata says (legacy ``.egg-info`` develop installs
    write no ``direct_url.json``); upgrading it from PyPI would shadow the
    checkout instead of updating it.
    """
    from importlib import metadata

    root = code_root or Path(__file__).resolve().parent.parent
    if (root / ".git").exists() and (root / "pyproject.toml").is_file():
        try:
            version = str(dist.version) if dist is not None else metadata.version(DIST)
        except metadata.PackageNotFoundError:
            version = "?"
        return Install("editable", version, root)
    if dist is None:
        try:
            dist = metadata.distribution(DIST)
        except metadata.PackageNotFoundError:
            return Install("editable", "?", Path(__file__).resolve().parent.parent)
    version = str(dist.version)
    try:
        direct = json.loads(dist.read_text("direct_url.json") or "{}")
    except (ValueError, OSError):
        direct = {}
    if (direct.get("dir_info") or {}).get("editable"):
        url = str(direct.get("url") or "")
        src = (
            Path(url2pathname(urlparse(url).path))
            if url.startswith("file://")
            else Path(__file__).resolve().parent.parent
        )
        return Install("editable", version, src)
    if "pipx" in Path(sys.prefix).parts:
        return Install("pipx", version)
    installer = (dist.read_text("INSTALLER") or "").strip().lower()
    return Install("uv" if installer == "uv" else "pip", version)


def _tail(proc: subprocess.CompletedProcess) -> str:
    text = ((proc.stderr or "") + (proc.stdout or "")).strip()
    return "\n".join(text.splitlines()[-8:]) or f"exit {proc.returncode}"


def _hint(text: str) -> str:
    low = text.lower()
    if "permission" in low or "errno 13" in low:
        return "\nPermission denied: use the environment ryu runs from, or a user/venv install."
    if any(k in low for k in ("network", "connection", "resolve", "timed out", "could not fetch")):
        return "\nNetwork problem: check connectivity, then retry /update."
    return ""


def installed_version(run: Runner = _run) -> str:
    """Version on disk, read by a fresh interpreter (this one caches the old code)."""
    code = f"import importlib.metadata as m; print(m.version({DIST!r}))"
    proc = run([sys.executable, "-c", code])
    return (proc.stdout or "").strip() if proc.returncode == 0 else "?"


def _restart_note(old: str, new: str) -> str:
    return (
        f"Updated ryu {old} → {new}. This process still runs {old}: restart ryu to load it "
        "(managed orchestrator prompts refresh on the next boot)."
    )


def _update_editable(inst: Install, check: bool, run: Runner, say: Callable[[str], None]) -> str:
    src = inst.source
    if src is None or not (src / ".git").exists():
        return f"ryu {inst.version} is an editable install at {src} without git — update that checkout by hand."
    git = ["git", "-C", str(src)]
    say(f"editable checkout at {src}: fetching…")
    fetch = run([*git, "fetch", "--quiet"])
    if fetch.returncode != 0:
        return f"git fetch failed in {src}:\n{_tail(fetch)}{_hint(_tail(fetch))}"
    behind = run([*git, "rev-list", "--count", "HEAD..@{u}"])
    if behind.returncode != 0:
        return f"{src}: current branch has no upstream — nothing to pull.\n{_tail(behind)}"
    count = int((behind.stdout or "0").strip() or 0)
    if count == 0:
        return f"ryu {inst.version} (editable, {src}) is up to date with its upstream."
    if check:
        return f"ryu {inst.version} (editable, {src}) is {count} commit(s) behind upstream. /update to pull."
    dirty = run([*git, "status", "--porcelain", "--untracked-files=no"])
    if (dirty.stdout or "").strip():
        return (
            f"{src} has uncommitted changes — refusing to pull {count} commit(s). "
            "Commit or stash them, then /update again."
        )
    say(f"pulling {count} commit(s)…")
    pull = run([*git, "pull", "--ff-only", "--quiet"])
    if pull.returncode != 0:
        return f"git pull --ff-only failed (diverged?):\n{_tail(pull)}"
    say("reinstalling (pip install -e .)…")
    pip = run([sys.executable, "-m", "pip", "install", "-e", "."], cwd=str(src))
    if pip.returncode != 0:
        return f"Pulled, but pip install -e . failed:\n{_tail(pip)}{_hint(_tail(pip))}"
    return _restart_note(inst.version, installed_version(run))


def upgrade_command(kind: str) -> list[str]:
    if kind == "pipx":
        return ["pipx", "upgrade", DIST]
    if kind == "uv":
        return ["uv", "pip", "install", "--python", sys.executable, "--upgrade", DIST]
    return [sys.executable, "-m", "pip", "install", "--upgrade", DIST]


def update(
    arg: str = "",
    *,
    progress: Progress = None,
    run: Runner = _run,
    fetch: Fetcher = _fetch,
    install: Install | None = None,
) -> str:
    """Check for (and unless ``arg == 'check'``, install) the latest ryu."""
    sub = arg.strip().lower()
    if sub not in ("", "check"):
        return "Usage: /update [check]"
    check = sub == "check"

    def say(msg: str) -> None:
        if progress:
            progress(msg)

    inst = install or detect_install()
    try:
        if inst.kind == "editable":
            return _update_editable(inst, check, run, say)
        say("checking PyPI…")
        try:
            latest = str(fetch(PYPI_URL)["info"]["version"])
        except Exception as exc:  # noqa: BLE001 - offline must answer, not raise
            return f"Could not reach PyPI ({exc}). You are on ryu {inst.version}; retry when online."
        if not is_newer(latest, inst.version):
            return f"ryu {inst.version} is up to date (latest {latest})."
        if check:
            return f"ryu {latest} is available (you have {inst.version}). /update to install."
        cmd = upgrade_command(inst.kind)
        say(f"upgrading {inst.version} → {latest} via {inst.kind}…")
        proc = run(cmd)
        if proc.returncode != 0:
            out = _tail(proc)
            return f"`{' '.join(cmd)}` failed:\n{out}{_hint(out)}"
        now = installed_version(run)
        if now != latest:
            return f"Upgrade ran but the installed version reads {now}, expected {latest}."
        return _restart_note(inst.version, now)
    except FileNotFoundError as exc:
        return f"Required tool not found: {exc.filename or exc}. Install it or update with pip."
    except subprocess.TimeoutExpired as exc:
        return f"Timed out after {exc.timeout:.0f}s running {' '.join(map(str, exc.cmd))}."
