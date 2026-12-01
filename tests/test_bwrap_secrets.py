"""Task 100: the bwrap jail masks the same secret paths the file tools refuse."""

from __future__ import annotations

import shlex
import shutil
import subprocess
from pathlib import Path

import pytest

from ryu_ai.sandbox import SECRET_READ_DENY_DIRS, SECRET_READ_DENY_FILES, SandboxPolicy


def _home(tmp_path: Path, monkeypatch) -> Path:
    # Inside the project: bwrap mounts a fresh /tmp, so a home under tmp_path would be
    # hidden anyway; the project bind is what makes it visible and the mask must win.
    home = tmp_path / "proj" / "home"
    (home / ".ssh").mkdir(parents=True)
    (home / ".ssh" / "id_ed25519").write_text("SSHKEY")
    (home / ".aws").mkdir()
    (home / ".netrc").write_text("NETRCPW")
    monkeypatch.setenv("HOME", str(home))
    return home


def _policy(tmp_path: Path) -> SandboxPolicy:
    proj = tmp_path / "proj"
    proj.mkdir(exist_ok=True)
    return SandboxPolicy(mode="jail", project_root=proj, data_root=proj / ".ryu")


def test_bwrap_argv_masks_existing_secret_dirs_and_files(tmp_path, monkeypatch):
    """bwrap bound / read-only with no overlays, so a jailed shell could cat ~/.ssh/id_*."""
    home = _home(tmp_path, monkeypatch)
    argv = shlex.split(_policy(tmp_path)._bwrap_command("true", str(tmp_path / "proj")))
    pairs = set(zip(argv, argv[1:], strict=False))
    triples = set(zip(argv, argv[1:], argv[2:], strict=False))
    assert ("--tmpfs", str(home / ".ssh")) in pairs
    assert ("--tmpfs", str(home / ".aws")) in pairs
    assert ("--ro-bind", "/dev/null", str(home / ".netrc")) in triples
    masked = {p for _, p in pairs} | {t[2] for t in triples}
    for raw in (*SECRET_READ_DENY_DIRS, *SECRET_READ_DENY_FILES):
        target = Path(raw.replace("~", str(home), 1))
        assert (str(target) in masked) == target.exists(), raw
    last_bind = max(i for i, a in enumerate(argv) if a == "--bind")
    assert argv.index(str(home / ".ssh")) > last_bind


@pytest.mark.skipif(shutil.which("bwrap") is None, reason="bwrap not installed")
def test_bwrap_live_cannot_read_secrets(tmp_path, monkeypatch):
    home = _home(tmp_path, monkeypatch)
    cmd = _policy(tmp_path)._bwrap_command(f"cat {home}/.ssh/id_ed25519 {home}/.netrc; echo done", str(tmp_path))
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=30)
    if "done" not in r.stdout:
        pytest.skip(f"bwrap present but unusable here: {r.stderr[:200]}")
    probe = _policy(tmp_path)._bwrap_command(f"cat {home}/proof.txt", str(tmp_path))
    (home / "proof.txt").write_text("VISIBLE")
    assert "VISIBLE" in subprocess.run(probe, shell=True, capture_output=True, text=True, timeout=30).stdout
    assert "SSHKEY" not in r.stdout and "NETRCPW" not in r.stdout
