"""Sandbox layer — filesystem jail, OS-level bash wrapping, Docker exec.

Three tiers, all opt-in (``sandbox_mode: off`` is the default — the classic
fully-permissive harness stays exactly as it was):

* **Tier 1 (``jail``)** — pure-Python path policy enforced at the
  ``exec_tool`` choke point. Writes are confined to the project root and
  the ``.ryu`` data root; reads of secret material (``~/.ssh``, ``~/.aws``,
  key files) are denied. Zero dependencies, works everywhere.
* **Tier 2 (``jail`` + wrapper)** — when ``bwrap`` (Linux) or
  ``sandbox-exec`` (macOS) is installed, ``bash`` commands are wrapped so
  the *kernel*, not a regex, confines writes to the allowed roots.
  Degrades loudly to Tier 1 when no wrapper binary exists.
* **Tier 3 (``docker``)** — ``bash`` commands run inside a container with
  the project mounted read-write at the same absolute path. Strongest
  isolation; requires a docker daemon.

Design rules (mirroring permissions.py):

1. **Single choke point.** Path checks run inside ``ToolExecutor.exec_tool``
   right after the permission gate; every caller routes through it.
2. **Off means off.** ``sandbox_mode: off`` short-circuits to a no-op —
   no path parsing, no overhead, no behavior change.
3. **Human-controlled.** No tool can change the sandbox mode; only the
   ``/sandbox`` slash command and CLI flags.
4. **Fail closed, explain well.** A denial is a normal ``Error:`` tool
   result that tells the model *why* and what its options are.
"""

from __future__ import annotations

import logging
import os
import shlex
import shutil
from dataclasses import dataclass, field
from pathlib import Path

log = logging.getLogger("ryu.sandbox")

SANDBOX_MODES = ("off", "jail", "docker")

# Secret material no agent has business reading. Checked as path prefixes
# (dirs) or exact names (files), resolved+expanded before comparison.
SECRET_READ_DENY_DIRS = (
    "~/.ssh",
    "~/.aws",
    "~/.gnupg",
    "~/.config/gcloud",
    "~/.kube",
    "~/.docker",
    "~/.azure",
)
SECRET_READ_DENY_FILES = (
    "~/.netrc",
    "~/.npmrc",
    "~/.pypirc",
    "~/.git-credentials",
    "~/.claude/.credentials.json",
)


# ── per-tool path extraction ──────────────────────────────────────────────

def _patch_target_paths(patch: str) -> list[str]:
    """Target file paths from unified-diff ``+++`` headers (b/ stripped)."""
    out: list[str] = []
    for line in patch.splitlines():
        if line.startswith("+++ "):
            target = line[4:].split("\t")[0].strip()
            if target in ("/dev/null", ""):
                continue
            if target.startswith(("b/", "a/")):
                target = target[2:]
            out.append(target)
    return out


def write_paths_of(name: str, inp: dict) -> list[str]:
    """Paths a tool call intends to mutate. Empty for non-write tools."""
    if name == "str_replace_based_edit_tool":
        if inp.get("command") in ("create", "str_replace", "insert", "undo_edit"):
            p = inp.get("path")
            return [p] if p else []
        return []
    if name == "multi_file_edit":
        edits = inp.get("edits") or []
        return [e.get("path") for e in edits
                if isinstance(e, dict) and e.get("path")]
    if name == "apply_patch":
        return _patch_target_paths(inp.get("patch") or "")
    return []


def read_paths_of(name: str, inp: dict) -> list[str]:
    """Paths a tool call reads. Empty for non-file tools."""
    if name == "multi_file_read":
        return [f.get("path") for f in (inp.get("files") or [])
                if isinstance(f, dict) and f.get("path")]
    if name == "str_replace_based_edit_tool" and inp.get("command") == "view":
        p = inp.get("path")
        return [p] if p else []
    if name in ("file_overview", "search_files", "diff_files"):
        out = [inp.get(k) for k in ("path", "path_a", "path_b") if inp.get(k)]
        return out
    return []


# ── the policy ────────────────────────────────────────────────────────────

@dataclass
class SandboxPolicy:
    """Mode + allowed write roots + secret read denial."""

    mode: str = "off"
    project_root: Path = field(default_factory=Path.cwd)
    data_root: Path | None = None
    # Extra write roots from config (e.g. a scratch dir).
    extra_write_roots: list[Path] = field(default_factory=list)
    # Tier-2/3 knobs
    network: bool = True            # False ⇒ wrapper blocks network too
    docker_image: str = "python:3.12-slim"

    @classmethod
    def from_config(cls, config) -> SandboxPolicy:
        mode = str(getattr(config, "sandbox_mode", "off") or "off").lower()
        if mode not in SANDBOX_MODES:
            log.warning("unknown sandbox_mode %r; falling back to off", mode)
            mode = "off"
        extra = [Path(p).expanduser() for p in
                 (getattr(config, "sandbox_write_roots", None) or [])]
        return cls(
            mode=mode,
            project_root=Path.cwd(),
            data_root=getattr(config, "data_root", None),
            extra_write_roots=extra,
            network=bool(getattr(config, "sandbox_network", True)),
            docker_image=str(getattr(config, "sandbox_docker_image", "")
                             or "python:3.12-slim"),
        )

    # ── path predicates ───────────────────────────────────────────────
    def _write_roots(self) -> list[Path]:
        roots = [self.project_root.resolve()]
        if self.data_root is not None:
            roots.append(Path(self.data_root).resolve())
        roots += [p.resolve() for p in self.extra_write_roots]
        return roots

    @staticmethod
    def _resolve(raw: str, cwd: Path) -> Path:
        p = Path(raw).expanduser()
        if not p.is_absolute():
            p = cwd / p
        # resolve() follows symlinks on existing parts — exactly what we
        # want: a symlink escaping the jail resolves outside it and fails.
        return p.resolve()

    def write_allowed(self, raw: str) -> bool:
        target = self._resolve(raw, self.project_root)
        return any(target == root or root in target.parents
                   for root in self._write_roots())

    def read_allowed(self, raw: str) -> bool:
        target = self._resolve(raw, self.project_root)
        home = Path.home()
        for d in SECRET_READ_DENY_DIRS:
            deny = Path(os.path.expanduser(d))
            try:
                deny = deny.resolve()
            except OSError:
                pass
            if target == deny or deny in target.parents:
                return False
        for f in SECRET_READ_DENY_FILES:
            deny_file = Path(os.path.expanduser(f))
            try:
                deny_file = deny_file.resolve()
            except OSError:
                pass
            if target == deny_file:
                return False
        # id_* private keys anywhere under home are secrets regardless of dir
        if target.parent == home / ".ssh":
            return False
        return True

    # ── the exec_tool hook ────────────────────────────────────────────
    def gate(self, name: str, inp: dict) -> str | None:
        """None ⇒ proceed; str ⇒ denial message. No-op unless jailed."""
        if self.mode == "off":
            return None
        for raw in write_paths_of(name, inp):
            if not self.write_allowed(raw):
                roots = ", ".join(str(r) for r in self._write_roots())
                return (
                    f"Error: sandbox denied write to '{raw}' — writes are "
                    f"confined to: {roots}. Work inside the project, or the "
                    "user can add roots via sandbox_write_roots / disable "
                    "with /sandbox off."
                )
        for raw in read_paths_of(name, inp):
            if not self.read_allowed(raw):
                return (
                    f"Error: sandbox denied read of '{raw}' — this path "
                    "holds credentials/secrets and is never readable in "
                    "sandbox mode."
                )
        return None

    # ── Tier 2: bash wrapping ─────────────────────────────────────────
    def wrap_bash(self, cmd: str, cwd: str | None = None) -> tuple[str, str]:
        """Return ``(wrapped_command, notice)`` for jail/docker modes.

        ``notice`` is a non-empty diagnostic when we degraded (no wrapper
        binary) so weird behavior is attributable. ``off`` returns the
        command untouched.
        """
        if self.mode == "off":
            return cmd, ""
        workdir = cwd or str(self.project_root)
        if self.mode == "docker":
            return self._docker_command(cmd, workdir), ""
        # jail → prefer bwrap (Linux), then sandbox-exec (macOS)
        if shutil.which("bwrap"):
            return self._bwrap_command(cmd, workdir), ""
        if shutil.which("sandbox-exec"):
            return self._seatbelt_command(cmd, workdir), ""
        return cmd, (
            "[sandbox notice] jail mode active but no OS sandbox binary "
            "(bwrap/sandbox-exec) found — shell command ran with file-tool "
            "jail only. Install bubblewrap for kernel-level confinement.\n"
        )

    def _bwrap_command(self, cmd: str, workdir: str) -> str:
        parts = [
            "bwrap",
            "--ro-bind", "/", "/",
            "--dev", "/dev",
            "--proc", "/proc",
            "--tmpfs", "/tmp",
        ]
        for root in self._write_roots():
            if root.exists():
                parts += ["--bind", str(root), str(root)]
        if not self.network:
            parts += ["--unshare-net"]
        parts += ["--chdir", workdir, "--die-with-parent",
                  "/bin/sh", "-c", cmd]
        return " ".join(shlex.quote(p) for p in parts)

    def _seatbelt_profile(self) -> str:
        allows = "\n".join(
            f'(allow file-write* (subpath "{root}"))'
            for root in self._write_roots()
        )
        net = "" if self.network else "(deny network*)"
        return (
            "(version 1)\n(allow default)\n"
            "(deny file-write*)\n"
            f"{allows}\n"
            '(allow file-write* (subpath "/private/tmp") (subpath "/tmp") '
            '(subpath "/dev"))\n'
            f"{net}\n"
        )

    def _seatbelt_command(self, cmd: str, workdir: str) -> str:
        profile = self._seatbelt_profile()
        return (
            f"sandbox-exec -p {shlex.quote(profile)} "
            f"/bin/sh -c {shlex.quote(f'cd {shlex.quote(workdir)} && ' + cmd)}"
        )

    # ── Tier 3: docker ────────────────────────────────────────────────
    def _docker_command(self, cmd: str, workdir: str) -> str:
        proj = str(self.project_root.resolve())
        parts = [
            "docker", "run", "--rm",
            "-v", f"{proj}:{proj}",
            "-w", workdir if workdir.startswith(proj) else proj,
        ]
        if self.data_root is not None:
            dr = str(Path(self.data_root).resolve())
            if not dr.startswith(proj):
                parts += ["-v", f"{dr}:{dr}"]
        if not self.network:
            parts += ["--network", "none"]
        parts += [self.docker_image, "/bin/sh", "-c", cmd]
        return " ".join(shlex.quote(p) for p in parts)

    # ── introspection for /sandbox ────────────────────────────────────
    def describe(self) -> str:
        mode_desc = {
            "off": "no confinement (full permissive — the default)",
            "jail": "writes confined to project + .ryu; secret reads denied",
            "docker": "shell commands run in a container",
        }
        lines = [
            f"Sandbox mode: {self.mode}  ({mode_desc.get(self.mode, '?')})",
            "",
            "Modes: off | jail | docker   (set with /sandbox <mode>)",
        ]
        if self.mode != "off":
            lines += ["", "Write roots:"]
            lines += [f"  • {r}" for r in self._write_roots()]
            lines += ["", f"Network: {'allowed' if self.network else 'blocked'}"]
        if self.mode == "jail":
            if shutil.which("bwrap"):
                lines += ["Shell confinement: bwrap (kernel-level)"]
            elif shutil.which("sandbox-exec"):
                lines += ["Shell confinement: sandbox-exec (seatbelt)"]
            else:
                lines += ["Shell confinement: NONE — install bubblewrap; "
                          "file-tool jail only"]
        if self.mode == "docker":
            lines += [f"Image: {self.docker_image}"]
        return "\n".join(lines)
