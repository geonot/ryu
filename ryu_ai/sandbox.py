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


def secret_mask_paths() -> tuple[list[Path], list[Path]]:
    """Existing secret dirs and files to overlay in an OS jail; the denylist the file tools enforce."""
    dirs = [p for d in SECRET_READ_DENY_DIRS if (p := Path(os.path.expanduser(d))).is_dir()]
    files = [p for f in SECRET_READ_DENY_FILES if (p := Path(os.path.expanduser(f))).is_file()]
    return dirs, files


def write_paths_of(name: str, inp: dict) -> list[str]:
    """Paths a tool call intends to mutate. Empty for non-write tools."""
    if name == "multi_file_edit":
        edits = inp.get("edits") or []
        return [p for e in edits if isinstance(e, dict) and (p := e.get("path"))]
    if name == "git":
        import shlex

        from .permissions import git_output_paths

        try:
            tokens = shlex.split(str(inp.get("args") or ""))
        except ValueError:
            return []
        return [p for p in git_output_paths(tokens) if p]
    if name == "image_generate":
        # Omitted path means <data_root>/images, which is inside a write root.
        p = inp.get("path")
        return [p] if isinstance(p, str) and p else []
    return []


POLICY_FILES = ("config.yml", "permissions.yml")


def policy_file_paths(data_root: Path | str | None, project_root: Path | None = None) -> list[Path]:
    """Files that set permission/sandbox mode. The supervised agent must never
    write them: a mode read from a file the agent can edit is not a policy."""
    dirs = [Path.home() / ".ryu"]
    if data_root is not None:
        dirs.append(Path(data_root))
    if project_root is not None:
        dirs.append(Path(project_root) / ".ryu")
    out: list[Path] = []
    for d in dirs:
        for name in POLICY_FILES:
            p = (d.expanduser() / name).resolve()
            if p not in out:
                out.append(p)
    return out


def policy_write_denial(name: str, inp: dict, data_root, project_root: Path) -> str | None:
    """Denial for a write-tool call that targets a policy file, in every mode."""
    protected = policy_file_paths(data_root, project_root)
    for raw in write_paths_of(name, inp):
        p = Path(raw).expanduser()
        if not p.is_absolute():
            p = project_root / p
        if p.resolve() in protected:
            return (
                f"Error: write to '{raw}' denied — permission and sandbox policy files "
                "cannot be edited by the agent in any mode. Ask the user to change it."
            )
    return None


def read_paths_of(name: str, inp: dict) -> list[str]:
    """Paths a tool call reads. Empty for non-file tools."""
    if name == "multi_file_read":
        return [p for f in (inp.get("files") or []) if isinstance(f, dict) and (p := f.get("path"))]
    if name in ("file_overview", "search_files"):
        # search_files accepts several roots; a deny rule that only inspects
        # "path" would be sidestepped by passing a secret file via "paths".
        multi = inp.get("paths")
        if isinstance(multi, str):
            multi = [multi]
        return [p for p in (multi or []) if isinstance(p, str) and p] + (
            [inp["path"]] if inp.get("path") else []
        )
    return []


@dataclass
class SandboxPolicy:
    """Mode + allowed write roots + secret read denial."""

    mode: str = "off"
    project_root: Path = field(default_factory=Path.cwd)
    data_root: Path | None = None
    extra_write_roots: list[Path] = field(default_factory=list)
    network: bool = True
    docker_image: str = "python:3.12-slim"

    @classmethod
    def from_config(cls, config, project_root: Path | None = None) -> SandboxPolicy:
        """Build a policy from config, rooted at *project_root*.

        ``project_root`` is explicit because the project is a per-session
        dimension: the write roots derive from it, so falling back to the
        ambient cwd here would silently let a session in project A write inside
        project B. ``Path.cwd()`` remains the default so a single-project
        process behaves exactly as before.
        """
        mode = str(getattr(config, "sandbox_mode", "off") or "off").lower()
        if mode not in SANDBOX_MODES:
            log.warning("unknown sandbox_mode %r; falling back to off", mode)
            mode = "off"
        extra = [Path(p).expanduser() for p in (getattr(config, "sandbox_write_roots", None) or [])]
        return cls(
            mode=mode,
            project_root=Path(project_root) if project_root is not None else Path.cwd(),
            data_root=getattr(config, "data_root", None),
            extra_write_roots=extra,
            network=bool(getattr(config, "sandbox_network", True)),
            docker_image=str(getattr(config, "sandbox_docker_image", "") or "python:3.12-slim"),
        )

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
        return p.resolve()

    def write_allowed(self, raw: str) -> bool:
        target = self._resolve(raw, self.project_root)
        return any(target == root or root in target.parents for root in self._write_roots())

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
        if target.parent == home / ".ssh":
            return False
        return True

    def gate(self, name: str, inp: dict) -> str | None:
        """None ⇒ proceed; str ⇒ denial message. Only policy-file writes are
        denied when not jailed."""
        denial = policy_write_denial(name, inp, self.data_root, self.project_root)
        if denial is not None or self.mode == "off":
            return denial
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
        if shutil.which("bwrap"):
            return self._bwrap_command(cmd, workdir), ""
        if shutil.which("sandbox-exec"):
            return self._seatbelt_command(cmd, workdir), ""
        return cmd, (
            "[sandbox notice] jail mode active but no OS sandbox binary "
            "(bwrap/sandbox-exec) found — shell command ran with file-tool "
            "jail only. Install bubblewrap for kernel-level confinement.\n"
        )

    def _policy_binds(
        self, roots: list[Path], materialise: bool = False
    ) -> tuple[list[Path], list[tuple[str, Path]]]:
        """Mounts that pin each policy file under one of *roots*.

        A read-only bind on the file alone is not enough: the shell can rename
        its directory away and write a fresh file. So each policy directory is
        created here, in-process, and bound onto itself (a mount point cannot
        be renamed or removed), and every file is bound read-only over itself,
        or over /dev/null when it does not exist yet. With *materialise* a
        missing file is created empty instead: docker maps /dev/null in as a
        device node, which swallows writes rather than refusing them.
        """
        dirs: list[Path] = []
        files: list[tuple[str, Path]] = []
        for p in policy_file_paths(self.data_root, self.project_root):
            if not any(p.is_relative_to(r) for r in roots):
                continue
            try:
                p.parent.mkdir(parents=True, exist_ok=True)
            except OSError:
                continue
            if p.parent not in dirs:
                dirs.append(p.parent)
            if materialise and not p.exists():
                try:
                    p.touch()
                except OSError:
                    continue
            files.append((str(p) if p.exists() else "/dev/null", p))
        return dirs, files

    def _bwrap_command(self, cmd: str, workdir: str) -> str:
        parts = [
            "bwrap",
            "--ro-bind",
            "/",
            "/",
            "--dev",
            "/dev",
            "--proc",
            "/proc",
            "--tmpfs",
            "/tmp",
        ]
        dirs, files = self._policy_binds(self._write_roots())
        for root in self._write_roots():
            if root.exists():
                parts += ["--bind", str(root), str(root)]
        for d in dirs:
            parts += ["--bind", str(d), str(d)]
        for src, p in files:
            parts += ["--ro-bind", src, str(p)]
        dirs_masked, files_masked = secret_mask_paths()
        for d in dirs_masked:
            parts += ["--tmpfs", str(d)]
        for f in files_masked:
            parts += ["--ro-bind", "/dev/null", str(f)]
        if not self.network:
            parts += ["--unshare-net"]
        parts += ["--chdir", workdir, "--die-with-parent", "/bin/sh", "-c", cmd]
        return " ".join(shlex.quote(p) for p in parts)

    def _seatbelt_profile(self) -> str:
        allows = "\n".join(f'(allow file-write* (subpath "{root}"))' for root in self._write_roots())
        net = "" if self.network else "(deny network*)"
        return (
            "(version 1)\n(allow default)\n"
            "(deny file-write*)\n"
            f"{allows}\n"
            '(allow file-write* (subpath "/private/tmp") (subpath "/tmp") '
            '(subpath "/dev"))\n'
            + "".join(
                f'(deny file-write* (literal "{p}"))\n'
                for p in policy_file_paths(self.data_root, self.project_root)
            )
            + f"{net}\n"
        )

    def _seatbelt_command(self, cmd: str, workdir: str) -> str:
        profile = self._seatbelt_profile()
        return (
            f"sandbox-exec -p {shlex.quote(profile)} /bin/sh -c {shlex.quote(f'cd {shlex.quote(workdir)} && ' + cmd)}"
        )

    def _docker_command(self, cmd: str, workdir: str) -> str:
        proj = str(self.project_root.resolve())
        parts = [
            "docker",
            "run",
            "--rm",
            "-v",
            f"{proj}:{proj}",
            "-w",
            workdir if Path(workdir).resolve().is_relative_to(proj) else proj,
        ]
        if self.data_root is not None:
            dr = str(Path(self.data_root).resolve())
            if not Path(dr).is_relative_to(proj):
                parts += ["-v", f"{dr}:{dr}"]
        mounted = [Path(proj)] + ([Path(self.data_root).resolve()] if self.data_root is not None else [])
        dirs, files = self._policy_binds(mounted, materialise=True)
        for d in dirs:
            parts += ["-v", f"{d}:{d}"]
        for src, p in files:
            parts += ["-v", f"{src}:{p}:ro"]
        if not self.network:
            parts += ["--network", "none"]
        parts += [self.docker_image, "/bin/sh", "-c", cmd]
        return " ".join(shlex.quote(p) for p in parts)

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
                lines += ["Shell confinement: NONE — install bubblewrap; file-tool jail only"]
        if self.mode == "docker":
            lines += [f"Image: {self.docker_image}"]
        return "\n".join(lines)
