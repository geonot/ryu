"""Cross-instance project registry: who is running, where, and how to reach them.

A user runs one ryu terminal per project.  Each instance publishes a *presence
file* and listens on a control socket (see :mod:`ryu_ai.ipc`), so any instance
can enumerate its siblings, read their state, and hand them a prompt.  That is
the whole orchestration model: the instance you are sitting in is the main
one, and every other instance is addressable by project.

Why a presence file *and* a socket
----------------------------------
The socket alone only answers "something is listening" — it cannot tell you a
project exists but is not running, and enumerating sockets cannot recover the
project path from a hashed name.  The presence file records the path, name and
pid; the pid lets a dead instance be reaped without connecting to anything.

Storage lives under ``~/.ryu`` (user scope), never ``.ryu`` (project scope): a
registry in the project directory would be one registry per project, which is
precisely the thing it exists to see across.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .ipc import ControlServer, IpcError, probe, request
from .locking import LockTimeout, atomic_write_text, file_lock

__all__ = [
    "ProjectInstance",
    "InstanceRegistry",
    "instances_dir",
    "socket_path_for",
    "discover",
    "record_project",
    "known_projects",
    "send_prompt",
    "dispatch",
    "fetch_transcript",
    "project_report",
]

_KNOWN_FILE = "projects.json"


def _root() -> Path:
    """User-level ryu state dir, honouring a relocated config home."""
    return Path.home() / ".ryu"


def instances_dir() -> Path:
    d = _root() / "instances"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _forwarders_allowed() -> bool:
    """Whether a byte-pump bridge may speak to this instance's socket.

    Off by default.  ``socat TCP-LISTEN:... UNIX-CONNECT:...`` is the obvious
    way to reach another machine, and it silently voids the same-uid check
    because the bridge runs as you (see :func:`ryu_ai.ipc.provenance`).  The
    supported cross-machine path is SSH streamlocal forwarding, which is a
    real tunnel rather than a byte pump and is always allowed.
    """
    return os.environ.get("RYU_ALLOW_FORWARDERS", "").strip().lower() in ("1", "true", "yes", "on")


def instance_key(project_path: str | Path) -> str:
    """Stable short key for a project path.

    The key is a hash rather than the path itself because the socket filename
    has to fit ``sun_path`` (108 bytes on Linux) and project paths routinely
    do not.  Hashing also makes the key safe to use as a filename verbatim.
    """
    resolved = str(Path(project_path).resolve())
    return hashlib.sha1(resolved.encode("utf-8")).hexdigest()[:12]


def _orchestration_root() -> Path:
    from .fleet import orchestration_root

    return orchestration_root()


def socket_path_for(project_path: str | Path) -> Path:
    return instances_dir() / f"{instance_key(project_path)}.sock"


def _presence_path(project_path: str | Path) -> Path:
    return instances_dir() / f"{instance_key(project_path)}.json"
def _pid_alive(pid: int) -> bool:
    """True if *pid* is a running process we are allowed to signal."""
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        # Someone else's process — alive, just not ours.
        return True
    except OSError:
        return False
    return True


@dataclass
class ProjectInstance:
    """One ryu terminal, running or merely known."""

    path: str
    name: str
    pid: int = 0
    socket: str = ""
    started: float = 0.0
    alive: bool = False
    status: dict[str, Any] = field(default_factory=dict)

    @property
    def busy(self) -> bool:
        return bool(self.status.get("processing"))

    @property
    def model(self) -> str:
        return str(self.status.get("model", "") or "")

    @property
    def session(self) -> str:
        return str(self.status.get("session", "") or "")

    @property
    def tokens(self) -> int:
        try:
            return int(self.status.get("tokens", 0) or 0)
        except (TypeError, ValueError):
            return 0

    @property
    def task(self) -> dict[str, Any]:
        """The peer's task progress, if its terminal reports any.

        Shape is ``{id, title, done, total}`` and is deliberately defensive:
        this crosses a process boundary, so a peer running older code (or a
        half-written status) must degrade to "no task", never raise.
        """
        raw = self.status.get("task")
        return raw if isinstance(raw, dict) else {}

    @property
    def idle_for(self) -> float:
        """Seconds since the peer last started or finished a turn (0 if unknown)."""
        try:
            last = float(self.status.get("last_activity", 0) or 0.0)
        except (TypeError, ValueError):
            return 0.0
        return max(0.0, time.time() - last) if last else 0.0

    @property
    def steering(self) -> int:
        try:
            return int(self.status.get("steering", 0) or 0)
        except (TypeError, ValueError):
            return 0

    def summary(self) -> dict[str, Any]:
        """Flat view for the sidebar, the ``projects`` tool and ``/projects``."""
        return {
            "path": self.path,
            "name": self.name,
            "pid": self.pid,
            "alive": self.alive,
            "busy": self.busy,
            "model": self.model,
            "session": self.session,
            "tokens": self.tokens,
            "task": self.task,
            "steering": self.steering,
            "idle_for": int(self.idle_for),
            "socket": self.socket,
        }


def record_project(project_path: str | Path, name: str = "") -> None:
    """Remember a project path so it still shows once its terminal exits.

    Best-effort: locked and atomically written, but this file is a convenience
    index, not state, so I/O and lock errors are swallowed and
    :func:`known_projects` treats a decode error as "empty".  The list keeps the
    50 most recently seen projects, sorted by name.
    """
    path = str(Path(project_path).resolve())
    target = _root() / _KNOWN_FILE
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        # Two terminals starting at once both read the index, both add
        # themselves, and the second write drops the first. Acquiring the lock
        # *before* reading is what makes this a merge rather than a clobber.
        with file_lock(target):
            # ``known_projects`` already drops entries whose directory is gone,
            # so rewriting the file below purges them for good.
            data = known_projects()
            if _is_project(path):
                entry = {"path": path, "name": name or Path(path).name, "last_seen": time.time()}
                data = [d for d in data if d.get("path") != path]
                data.append(entry)
                # Bound the list by recency: this is a shortcut, not an archive.
                data.sort(key=_last_seen)
                data = data[-50:]
                data.sort(key=lambda d: str(d.get("name", "")).lower())
            atomic_write_text(target, json.dumps({"projects": data}, indent=2))
    except (OSError, LockTimeout):
        pass


def known_projects() -> list[dict[str, Any]]:
    try:
        raw = json.loads((_root() / _KNOWN_FILE).read_text())
    except (OSError, json.JSONDecodeError):
        return []
    projects = raw.get("projects") if isinstance(raw, dict) else None
    if not isinstance(projects, list):
        return []
    # Drop entries whose directory no longer exists: this index is a shortcut to
    # projects you have opened, and a deleted checkout must not linger as an
    # offline row forever.
    return [p for p in projects if isinstance(p, dict) and _is_project(p.get("path"))]


def _last_seen(entry: dict[str, Any]) -> float:
    try:
        return float(entry.get("last_seen") or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _is_project(path: Any) -> bool:
    """True if *path* is a directory a ryu terminal could actually run in."""
    if not isinstance(path, str) or not path:
        return False
    try:
        return Path(path).is_dir()
    except OSError:
        return False


def discover(*, timeout: float = 0.3, include_offline: bool = True) -> list[ProjectInstance]:
    """Every known project, with live status where an instance answers.

    Dead presence files are removed as they are found: a crashed terminal must
    not leave a phantom entry forever.  Probes run sequentially with a short
    timeout — a handful of local unix sockets costs microseconds when healthy,
    and the timeout only matters for a wedged instance.
    """
    found: dict[str, ProjectInstance] = {}

    for presence in sorted(instances_dir().glob("*.json")):
        try:
            data = json.loads(presence.read_text())
        except (OSError, json.JSONDecodeError):
            data = None
        if not isinstance(data, dict) or not data.get("path"):
            try:
                presence.unlink()
            except OSError:
                pass
            continue
        path = str(data["path"])
        started = 0.0
        try:
            started = float(data.get("started") or 0.0)
        except (TypeError, ValueError):
            pass
        sock = str(data.get("socket") or socket_path_for(path))
        try:
            pid = int(data.get("pid") or 0)
            dead = not _pid_alive(pid)
        except (TypeError, ValueError):
            # An unparseable pid proves nothing: only a failed probe may evict.
            pid = 0
            dead = probe(sock, timeout=timeout) is None
        if dead:
            try:
                presence.unlink()
            except OSError:
                pass
            continue
        inst = ProjectInstance(
            path=path,
            name=str(data.get("name") or Path(path).name),
            pid=pid,
            socket=sock,
            started=started,
        )
        status = probe(sock, timeout=timeout)
        if status is not None:
            inst.alive = True
            inst.status = status
        found[path] = inst

    if include_offline:
        for entry in known_projects():
            path = str(entry.get("path") or "")
            if path and path not in found:
                found[path] = ProjectInstance(
                    path=path,
                    name=str(entry.get("name") or Path(path).name),
                    alive=False,
                )

    return sorted(found.values(), key=lambda i: (not i.alive, i.name.lower()))


def send_prompt(
    project: str, prompt: str, *, timeout: float = 3.0, reply_to: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Hand *prompt* to the instance for *project*.

    *project* may be a path or a project name (resolved against the live
    registry), because nobody wants to type an absolute path to talk to the
    window sitting in the next tab.
    """
    inst = _resolve(project)
    if inst is None:
        return {"ok": False, "error": f"No running instance for project {project!r}"}
    if not inst.socket:
        return {"ok": False, "error": f"Instance for {project!r} has no control socket"}
    payload: dict[str, Any] = {"op": "send", "text": prompt}
    if reply_to:
        payload["reply_to"] = reply_to
    try:
        return request(inst.socket, payload, timeout=timeout)
    except IpcError as exc:
        return {"ok": False, "error": str(exc)}


def send_report(reply_to: dict[str, Any], text: str, *, timeout: float = 3.0) -> bool:
    """Deliver a finished turn's report to the terminal that dispatched it."""
    sock = str((reply_to or {}).get("socket") or "")
    if not sock:
        return False
    try:
        reply = request(
            sock, {"op": "report", "session": str(reply_to.get("session") or ""), "text": text}, timeout=timeout
        )
    except IpcError:
        return False
    return bool(reply.get("ok"))


def dispatch(
    projects: list[str] | str, prompt: str, *, timeout: float = 3.0, reply_to: dict[str, Any] | None = None
) -> list[dict[str, Any]]:
    """Hand *prompt* to each named project; return one result per target.

    Fan-out is the orchestration primitive: one instruction, several
    terminals, and a per-target receipt so a partial failure is visible
    instead of being averaged away. Sends run concurrently — a wedged peer
    costs one timeout, not one per target.

    A target that resolves to *this* process is reported as ``skipped`` rather
    than sent: the caller is already inside that terminal, and steering itself
    through its own socket would deliver the prompt twice.
    """
    if isinstance(projects, str):
        targets = [projects]
    else:
        targets = [str(p) for p in projects or [] if str(p).strip()]
    results: list[dict[str, Any]] = []
    if not targets:
        return results
    my_pid = os.getpid()

    def _one(target: str) -> dict[str, Any]:
        inst = _resolve(target)
        if inst is None:
            return {"project": target, "ok": False, "error": f"No running instance for {target!r}"}
        # Only the terminal we are sitting in is skipped. The pid alone is not
        # enough to say that: a duplicate instance in the same project shares
        # our pid, and so does any in-process registry a test constructs — the
        # path names *which* project this process is actually running.
        if inst.pid == my_pid and Path(inst.path) in (Path.cwd().resolve(), _orchestration_root()):
            return {
                "project": inst.name,
                "path": inst.path,
                "ok": False,
                "skipped": True,
                "error": "this is the current terminal — act locally instead of dispatching to self",
            }
        reply = send_prompt(target, prompt, timeout=timeout, reply_to=reply_to)
        return {"project": inst.name, "path": inst.path, **reply}

    threads = max(1, min(len(targets), 8))
    with ThreadPoolExecutor(max_workers=threads, thread_name_prefix="ryu-dispatch") as pool:
        results.extend(pool.map(_one, targets))
    return results


def fetch_transcript(project: str, limit: int = 40, *, timeout: float = 3.0) -> dict[str, Any]:
    inst = _resolve(project)
    if inst is None:
        return {"ok": False, "error": f"No running instance for project {project!r}"}
    try:
        return request(inst.socket, {"op": "transcript", "limit": limit}, timeout=timeout)
    except IpcError as exc:
        return {"ok": False, "error": str(exc)}


def _task_line(task: dict[str, Any]) -> str:
    """``3/7 fix auth`` from a peer's task progress, or "" when it has none."""
    if not task:
        return ""
    title = str(task.get("title") or task.get("id") or "")
    try:
        done, total = int(task.get("done") or 0), int(task.get("total") or 0)
    except (TypeError, ValueError):
        done = total = 0
    progress = f"{done}/{total} " if total else ""
    return f"{progress}{title}".strip()


def project_report(instances: list[ProjectInstance] | None = None, *, timeout: float = 0.3) -> str:
    """One screen of the fleet: who is live, what they are doing, how far along.

    This is the human/model-facing counterpart to :func:`discover`, and it is
    deliberately a rendered string rather than structured data: it is read in a
    tool result and in ``/projects``, both of which are line-oriented.
    """
    insts = discover(timeout=timeout) if instances is None else instances
    if not insts:
        return "No projects known. Run ryu in another project directory to register one."
    live = [i for i in insts if i.alive]
    lines = [f"Projects: {len(live)} live · {len(insts) - len(live)} offline"]
    for inst in insts:
        if not inst.alive:
            lines.append(f"  ○ {inst.name}  (offline)  {inst.path}")
            continue
        bits = ["●", inst.name]
        if inst.busy:
            bits.append("working")
        elif inst.idle_for:
            bits.append(f"idle {_age(inst.idle_for)}")
        row = "  " + "  ".join(bits)
        if inst.model:
            row += f"  [{inst.model}]"
        lines.append(row)
        detail = _task_line(inst.task)
        if detail:
            lines.append(f"      task {detail}")
        if inst.steering:
            lines.append(f"      {inst.steering} steering message(s) queued")
        if inst.tokens:
            lines.append(f"      {inst.tokens:,} tok · session {inst.session or '?'} · pid {inst.pid}")
        lines.append(f"      {inst.path}")
    return "\n".join(lines)


def _age(seconds: float) -> str:
    if seconds < 90:
        return f"{int(seconds)}s"
    if seconds < 5400:
        return f"{int(seconds // 60)}m"
    return f"{seconds / 3600:.1f}h"


def _resolve(project: str) -> ProjectInstance | None:
    """Look *project* up by exact path, then by name (case-insensitive).

    An absolute path to a live control socket is accepted directly, even with
    no presence file behind it.  That is how a forwarded socket is addressed:
    ``ssh -L ~/.ryu/instances/remote-<key>.sock:<remote socket> host`` creates a
    socket here whose instance is on another machine, where this machine's
    presence files say nothing.  The socket *is* the address in that case.
    """
    target = str(project).strip()
    if target and Path(target).is_absolute():
        try:
            if Path(target).is_socket():
                # A forwarded socket is named for a path hash, which is not
                # readable; the peer's own name arrives with the first reply,
                # so fall back to a legible stand-in rather than a hex digest.
                stem = Path(target).stem
                name = "remote" if stem.startswith("remote-") else stem
                return ProjectInstance(path=target, name=name, socket=target, alive=True)
        except OSError:
            pass
    insts = discover(include_offline=False)
    for inst in insts:
        if inst.path == target:
            return inst
    wanted = target.lower()
    matches = [i for i in insts if i.name.lower() == wanted]
    if len(matches) > 1:
        # Ambiguous names are a real hazard when two checkouts share a dirname;
        # refuse rather than silently picking the first.
        return None
    if matches:
        return matches[0]
    partial = [i for i in insts if wanted and wanted in i.name.lower()]
    return partial[0] if len(partial) == 1 else None


class InstanceRegistry:
    """This process's presence file + control server, in one lifecycle object."""

    def __init__(self, project_path: str | Path, name: str = "") -> None:
        self.path = str(Path(project_path).resolve())
        self.name = name or Path(self.path).name
        self.socket = socket_path_for(self.path)
        self._server: ControlServer | None = None
        self._presence = _presence_path(self.path)
        self._owns_presence = False
        self.error: str = ""

    def start(self, handler) -> None:
        """Publish presence and begin serving. Never raises."""
        try:
            self._server = ControlServer(
                self.socket,
                handler,
                # A byte-pump bridge (socat/ncat) makes the same-uid check
                # vacuous, and this socket grants prompt execution. Default is
                # to refuse; ``RYU_ALLOW_FORWARDERS=1`` opts in for people who
                # front the socket with their own authenticated proxy.
                allow_forwarders=_forwarders_allowed(),
            )
            self._server.start()
        except (IpcError, OSError) as exc:
            # A second instance in the same project is a legitimate mistake, not
            # a startup failure: run without a socket rather than refusing to
            # open the terminal.
            self._server = None
            self.error = str(exc)
        if not self.serving:
            # Do NOT write presence for a channel we do not own.  The presence
            # file names the pid that owns the socket; overwriting it with a
            # non-serving duplicate would point every sibling at this process
            # and let ``stop()`` unlink the live instance's record.
            return
        try:
            self._presence.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "path": self.path,
                "name": self.name,
                "pid": os.getpid(),
                "socket": str(self.socket),
                "started": time.time(),
            }
            tmp = self._presence.with_suffix(".tmp")
            tmp.write_text(json.dumps(payload, indent=2))
            os.replace(tmp, self._presence)
            self._owns_presence = True
        except OSError:
            pass
        record_project(self.path, self.name)

    @property
    def serving(self) -> bool:
        return self._server is not None and self._server.running

    def stop(self) -> None:
        if self._server is not None:
            self._server.stop()
            self._server = None
        # Only reap presence we wrote. Tracking it explicitly (rather than
        # comparing pids) matters because a duplicate instance in the same
        # project shares our pid but never owned the record.
        if self._owns_presence:
            self._owns_presence = False
            try:
                if self._presence.exists() and self._presence_owner() == os.getpid():
                    self._presence.unlink()
            except OSError:
                pass

    def _presence_owner(self) -> int:
        try:
            return int(json.loads(self._presence.read_text()).get("pid") or 0)
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            return 0
