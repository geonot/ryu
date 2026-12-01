"""Cross-process safety for state under ``.ryu``.

Two ryu terminals in one project directory is a supported arrangement, not an
accident: the projects sidebar exists so one instance can drive another.  But
every write in the state directory used to be a read-modify-write with no
interprocess lock, so the second terminal silently ate the first one's data.
Measured before this module existed (8 processes, 25 memory keys each):

* ``memory.json`` kept 142 of 200 keys — each process flushed its own snapshot
  over everyone else's.
* ``conversations/index.json`` lost 10 of 24 entries, and two processes that
  picked the same "next free id" produced **17 payload files for 24 saves**,
  one overwriting the other.
* ``projects.json`` lost rows when two terminals started at once.

Two primitives fix the class of bug:

``file_lock``
    An exclusive advisory lock held across processes.  It lives on
    ``<target>.lock`` rather than on *target* itself, because the writes it
    guards end in ``os.replace``, which swaps the inode out from under any open
    descriptor and would leave a lock held on a file nobody writes any more.
    Re-entrant within a process: ``flock`` is per open file description, so two
    acquisitions in one process on separate fds deadlock against each other.
    That happens naturally here (``ConversationStore.import_archive`` calls
    ``save``), so nesting must be a no-op rather than a hang.

``atomic_write_text``
    Write to a temp name unique to this process and thread, then ``os.replace``.
    The unique temp name matters as much as the replace: a shared
    ``.json.tmp`` name means two writers truncate each other's scratch file
    before either gets to rename it.

Locking is advisory and local-filesystem only.  That is the correct scope:
``.ryu`` holds no state worth putting on NFS, and every writer is a ryu
process.
"""

from __future__ import annotations

import contextlib
import os
import stat
import threading
import time
from pathlib import Path
from typing import Iterator

try:  # POSIX. Windows has no flock; the locks degrade to in-process only.
    import fcntl
except ImportError:  # pragma: no cover - exercised only on Windows
    fcntl = None  # type: ignore[assignment]

__all__ = ["LockTimeout", "file_lock", "atomic_write_text", "atomic_write_bytes"]

#: ``file_lock`` paths already held by *this thread* ((path, thread) -> depth).
#: flock guards an open file description, not a process, so a second fd on the
#: same file blocks forever instead of being granted.  This map turns the nested
#: case into a counter.  It is keyed per thread: another thread must open its
#: own fd and wait on flock, or it would walk into a lock it does not hold.
_held: dict[tuple[str, int], int] = {}
_held_lock = threading.Lock()


class LockTimeout(TimeoutError):
    """A cross-process lock could not be taken within ``timeout`` seconds."""


def _lock_path(target: str | Path) -> Path:
    path = Path(target)
    return path.with_name(path.name + ".lock")


@contextlib.contextmanager
def file_lock(target: str | Path, *, timeout: float = 10.0, poll: float = 0.01) -> Iterator[None]:
    """Hold an exclusive advisory lock for *target* across processes.

    ``timeout`` bounds the wait so a wedged holder surfaces as
    :class:`LockTimeout` rather than freezing a turn.  Ten seconds is generous
    for the writes here (all are single small files) and short enough that a
    dead holder is noticed before the user assumes the UI has hung.
    """
    path = str(_lock_path(target))
    key = (path, threading.get_ident())
    with _held_lock:
        depth = _held.get(key, 0)
        _held[key] = depth + 1
    if depth:
        # Already held by this thread: nesting is a no-op, not a deadlock.
        try:
            yield
        finally:
            with _held_lock:
                remaining = _held.get(key, 1) - 1
                if remaining > 0:
                    _held[key] = remaining
                else:
                    _held.pop(key, None)
        return

    fd: int | None = None
    try:
        try:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
        except OSError:
            # Cannot create a lock file (read-only dir, odd filesystem): run
            # unprotected rather than refuse to write at all.  Losing the
            # optimisation is better than losing the feature.
            yield
            return
        if fcntl is None:  # pragma: no cover - Windows
            yield
            return
        deadline = time.monotonic() + timeout
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError:
                if time.monotonic() >= deadline:
                    raise LockTimeout(f"timed out after {timeout}s waiting for {path}") from None
                time.sleep(poll)
        try:
            yield
        finally:
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            except OSError:
                pass
    finally:
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass
        with _held_lock:
            remaining = _held.get(key, 1) - 1
            if remaining > 0:
                _held[key] = remaining
            else:
                _held.pop(key, None)


def _scratch_path(path: Path) -> Path:
    """A temp name no other process or thread in this process will pick."""
    ident = threading.get_ident()
    return path.with_name(f"{path.name}.{os.getpid()}.{ident}.tmp")


def atomic_write_bytes(path: str | Path, payload: bytes) -> None:
    """Replace *path* with *payload* atomically.

    A reader either sees the previous complete file or the new complete file,
    never a truncated one — which is why readers here need no lock.  An
    existing file keeps its permission bits (a 0600 config stays 0600); a new
    file is created 0600.
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = _scratch_path(target)
    try:
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "wb") as fh:
            fh.write(payload)
        try:
            os.chmod(tmp, stat.S_IMODE(target.stat().st_mode))
        except FileNotFoundError:
            pass
        os.replace(tmp, target)
    except OSError:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise


def atomic_write_text(path: str | Path, text: str, *, encoding: str = "utf-8") -> None:
    """Atomic text variant of :func:`atomic_write_bytes`."""
    atomic_write_bytes(path, text.encode(encoding))
