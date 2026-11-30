"""The meta project's ledger: what was dispatched, what landed, what is waiting.

The ``projects`` tool answers "what is happening right now", and answers it by
probing live sockets — so its knowledge vanishes when a terminal exits. A meta
project needs the other half: what did I hand out, did it arrive, and what is
still owed to a project that was not running at the time.

Why this lives in a project rather than in ``~/.ryu``
----------------------------------------------------
The ledger belongs to the *orchestrating* project, at ``<project>/.ryu/fleet.json``.
That became clean only with per-project bundles (v411): before it, every project
shared one ``.ryu`` and a fleet ledger would have collided with the projects it
was describing. Storing it per project also means two orchestrators do not
fight over one file, and a ledger travels with the repo that produced it.

Two records, deliberately separate
----------------------------------
``ledger``
    Append-only history of deliveries: target, prompt digest, outcome. Written
    whether or not the send succeeded, because "I tried and it was offline" is
    the fact you need later.
``queue``
    Work parked for a project that was not reachable. Delivered on demand by
    :meth:`FleetLedger.deliver`, never by a background thread — a daemon inside
    the TUI would outlive the session that owns it and would make delivery
    timing depend on which terminal happened to be open.

Concurrency: every mutation is a read-modify-write under :func:`ryu_ai.locking.file_lock`,
so two meta terminals (or a tool call racing a slash command) cannot lose an
entry.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .locking import LockTimeout, atomic_write_text, file_lock

__all__ = [
    "Dispatch",
    "LoopEvent",
    "PendingItem",
    "FleetLedger",
    "refresh_prompt",
    "orchestration_root",
    "ensure_orchestration_space",
]

#: Bound both files. This is a working record, not an archive — an orchestrator
#: that has dispatched 500 things does not need the first 400 in context.
_MAX_LEDGER = 300
_MAX_QUEUE = 100
_MAX_EVENTS = 200


@dataclass
class LoopEvent:
    """One transition in the orchestrate → work → report → re-task cycle.

    The ledger records deliveries; this records the *loop*. They are separate
    because a loop event is not a hand-off: "the peer finished its turn" and
    "I gave it new instructions" both need to be visible in the orchestration
    window, and neither is a dispatch.

    Deliberately not derived from task or message counts. A peer going idle
    after every turn means idleness cannot distinguish "finished the work" from
    "finished a turn", which is precisely the distinction the loop turns on.
    """

    kind: str
    target: str = ""
    detail: str = ""
    at: float = field(default_factory=time.time)

    @property
    def clock(self) -> str:
        return time.strftime("%H:%M:%S", time.localtime(self.at))


@dataclass
class Dispatch:
    """One hand-off, landed or not."""

    target: str
    prompt: str
    ok: bool = False
    busy: bool = False
    error: str = ""
    at: float = field(default_factory=time.time)
    #: Set by ``fleet mark``. The ledger cannot know when a peer finished the
    #: work it was handed, so completion is a claim the operator or the model
    #: makes explicitly rather than a guess derived from "it went idle".
    done: bool = False

    @property
    def took(self) -> str:
        return "landed" if self.ok else ("refused" if self.error else "unknown")


@dataclass
class PendingItem:
    """Work waiting for a project to come up."""

    target: str
    prompt: str
    at: float = field(default_factory=time.time)
    attempts: int = 0
    last_error: str = ""


class FleetLedger:
    """Per-project dispatch history plus the queue of undelivered work."""

    def __init__(self, data_root: Path) -> None:
        self._path = Path(data_root) / "fleet.json"
        self._lock_target = self._path

    # ── persistence ────────────────────────────────────────────────────
    def _read(self) -> dict[str, Any]:
        try:
            raw = json.loads(self._path.read_text())
        except (OSError, json.JSONDecodeError):
            return {"ledger": [], "queue": [], "events": []}
        if not isinstance(raw, dict):
            return {"ledger": [], "queue": [], "events": []}
        return {
            "ledger": [e for e in raw.get("ledger") or [] if isinstance(e, dict)],
            "queue": [e for e in raw.get("queue") or [] if isinstance(e, dict)],
            "events": [e for e in raw.get("events") or [] if isinstance(e, dict)],
        }

    def _write(self, data: dict[str, Any]) -> None:
        data["ledger"] = data["ledger"][-_MAX_LEDGER:]
        data["queue"] = data["queue"][-_MAX_QUEUE:]
        data["events"] = data.get("events", [])[-_MAX_EVENTS:]
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            atomic_write_text(self._path, json.dumps(data, indent=2))
        except OSError:
            pass

    def _mutate(self, fn) -> Any:
        """Read-modify-write under an interprocess lock."""
        try:
            with file_lock(self._lock_target):
                data = self._read()
                result = fn(data)
                self._write(data)
                return result
        except LockTimeout:
            return None

    # ── history ────────────────────────────────────────────────────────
    def record(
        self,
        target: str,
        prompt: str,
        *,
        ok: bool = False,
        busy: bool = False,
        error: str = "",
    ) -> Dispatch:
        """Append one delivery attempt. Both success and failure are recorded.

        A failure is not noise: ``ok=False`` with ``error="no running instance"``
        is precisely the fact that makes a later "did that ever land?" answerable.
        """
        entry = Dispatch(target=target, prompt=prompt, ok=ok, busy=busy, error=error)

        def _add(data: dict[str, Any]) -> None:
            data["ledger"].append(asdict(entry))

        self._mutate(_add)
        return entry

    def history(self, limit: int = 20) -> list[Dispatch]:
        raw = self._read()["ledger"]
        out: list[Dispatch] = []
        for item in raw[-limit:]:
            try:
                out.append(Dispatch(**{k: item[k] for k in Dispatch.__annotations__ if k in item}))
            except TypeError:
                continue
        return out

    # ── loop events ─────────────────────────────────────────────────────

    def note(self, kind: str, target: str = "", detail: str = "") -> LoopEvent:
        """Record one loop transition (turn finished, instructions sent, …)."""
        event = LoopEvent(kind=kind, target=target, detail=detail)

        def _add(data: dict[str, Any]) -> None:
            data.setdefault("events", []).append(asdict(event))

        self._mutate(_add)
        return event

    def events(self, limit: int = 12) -> list[LoopEvent]:
        """Newest last, so a renderer can read top-down like a log."""
        raw = self._read().get("events") or []
        out: list[LoopEvent] = []
        for item in raw[-limit:]:
            try:
                out.append(LoopEvent(**{k: item[k] for k in LoopEvent.__annotations__ if k in item}))
            except TypeError:
                continue
        return out

    def mark_done(self, index: int | None = None, *, target: str | None = None) -> int:
        """Mark ledger entries complete. Newest first when *index* omitted.

        Returns how many were marked. Deliberately explicit rather than inferred
        from the peer going idle: a peer goes idle after *every* turn, including
        ones that did not do the work.
        """
        marked = 0

        def _apply(data: dict[str, Any]) -> None:
            nonlocal marked
            entries = data["ledger"]
            if index is not None:
                # 1-based from the newest end: index 1 is the most recent.
                pos = len(entries) - index
                if 0 <= pos < len(entries):
                    entries[pos]["done"] = True
                    marked = 1
                return
            for entry in reversed(entries):
                if entry.get("done"):
                    continue
                if target and entry.get("target") != target:
                    continue
                entry["done"] = True
                marked += 1
                if target:
                    break

        self._mutate(_apply)
        return marked

    # ── queue ──────────────────────────────────────────────────────────
    def queue(self, target: str, prompt: str) -> PendingItem:
        """Park *prompt* for *target*, whether or not it is running.

        A duplicate (same target, same prompt, still pending) is folded rather
        than appended — re-queuing the same instruction after a failed delivery
        is the common case and should not produce a queue of identical items.
        """
        item = PendingItem(target=target, prompt=prompt)

        def _add(data: dict[str, Any]) -> None:
            for existing in data["queue"]:
                if existing.get("target") == target and existing.get("prompt") == prompt:
                    existing["at"] = item.at
                    existing["last_error"] = ""
                    return
            data["queue"].append(asdict(item))

        self._mutate(_add)
        return item

    def pending(self, target: str | None = None) -> list[PendingItem]:
        out: list[PendingItem] = []
        for item in self._read()["queue"]:
            try:
                entry = PendingItem(**{k: item[k] for k in PendingItem.__annotations__ if k in item})
            except TypeError:
                continue
            if target is None or entry.target == target:
                out.append(entry)
        return out

    def drop(self, target: str) -> int:
        """Forget queued work for *target*. Returns how many were dropped."""
        dropped = 0

        def _apply(data: dict[str, Any]) -> None:
            nonlocal dropped
            before = len(data["queue"])
            data["queue"] = [e for e in data["queue"] if e.get("target") != target]
            dropped = before - len(data["queue"])

        self._mutate(_apply)
        return dropped

    def deliver(self, *, timeout: float = 3.0) -> list[dict[str, Any]]:
        """Send every queued item whose target is reachable *now*.

        Delivery is on demand, not on a timer. A background deliverer inside the
        TUI would outlive the session that created it and would make it
        impossible to say which terminal actually sent something — the same
        reason the IPC layer has no retry loop.

        Items for targets that are still unreachable stay queued with their
        attempt count bumped, so repeated delivery attempts are visible rather
        than silent.
        """
        from . import projects as proj

        results: list[dict[str, Any]] = []
        for item in self.pending():
            inst = proj._resolve(item.target)
            if inst is None:
                self._bump(item)
                results.append(
                    {
                        "target": item.target,
                        "ok": False,
                        "error": "still not running — kept in the queue",
                        "queued": True,
                    }
                )
                continue
            reply = proj.send_prompt(item.target, item.prompt, timeout=timeout)
            ok = bool(reply.get("ok"))
            self.record(
                item.target,
                item.prompt,
                ok=ok,
                busy=bool(reply.get("busy")),
                error="" if ok else str(reply.get("error") or "send failed"),
            )
            if ok:
                self._remove(item)
            else:
                self._bump(item, str(reply.get("error") or "send failed"))
            results.append(
                {"target": item.target, "ok": ok, "busy": bool(reply.get("busy")),
                 "error": str(reply.get("error") or ""), "from_queue": True}
            )
        return results

    def _remove(self, item: PendingItem) -> None:
        def _apply(data: dict[str, Any]) -> None:
            data["queue"] = [
                e for e in data["queue"]
                if not (e.get("target") == item.target and e.get("prompt") == item.prompt)
            ]

        self._mutate(_apply)

    def _bump(self, item: PendingItem, error: str = "") -> None:
        def _apply(data: dict[str, Any]) -> None:
            for entry in data["queue"]:
                if entry.get("target") == item.target and entry.get("prompt") == item.prompt:
                    entry["attempts"] = int(entry.get("attempts") or 0) + 1
                    if error:
                        entry["last_error"] = error

        self._mutate(_apply)

    # ── reporting ──────────────────────────────────────────────────────
    def summary(self) -> str:
        """One block: open dispatches and pending work.

        Rendered rather than structured because it is read in a tool result and
        in ``/fleet``, both line-oriented. ``projects`` answers "now"; this
        answers "what have I started and not finished".
        """
        data = self._read()
        entries = data["ledger"]
        queue = self.pending()
        open_items = [e for e in entries if not e.get("done")]
        failed = [e for e in open_items if not e.get("ok")]
        lines: list[str] = []
        if not entries and not queue:
            return "Fleet ledger is empty — nothing dispatched from this project yet."
        lines.append(
            f"Fleet: {len(open_items)} open · {len(failed)} never landed · "
            f"{len(queue)} queued · {len(entries)} total"
        )
        if queue:
            lines.append("  queued (waiting for the project to run):")
            for item in queue[-8:]:
                tries = f" ({item.attempts} attempt{'s' if item.attempts != 1 else ''})" if item.attempts else ""
                lines.append(f"    ⏳ {item.target} — {_short(item.prompt)}{tries}")
        if open_items:
            lines.append("  open dispatches (newest first):")
            for entry in reversed(open_items[-8:]):
                mark = "✓" if entry.get("ok") else "✗"
                why = "" if entry.get("ok") else f" — {entry.get('error') or 'failed'}"
                lines.append(f"    {mark} {entry.get('target')} — {_short(entry.get('prompt', ''))}{why}")
        return "\n".join(lines)


def _short(text: str, width: int = 56) -> str:
    one = " ".join(str(text).split())
    return one if len(one) <= width else one[: width - 1] + "…"


#: Marker written into a scaffolded project, so "is this a meta project?" is a
#: file check rather than a config flag that could drift from the prompt file.
META_MARKER = "orchestrator"


def is_meta_project(root: str | Path) -> bool:
    """True if *root* was scaffolded as an orchestrator."""
    return (Path(root).expanduser().resolve() / ".ryu" / f"{META_MARKER}.json").is_file()


def orchestration_root() -> Path:
    """``~/.ryu/orchestration``: the orchestrator's own project, outside every checkout."""
    return (Path.home() / ".ryu" / "orchestration").resolve()


def ensure_orchestration_space() -> tuple[bool, str, bool]:
    """Create, scaffold or refresh the orchestration space.

    Returns ``(ok, root-or-error, created)``. Runs before the space's config is
    loaded at boot, so the orchestrator toolset and persona are in place for the
    very first turn rather than only after a switch.
    """
    root = orchestration_root()
    try:
        root.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        return False, f"Could not create {root}: {exc}", False
    if not is_meta_project(root):
        ok, detail = scaffold(root)
        if not ok:
            return False, f"Could not scaffold {root}: {detail}", False
        return True, str(root), True
    try:
        refresh_prompt(root)
    except Exception:  # noqa: BLE001 - a stale persona must not block boot
        pass
    return True, str(root), False


def scaffold(root: str | Path, *, force: bool = False) -> tuple[bool, str]:
    """Turn *root* into a meta project: the orchestrator persona plus its ledger.

    Writes three things, all inside the project so they travel with it:

    * ``.ryu/system_prompt.txt`` — the orchestrator persona (a custom prompt
      replaces the stock one; ryu re-attaches the tool-use rules itself, so the
      persona deliberately does not try to describe the tool schema).
    * ``.ryu/config.yml`` — ``project_name``/``project_type`` only. Backend and
      model are deliberately *not* written: a meta project should inherit the
      user's model choice, and pinning one here would freeze it.
    * ``.ryu/orchestrator.json`` — the marker, plus which template produced it.

    Existing files are never overwritten without ``force``: pointing this at a
    real project must not replace the system prompt it already depends on.
    """
    base = Path(root).expanduser().resolve()
    if not base.is_dir():
        return False, f"{base} is not a directory"
    data = base / ".ryu"
    prompt_path = data / "system_prompt.txt"
    template = Path(__file__).parent / "templates" / "orchestrator_prompt.txt"
    if not template.is_file():
        return False, f"orchestrator template missing at {template}"
    if prompt_path.exists() and not force:
        return False, (
            f"{prompt_path} already exists — refusing to replace a system prompt "
            "this project may depend on. Re-run with force to overwrite."
        )

    from .locking import atomic_write_text

    data.mkdir(parents=True, exist_ok=True)
    atomic_write_text(prompt_path, template.read_text())

    cfg_path = data / "config.yml"
    if not cfg_path.exists():
        atomic_write_text(
            cfg_path,
            "# Meta project: coordinates sibling ryu terminals.\n"
            "# Backend and model are intentionally absent — they inherit from\n"
            "# ~/.ryu/config.yml so the orchestrator follows your model choice.\n"
            f"project_name: {base.name}\n"
            "project_type: orchestrator\n"
            "tool_set: orchestrator\n",
        )

    marker = {
        "kind": META_MARKER,
        "template": template.name,
        "prompt_digest": prompt_digest(template.read_text()),
        "created": time.time(),
        "root": str(base),
    }
    atomic_write_text(data / f"{META_MARKER}.json", json.dumps(marker, indent=2))
    return True, str(base)


def review_prompt() -> str:
    """The standing review brief dispatched to a project with no open tasks."""
    return (Path(__file__).parent / "templates" / "project_review_prompt.txt").read_text().strip()


def prompt_digest(text: str) -> str:
    """Stable fingerprint of a prompt body, for telling ours from a hand edit."""
    import hashlib

    return hashlib.sha256(text.replace("\r\n", "\n").strip().encode("utf-8")).hexdigest()[:16]


def refresh_prompt(root: str | Path) -> tuple[bool, str]:
    """Bring a meta project's persona up to the current template.

    ``scaffold`` deliberately refuses to overwrite an existing
    ``system_prompt.txt``, because pointing it at a real project must not
    destroy a prompt that project depends on. That refusal had a cost nobody
    noticed: the persona is *copied* at scaffold time, so every orchestrator
    created before a prompt improvement kept the old text forever, and the
    improvement only ever reached projects made afterwards.

    The marker records a digest of what we wrote, so the two cases are
    distinguishable: an untouched copy is ours and may be replaced; anything
    else has been edited by a human and is left exactly as found. Silence about
    which case applied is what would make this unsafe, so both report.
    """
    base = Path(root).expanduser().resolve()
    if not is_meta_project(base):
        return False, f"{base} is not a meta project"
    data = base / ".ryu"
    prompt_path = data / "system_prompt.txt"
    template = Path(__file__).parent / "templates" / "orchestrator_prompt.txt"
    if not template.is_file():
        return False, f"orchestrator template missing at {template}"
    wanted = template.read_text()
    if not prompt_path.exists():
        return False, f"{prompt_path} is missing — re-scaffold with force"
    current = prompt_path.read_text()
    try:
        marker = json.loads((data / f"{META_MARKER}.json").read_text())
    except (OSError, json.JSONDecodeError):
        marker = {}
    recorded = str(marker.get("prompt_digest") or "")

    if current.strip() == wanted.strip():
        # Same text: nothing to write, but record the digest so a later edit is
        # detectable. A legacy project that already matches would otherwise
        # never acquire one and stay permanently unguarded.
        if recorded != prompt_digest(wanted):
            marker["prompt_digest"] = prompt_digest(wanted)
            atomic_write_text(data / f"{META_MARKER}.json", json.dumps(marker, indent=2))
        return True, f"{base.name}: prompt already current"

    if recorded and prompt_digest(current) != recorded:
        return False, (
            f"{base.name}: system_prompt.txt has been edited since scaffolding — "
            "left alone. Diff it against the template, or re-scaffold with force."
        )

    atomic_write_text(prompt_path, wanted)
    marker["prompt_digest"] = prompt_digest(wanted)
    atomic_write_text(data / f"{META_MARKER}.json", json.dumps(marker, indent=2))
    return True, f"{base.name}: prompt updated to the current template"


def meta_status(root: str | Path) -> str:
    """One block describing a meta project and its ledger."""
    base = Path(root).expanduser().resolve()
    if not is_meta_project(base):
        return f"{base} is not a meta project (run `ryu --meta` there to scaffold one)."
    ledger = FleetLedger(base / ".ryu")
    return f"Meta project: {base.name}\n" + ledger.summary()
