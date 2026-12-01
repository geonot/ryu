"""Task management: create, list, update, delete, complete, expand tasks."""

from __future__ import annotations

import copy
import logging
import re as _re
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

from .locking import atomic_write_text, file_lock

try:
    _YamlLoader: Any = yaml.CSafeLoader
except AttributeError:  # pragma: no cover - pure-Python PyYAML build
    _YamlLoader = yaml.SafeLoader


def _yaml_load(text: str) -> Any:
    """``yaml.safe_load`` using the C loader when the build provides one."""
    return yaml.load(text, Loader=_YamlLoader)


log = logging.getLogger("ryu")

#: Open but not actionable: listed with their status, never counted as
#: remaining work and never picked as the next task.
PARKED_STATUSES = frozenset({"deferred", "blocked"})


def is_actionable(task: dict[str, Any]) -> bool:
    return task.get("status") not in PARKED_STATUSES and task.get("status") != "complete"

#: str(path) -> ((mtime_ns, size), parsed task). See TaskManager._parse_cached.
_PARSE_CACHE: dict[str, tuple[tuple[int, int], dict[str, Any]]] = {}


TASK_FIELDS: dict[str, type] = {
    "title": str,
    "status": str,
    "atomic": bool,
    "priority": str,
    "blocked_by": list,
    "created_at": str,
    "updated_at": str,
    "result": str,
    "description": str,
    "notes": list,
}
TASK_KEYS = tuple(TASK_FIELDS)

_KEY_LINE = _re.compile(r"^(" + "|".join(TASK_KEYS) + r"):(?:[ \t](.*))?$")


def recover_task_yaml(content: str) -> dict[str, Any]:
    """Parse a task file whose YAML is malformed, one top-level key at a time.

    Hand-authored task files often carry unquoted scalars containing ``: ``
    which poison the whole document. Splitting on known top-level keys and
    parsing each value independently confines the damage to one field.
    """
    blocks: list[tuple[str, list[str]]] = []
    for line in content.splitlines():
        m = _KEY_LINE.match(line)
        if m:
            blocks.append((m.group(1), [m.group(2) or ""]))
        elif blocks and (not line.strip() or line[:1] in " \t"):
            blocks[-1][1].append(line)
    task: dict[str, Any] = {}
    for key, lines in blocks:
        raw = "\n".join(lines).strip("\n")
        try:
            value = yaml.safe_load(raw)
        except yaml.YAMLError:
            value = None
        expected = TASK_FIELDS[key]
        if not isinstance(value, expected) and raw.strip():
            value = " ".join(raw.split()) if expected is str else expected()
        task[key] = value
    return task


_FIELD_DEFAULTS: dict[str, Any] = {"status": "pending", "priority": "medium", "title": "Untitled"}


def coerce_task_fields(task: dict[str, Any]) -> dict[str, Any]:
    """Force every known field to its ``TASK_FIELDS`` type, in place.

    Valid YAML can still carry the wrong type (``blocked_by: "12"`` parses
    to a str, which iterates as ``['1', '2']``; ``priority: [high]`` is
    unhashable). Scalars become one-element lists, never character lists.
    """
    for key, expected in TASK_FIELDS.items():
        if key not in task or isinstance(task[key], expected):
            continue
        value = task[key]
        if expected is list:
            if key == "blocked_by" and isinstance(value, (str, int)) and not isinstance(value, bool):
                text = str(value).strip()
                task[key] = [text] if text else []
            else:
                task[key] = []
        elif expected is bool:
            task[key] = False
        elif key in _FIELD_DEFAULTS or value is None:
            task[key] = _FIELD_DEFAULTS.get(key, "")
        else:
            task[key] = str(value)
    if isinstance(task.get("blocked_by"), list):
        task["blocked_by"] = [str(b) for b in task["blocked_by"] if b is not None and not isinstance(b, (list, dict))]
    return task


class TaskFileEncodingError(ValueError):
    """A task file is not valid UTF-8, so rewriting it would replace its bytes."""


class TaskConflict(RuntimeError):
    """The task changed status between a caller's decision and its write."""

    def __init__(self, task_id: str, current: dict[str, Any]) -> None:
        super().__init__(f"task {task_id} is now {current.get('status')!r}")
        self.task = current


def _refuse_non_utf8(path: Path) -> None:
    try:
        path.read_bytes().decode("utf-8")
    except FileNotFoundError:
        return
    except UnicodeDecodeError as e:
        raise TaskFileEncodingError(
            f"{path} is not valid UTF-8 (invalid byte at offset {e.start}); refusing to rewrite it, "
            "which would replace those bytes. Fix the file's encoding by hand first."
        ) from None


class TaskManager:
    """Manages hierarchical task files in ``.ryu/tasks/``.

    ``root`` is the project directory the task files belong to.  It is a
    constructor argument rather than a live ``Path.cwd()`` read because the
    project is a per-session dimension: a session pointed at project B must
    read and write B's tasks, not the terminal's boot directory.
    """

    def __init__(self, root: Path | None = None) -> None:
        self.root = Path(root) if root is not None else None

    def get_tasks_dir(self) -> Path:
        tasks_dir = (self.root or Path.cwd()) / ".ryu" / "tasks"
        tasks_dir.mkdir(parents=True, exist_ok=True)
        return tasks_dir

    def validate_task_id(self, task_id: str) -> bool:
        return bool(_re.fullmatch(r"(?:0|[1-9][0-9]*)(?:-(?:0|[1-9][0-9]*))*", task_id))

    def parse_task_file(self, path: Path) -> dict[str, Any]:
        raw = path.read_bytes()
        try:
            content = raw.decode("utf-8")
            bad_at: int | None = None
        except UnicodeDecodeError as e:
            content = raw.decode("utf-8", errors="replace")
            bad_at = e.start
        try:
            task = _yaml_load(content) or {}
            if not isinstance(task, dict):
                raise yaml.YAMLError(f"expected a mapping, got {type(task).__name__}")
        except yaml.YAMLError as e:
            task = recover_task_yaml(content)
            if task and bad_at is not None:
                log.warning("Malformed task file %s is not valid UTF-8 (offset %d); not repairing it", path, bad_at)
            elif task:
                log.warning("Repaired malformed task file %s (%s)", path, str(e).splitlines()[0])
                try:
                    atomic_write_text(
                        path,
                        yaml.dump(
                            {k: task[k] for k in TASK_KEYS if k in task},
                            default_flow_style=False,
                            sort_keys=False,
                            allow_unicode=True,
                        )
                    )
                except OSError:
                    pass
            else:
                log.warning("Failed to parse task file %s: %s", path, e)
        coerce_task_fields(task)
        task["id"] = path.stem
        task.setdefault("title", "Untitled")
        task.setdefault("status", "pending")
        task.setdefault("atomic", False)
        task.setdefault("priority", "medium")
        task.setdefault("blocked_by", [])
        task.setdefault("description", "")
        task.setdefault("result", "")
        task.setdefault("created_at", "")
        task.setdefault("updated_at", "")
        return task

    def write_task_file(
        self,
        task_id: str,
        title: str,
        description: str,
        atomic: bool = False,
        status: str = "pending",
        result: str = "",
        priority: str = "medium",
        blocked_by: list[str] | None = None,
        created_at: str | None = None,
        updated_at: str | None = None,
        notes: list | None = None,
    ) -> Path:
        tasks_dir = self.get_tasks_dir()
        path = tasks_dir / f"{task_id}.task"
        _refuse_non_utf8(path)
        now = datetime.now().isoformat(timespec="seconds")
        task_data = {
            "title": title,
            "status": status,
            "atomic": atomic,
            "priority": priority,
            "blocked_by": blocked_by or [],
            "created_at": created_at or now,
            "updated_at": now,
            "result": result,
            "description": description,
        }
        if notes:
            task_data["notes"] = list(notes)
        atomic_write_text(path, yaml.dump(task_data, default_flow_style=False, sort_keys=False, allow_unicode=True))
        return path

    def update_task(self, task_id: str, expect_status: str | None = None, **changes: Any) -> dict[str, Any] | None:
        """Re-read *task_id* and write it back with *changes*, under one lock.

        Callers decide on a stale parse, so the write must start from the
        current file: otherwise a sibling's completion (or any field it set)
        is overwritten by this caller's snapshot. Returns the written task, or
        None if the file is gone. With *expect_status*, raises
        :class:`TaskConflict` (writing nothing) when the re-read status differs:
        the caller's decision was made on a state that no longer exists.
        """
        path = self.get_tasks_dir() / f"{task_id}.task"
        with file_lock(path):
            if not path.exists():
                return None
            task = self.parse_task_file(path)
            if expect_status is not None and task.get("status") != expect_status:
                raise TaskConflict(task_id, task)
            task.update(changes)
            self.write_task_file(
                task_id,
                task.get("title", ""),
                task.get("description", ""),
                task.get("atomic", False),
                task.get("status", "pending"),
                task.get("result", ""),
                task.get("priority", "medium"),
                task.get("blocked_by", []),
                task.get("created_at"),
                notes=task.get("notes") or None,
            )
            return task

    def create_task(
        self, title: str, description: str, parent_id: str | None = None, **fields: Any
    ) -> tuple[str, Path]:
        """Allocate the next free id and write the task under one cross-process lock.

        Picking the id and writing the file are two steps; without the lock two
        terminals pick the same id and the second write replaces the first.
        """
        with file_lock(self.get_tasks_dir() / "next_id"):
            task_id = self.get_next_task_id(parent_id)
            path = self.write_task_file(task_id, title, description, **fields)
            marks = self._id_marks()
            marks[parent_id or ""] = int(task_id.rsplit("-", 1)[-1])
            atomic_write_text(self._marks_path(), yaml.safe_dump(marks, sort_keys=True))
            return task_id, path

    def raise_marks(self, task_ids: list[str]) -> None:
        """Record ids about to be deleted so they are never reissued; caller holds the next_id lock."""
        marks = self._id_marks()
        for tid in task_ids:
            parent, _, num = tid.rpartition("-")
            if num.isascii() and num.isdigit():
                marks[parent] = max(marks.get(parent, 0), int(num))
        atomic_write_text(self._marks_path(), yaml.safe_dump(marks, sort_keys=True))

    def _marks_path(self) -> Path:
        return self.get_tasks_dir() / "next_id.yml"

    def _id_marks(self) -> dict[str, int]:
        """Highest id ever allocated per parent ('' is top level), so a deleted id is never reissued."""
        try:
            raw = yaml.safe_load(self._marks_path().read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, yaml.YAMLError):
            return {}
        if not isinstance(raw, dict):
            return {}
        return {str(k): v for k, v in raw.items() if isinstance(v, int) and not isinstance(v, bool)}

    def get_next_task_id(self, parent_id: str | None = None) -> str:
        tasks_dir = self.get_tasks_dir()
        prefix = f"{parent_id}-" if parent_id else ""
        nums = [self._id_marks().get(parent_id or "", 0)]
        for f in tasks_dir.glob(f"{prefix}*.task"):
            suffix = f.stem[len(prefix) :]
            if suffix.isascii() and suffix.isdigit():
                nums.append(int(suffix))
        return f"{prefix}{max(nums) + 1}"

    def get_child_tasks(self, parent_id: str) -> list[dict[str, Any]]:
        tasks_dir = self.get_tasks_dir()
        prefix = f"{parent_id}-"
        children = []
        for f in tasks_dir.glob(f"{prefix}*.task"):
            suffix = f.stem[len(prefix) :]
            if "-" not in suffix:
                children.append(self.parse_task_file(f))
        return sorted(children, key=lambda t: int(t["id"].split("-")[-1]) if t["id"].split("-")[-1].isdigit() else 0)

    def get_all_descendants(self, parent_id: str) -> list[dict[str, Any]]:
        descendants = []
        children = self.get_child_tasks(parent_id)
        for child in children:
            descendants.append(child)
            descendants.extend(self.get_all_descendants(child["id"]))
        return descendants

    def update_parent_status(self, task_id: str) -> None:
        parts = task_id.split("-")
        if len(parts) <= 1:
            return
        parent_id = "-".join(parts[:-1])
        tasks_dir = self.get_tasks_dir()
        parent_path = tasks_dir / f"{parent_id}.task"
        if not parent_path.exists():
            return
        children = self.get_child_tasks(parent_id)
        if children and all(c.get("status") == "complete" for c in children):
            status = self.parse_task_file(parent_path).get("status")
            if status != "complete":
                try:
                    self.update_task(parent_id, expect_status=status, status="complete", result="All subtasks complete")
                except (TaskConflict, TaskFileEncodingError) as e:
                    log.warning("Parent %s not auto-completed: %s", parent_id, e)
                    return
            self.update_parent_status(parent_id)

    def is_task_blocked(self, task: dict[str, Any]) -> tuple[bool, list[str]]:
        blocked_by = task.get("blocked_by", [])
        if not blocked_by:
            return False, []
        tasks_dir = self.get_tasks_dir()
        blocking = []
        for blocker_id in blocked_by:
            blocker_path = tasks_dir / f"{blocker_id}.task"
            if blocker_path.exists():
                blocker = self.parse_task_file(blocker_path)
                if blocker.get("status") != "complete":
                    blocking.append(blocker_id)
        return len(blocking) > 0, blocking

    def tasks_fingerprint(self) -> tuple:
        """Cheap change-token for the whole task set: no YAML parsing.

        A ``stat()`` sweep is ~100x cheaper than parsing every task file, so
        pollers (the TUI refreshes on a 2s tick) can early-return on an
        unchanged fingerprint instead of re-parsing the directory each time.
        """
        try:
            return tuple(
                sorted(
                    (p.name, st.st_mtime_ns, st.st_size)
                    for p in self.get_tasks_dir().glob("*.task")
                    if (st := p.stat())
                )
            )
        except OSError:
            return ()

    def _parse_cached(self, path: Path) -> dict[str, Any]:
        """``parse_task_file`` memoised on (path, mtime_ns, size).

        The TUI re-lists tasks on the UI thread whenever any file changes; a
        full YAML re-parse of every task cost ~45 ms at 30 tasks. With this,
        one changed file costs one parse.
        """
        try:
            st = path.stat()
        except OSError:
            return self.parse_task_file(path)
        key = (st.st_mtime_ns, st.st_size)
        hit = _PARSE_CACHE.get(str(path))
        if hit is not None and hit[0] == key:
            return copy.deepcopy(hit[1])
        task = self.parse_task_file(path)
        if len(_PARSE_CACHE) > 4096:
            _PARSE_CACHE.clear()
        _PARSE_CACHE[str(path)] = (key, copy.deepcopy(task))
        return task

    def get_all_tasks(self) -> list[dict[str, Any]]:
        """Return every task file as a parsed dict, sorted by ID."""
        tasks_dir = self.get_tasks_dir()
        tasks = [self._parse_cached(f) for f in tasks_dir.glob("*.task")]

        def _sort_key(t: dict[str, Any]) -> tuple[int, ...]:
            try:
                return tuple(int(p) for p in t["id"].split("-"))
            except (ValueError, KeyError):
                return (0,)

        return sorted(tasks, key=_sort_key)

    def find_next_atomic_task(self, parent_id: str | None = None) -> dict[str, Any] | None:
        tasks_dir = self.get_tasks_dir()
        if parent_id:
            children = self.get_child_tasks(parent_id)
        else:
            top_level = [f for f in tasks_dir.glob("*.task") if "-" not in f.stem]
            children = sorted(
                [self.parse_task_file(f) for f in top_level],
                key=lambda t: int(t["id"]) if t["id"].isdigit() else 0,
            )

        priority_order = {"high": 0, "medium": 1, "low": 2}
        children = sorted(children, key=lambda t: priority_order.get(t.get("priority", "medium"), 1))

        for child in children:
            if not is_actionable(child):
                continue
            is_blocked, _ = self.is_task_blocked(child)
            if is_blocked:
                continue
            if child.get("atomic"):
                return child
            if not self.get_child_tasks(child["id"]):
                return child
            subtask = self.find_next_atomic_task(child["id"])
            if subtask:
                return subtask
        return None
