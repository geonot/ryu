"""One stress harness for every ``.ryu`` store.

Each store's public writer is driven by N processes x M threads, released
together, and the result is checked for three failure classes:

* lost writes: every ``(process, thread, i)`` key must be readable afterwards;
* torn files: the persisted file must parse;
* leaked lock bookkeeping: ``locking._held`` must be empty in every child.

Threads matter as much as processes: ``file_lock`` once keyed only by path, so
two threads of one terminal walked straight past each other.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parent.parent
PROCS, THREADS, WRITES = 3, 4, 3

_CHILD = f"""
import sys, threading
sys.path.insert(0, {str(REPO)!r})
from pathlib import Path
from ryu_ai import locking

store_name, root, start, who = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4]
THREADS, WRITES = {THREADS}, {WRITES}

def writer(store_name, root):
    if store_name == "memory":
        from ryu_ai.memory import MemoryStore
        s = MemoryStore(root)
        return lambda k: s.set(k, "payload " + k)
    if store_name == "conversations":
        from ryu_ai.conversations import ConversationStore
        s = ConversationStore(root)
        return lambda k: s.save([{{"role": "user", "content": [{{"type": "text", "text": k}}]}}], [], name=k)
    if store_name == "tasks":
        from ryu_ai.tasks import TaskManager
        s = TaskManager(root)
        return lambda k: s.create_task(k, "d")
    if store_name == "projects":
        from ryu_ai import projects
        return lambda k: projects.record_project(root / "dirs" / k, name=k)
    if store_name == "metadata":
        from ryu_ai.metadata import MetadataStore
        s = MetadataStore(root)
        return lambda k: s.set(k, "v " + k)
    if store_name == "fleet":
        from ryu_ai.fleet import FleetLedger
        s = FleetLedger(root)
        return lambda k: s.record(k, "prompt " + k, ok=True)
    raise SystemExit("unknown store " + store_name)

write = writer(store_name, root)
errors = []

def run(t):
    try:
        for i in range(WRITES):
            write(f"k-{{who}}-{{t}}-{{i}}")
    except BaseException as exc:
        errors.append(repr(exc))

threads = [threading.Thread(target=run, args=(t,)) for t in range(THREADS)]
while not start.exists():
    pass
for th in threads:
    th.start()
for th in threads:
    th.join()
assert not errors, errors
assert not locking._held, locking._held
"""


def _expected() -> set[str]:
    return {f"k-{p}-{t}-{i}" for p in range(PROCS) for t in range(THREADS) for i in range(WRITES)}


def _written(store: str, root: Path, home: Path) -> set[str]:
    if store == "memory":
        return set(json.loads((root / "memory.json").read_text())["entries"])
    if store == "conversations":
        index = json.loads((root / "index.json").read_text())
        return {m["name"] for m in index["conversations"]}
    if store == "tasks":
        return {yaml.safe_load(f.read_text())["title"] for f in (root / ".ryu" / "tasks").glob("*.task")}
    if store == "projects":
        return {p["name"] for p in json.loads((home / ".ryu" / "projects.json").read_text())["projects"]}
    if store == "metadata":
        raw = json.loads((root / ".ryu" / "metadata.json").read_text())
        return set(raw["entries"])
    if store == "fleet":
        return {e["target"] for e in json.loads((root / "fleet.json").read_text())["ledger"]}
    raise AssertionError(store)


def _store_files(store: str, root: Path, home: Path) -> list[Path]:
    """Every data file *store* writes, plus any scratch file a torn write left."""
    base = home / ".ryu" if store == "projects" else root
    files = [p for p in base.rglob("*") if p.is_file() and p.suffix != ".lock" and "dirs" not in p.parts]
    return sorted(files)


def _shape_error(store: str, path: Path, raw: object) -> str | None:
    """Why *raw* is not a valid *store* file, or None. ``{}`` parses but is still wrong."""

    def rows(value: object, *keys: str) -> bool:
        return isinstance(value, list) and all(isinstance(r, dict) and all(k in r for k in keys) for r in value)

    def entries(value: object, *keys: str) -> bool:
        return isinstance(value, dict) and bool(value) and all(
            isinstance(e, dict) and all(k in e for k in keys) for e in value.values()
        )

    if not isinstance(raw, dict):
        return f"top level is {type(raw).__name__}, not a mapping"
    if store == "memory":
        ok = raw.get("version") == 3 and entries(raw.get("entries"), "data", "summary")
    elif store == "metadata":
        ok = raw.get("version") == 2 and entries(raw.get("entries"), "value", "category")
    elif store == "projects":
        ok = bool(raw.get("projects")) and rows(raw.get("projects"), "path", "name")
    elif store == "fleet":
        ok = bool(raw.get("ledger")) and rows(raw.get("ledger"), "target", "prompt")
        ok = ok and rows(raw.get("queue")) and rows(raw.get("events"))
    elif store == "tasks" and path.name == "next_id.yml":
        ok = bool(raw) and all(isinstance(k, str) and type(v) is int and v > 0 for k, v in raw.items())
    elif store == "tasks":
        ok = all(isinstance(raw.get(k), str) for k in ("title", "status", "description"))
    elif path.name == "index.json":
        ok = bool(raw.get("conversations")) and rows(raw.get("conversations"), "id", "name")
    else:
        meta = raw.get("meta")
        ok = isinstance(meta, dict) and meta.get("id") == path.stem and isinstance(raw.get("messages"), list)
    return None if ok else "parses but has the wrong shape"


def _integrity_failures(store: str, root: Path, home: Path) -> list[str]:
    failures = []
    files = _store_files(store, root, home)
    if not files:
        failures.append(f"{store}: wrote no files")
    for path in files:
        where = f"{store}: {path.relative_to(path.parents[1] if store == 'tasks' else path.parent)}"
        if path.suffix == ".tmp":
            failures.append(f"{where}: scratch file left behind by an unfinished atomic write")
            continue
        try:
            text = path.read_text()
            raw = yaml.safe_load(text) if path.suffix in (".task", ".yml") else json.loads(text)
        except (ValueError, yaml.YAMLError) as exc:
            failures.append(f"{where}: torn, does not parse ({exc.__class__.__name__})")
            continue
        problem = _shape_error(store, path, raw)
        if problem:
            failures.append(f"{where}: {problem}")
    return failures


_PRIMARY = {
    "memory": "memory.json",
    "metadata": ".ryu/metadata.json",
    "fleet": "fleet.json",
    "conversations": "index.json",
    "tasks": ".ryu/tasks/1.task",
}


@pytest.mark.parametrize("content", ["{}", '{"version": 3, "entries": {}}', '{"entries": {"k": 1', "[]"])
@pytest.mark.parametrize("store", ["memory", "conversations", "tasks", "projects", "metadata", "fleet"])
def test_integrity_check_rejects_torn_or_hollow_files(store: str, content: str, tmp_path: Path) -> None:
    root, home = tmp_path / "store", tmp_path / "home"
    target = home / ".ryu" / "projects.json" if store == "projects" else root / _PRIMARY[store]
    target.parent.mkdir(parents=True)
    target.write_text(content)
    failures = _integrity_failures(store, root, home)
    assert failures and target.name in failures[0], failures


@pytest.mark.parametrize("store", ["memory", "conversations", "tasks", "projects", "metadata", "fleet"])
def test_store_survives_processes_times_threads(store: str, tmp_path: Path) -> None:
    root, home = tmp_path / "store", tmp_path / "home"
    root.mkdir()
    home.mkdir()
    for key in _expected():
        (root / "dirs" / key).mkdir(parents=True)
    start = tmp_path / "go"
    env = {**os.environ, "HOME": str(home)}
    procs = [
        subprocess.Popen(
            [sys.executable, "-c", textwrap.dedent(_CHILD), store, str(root), str(start), str(p)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=str(tmp_path),
            env=env,
        )
        for p in range(PROCS)
    ]
    start.write_text("")
    for proc in procs:
        _, err = proc.communicate(timeout=60)
        assert proc.returncode == 0, err.decode()[-2000:]
    failures = _integrity_failures(store, root, home)
    assert not failures, "\n".join(failures)
    missing = _expected() - _written(store, root, home)
    assert not missing, f"{store}: {len(missing)} of {len(_expected())} writes lost"
