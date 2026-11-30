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
    missing = _expected() - _written(store, root, home)
    assert not missing, f"{store}: {len(missing)} of {len(_expected())} writes lost"
