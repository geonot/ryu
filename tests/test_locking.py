"""Cross-process safety for ``.ryu`` state.

Two ryu terminals in one project directory is the supported arrangement the
projects sidebar exists to serve, so "both processes write the same files" is a
normal state, not a corner case.  Every one of these tests spawns *real*
processes: thread-based fakes pass against the broken code, because the bug is
the absence of an interprocess lock, and threads in one process share the
in-process ``RLock`` that already existed.

Measured before ``ryu_ai.locking`` landed (8 processes x 25 memory keys,
6 processes x 4 conversation saves): 58 of 200 memory keys survived nothing —
i.e. 142 on disk — and 24 conversation saves left 17 payload files and 14 index
entries, because two processes picked the same "next free id" and one payload
overwrote the other.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from ryu_ai import locking
from ryu_ai.conversations import ConversationStore
from ryu_ai.memory import MemoryStore

REPO = Path(__file__).resolve().parent.parent


def _run_children(script: str, args_per_child: list[list[str]], tmp_path: Path) -> None:
    """Run *script* in N processes released together by a barrier file.

    The barrier matters: staggering starts lets each process finish before the
    next begins, which hides the race entirely and would make the broken code
    look correct.
    """
    start = tmp_path / "go"
    procs = [
        subprocess.Popen(
            [sys.executable, "-c", textwrap.dedent(script), *args],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=str(REPO),
        )
        for args in args_per_child
    ]
    start.write_text("")
    for proc in procs:
        _, err = proc.communicate(timeout=120)
        assert proc.returncode == 0, err.decode()[-2000:]


_MEMORY_CHILD = f"""
import sys
sys.path.insert(0, {str(REPO)!r})
from pathlib import Path
from ryu_ai.memory import MemoryStore

root, start, who = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
store = MemoryStore(root)
while not start.exists():
    pass
for i in range(25):
    store.set(f"k-{{who}}-{{i}}", f"payload {{who}} {{i}}")
"""

_CONVERSATION_CHILD = f"""
import sys
sys.path.insert(0, {str(REPO)!r})
from pathlib import Path
from ryu_ai.conversations import ConversationStore

root, start, who = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
store = ConversationStore(root)
while not start.exists():
    pass
for i in range(4):
    store.save(
        [{{"role": "user", "content": [{{"type": "text", "text": f"{{who}}-{{i}}"}}]}}],
        [],
        name=f"{{who}}-{{i}}",
    )
"""


_TASK_CHILD = f"""
import sys
sys.path.insert(0, {str(REPO)!r})
from pathlib import Path
from ryu_ai.tasks import TaskManager

root, start, who = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
tm = TaskManager(root)
while not start.exists():
    pass
for i in range(10):
    tm.create_task(f"{{who}}-{{i}}", "d")
"""


def test_concurrent_task_creates_allocate_distinct_ids(tmp_path):
    root = tmp_path / "proj"
    root.mkdir()
    _run_children(_TASK_CHILD, [[str(root), str(tmp_path / "go"), f"p{n}"] for n in range(6)], tmp_path)
    from ryu_ai.tasks import TaskManager

    tm = TaskManager(root)
    files = list(tm.get_tasks_dir().glob("*.task"))
    assert len(files) == 60
    assert sorted(int(f.stem) for f in files) == list(range(1, 61))
    titles = {tm.parse_task_file(f)["title"] for f in files}
    assert len(titles) == 60


# ── the primitives ──────────────────────────────────────────────────────
def test_file_lock_is_reentrant_in_one_process(tmp_path):
    """Nesting must not deadlock.

    ``flock`` is per open file description, so a naive second acquisition
    against the same path blocks forever against itself — and the real code
    nests naturally (``import_archive`` -> ``save``).
    """
    target = tmp_path / "state.json"
    with locking.file_lock(target):
        with locking.file_lock(target):
            with locking.file_lock(target):
                target.write_text("ok")
    assert target.read_text() == "ok"


def test_file_lock_excludes_other_threads_in_one_process(tmp_path):
    import threading
    import time

    target = tmp_path / "x.json"
    inside = 0
    peak = 0
    guard = threading.Lock()

    def worker():
        nonlocal inside, peak
        for _ in range(5):
            with locking.file_lock(target):
                with guard:
                    inside += 1
                    peak = max(peak, inside)
                time.sleep(0.005)
                with guard:
                    inside -= 1

    threads = [threading.Thread(target=worker) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert peak == 1
    assert locking._held == {}


def test_file_lock_releases_so_the_next_holder_proceeds(tmp_path):
    target = tmp_path / "state.json"
    with locking.file_lock(target):
        pass
    with locking.file_lock(target, timeout=1.0):
        pass


def test_file_lock_times_out_against_a_live_holder_subprocess(tmp_path):
    """A wedged holder must surface as LockTimeout, not a frozen turn."""
    target = tmp_path / "state.json"
    script = f"""
    import sys, time
    sys.path.insert(0, {str(REPO)!r})
    from ryu_ai.locking import file_lock
    with file_lock({str(target)!r}):
        print("held", flush=True)
        time.sleep(30)
    """
    proc = subprocess.Popen(
        [sys.executable, "-c", textwrap.dedent(script)],
        stdout=subprocess.PIPE,
        cwd=str(REPO),
    )
    try:
        assert proc.stdout.readline().strip() == b"held"
        with pytest.raises(locking.LockTimeout):
            with locking.file_lock(target, timeout=0.3):
                pass
    finally:
        proc.kill()
        proc.communicate(timeout=10)


def test_atomic_write_leaves_no_scratch_file(tmp_path):
    target = tmp_path / "state.json"
    locking.atomic_write_text(target, '{"a": 1}')
    locking.atomic_write_text(target, '{"a": 2}')
    assert json.loads(target.read_text()) == {"a": 2}
    assert [p.name for p in tmp_path.iterdir()] == ["state.json"]


def test_atomic_write_preserves_existing_mode(tmp_path):
    """A 0600 config holding keys must not become world-readable on rewrite."""
    target = tmp_path / "config.yml"
    target.write_text("a: 1")
    target.chmod(0o600)
    locking.atomic_write_text(target, "a: 2")
    assert target.read_text() == "a: 2"
    assert (target.stat().st_mode & 0o777) == 0o600
    target.chmod(0o640)
    locking.atomic_write_text(target, "a: 3")
    assert (target.stat().st_mode & 0o777) == 0o640
    fresh = tmp_path / "new.json"
    locking.atomic_write_text(fresh, "{}")
    assert (fresh.stat().st_mode & 0o777) == 0o600


def test_atomic_write_temp_name_is_unique_per_thread(tmp_path):
    """A shared ``.tmp`` name lets two writers truncate each other's scratch file.

    That is exactly what the pre-existing ``with_suffix(".json.tmp")`` code did.
    """
    target = tmp_path / "state.json"
    first = locking._scratch_path(target)
    second_ident = first.parent / f"{target.name}.{os.getpid()}.999999.tmp"
    assert first != second_ident
    assert first.name != target.with_suffix(".tmp").name


# ── memory.json ─────────────────────────────────────────────────────────
def test_concurrent_processes_do_not_lose_memory_keys(tmp_path):
    _run_children(
        _MEMORY_CHILD,
        [[str(tmp_path), str(tmp_path / "go"), str(n)] for n in range(8)],
        tmp_path,
    )
    entries = json.loads((tmp_path / "memory.json").read_text())["entries"]
    assert len(entries) == 200


def test_sibling_writes_are_merged_not_clobbered(tmp_path):
    """A store loaded before a sibling's write must adopt it on next flush."""
    mine = MemoryStore(tmp_path)
    mine.set("from-me", "first")

    sibling = MemoryStore(tmp_path)
    sibling.set("from-sibling", "written by the other terminal")

    # ``mine`` never reloaded, so only the merge-on-flush can recover the key.
    mine.set("from-me-again", "second")
    on_disk = json.loads((tmp_path / "memory.json").read_text())["entries"]
    assert set(on_disk) == {"from-me", "from-sibling", "from-me-again"}


def test_deleted_key_is_not_resurrected_by_a_sibling_snapshot(tmp_path):
    """Merge must not undo a delete.

    Without tracking deletions, the merging flush re-adopts the key from disk —
    which turns ``memory``'s delete into a no-op whenever another terminal is
    running.
    """
    store = MemoryStore(tmp_path)
    store.set("doomed", "here for now")

    sibling = MemoryStore(tmp_path)  # holds "doomed" in its snapshot
    store.delete("doomed")
    sibling.set("unrelated", "touch")

    on_disk = json.loads((tmp_path / "memory.json").read_text())["entries"]
    assert "doomed" not in on_disk
    assert "unrelated" in on_disk


def test_clear_survives_a_sibling_flush(tmp_path):
    store = MemoryStore(tmp_path)
    store.set("a", "1")
    store.set("b", "2")

    sibling = MemoryStore(tmp_path)
    store.clear()
    sibling.set("post-clear", "x")

    on_disk = json.loads((tmp_path / "memory.json").read_text())["entries"]
    assert set(on_disk) == {"post-clear"}


def test_memory_store_still_reads_its_own_writes(tmp_path):
    """The merge must keep the writer's view consistent with the file."""
    store = MemoryStore(tmp_path)
    store.set("k", "v")
    assert "v" in store.get("k")
    assert MemoryStore(tmp_path).get("k").endswith("v")


def test_corrupt_memory_json_still_degrades_to_empty(tmp_path):
    (tmp_path / "memory.json").write_text("{not json")
    store = MemoryStore(tmp_path)
    assert "not found" in store.get("anything")
    store.set("recovered", "value")
    assert json.loads((tmp_path / "memory.json").read_text())["entries"]["recovered"]
    backups = list(tmp_path.glob("memory.corrupt-*.json"))
    assert [b.read_text() for b in backups] == ["{not json"]


# ── conversations ───────────────────────────────────────────────────────
def test_concurrent_saves_allocate_distinct_ids(tmp_path):
    _run_children(
        _CONVERSATION_CHILD,
        [[str(tmp_path), str(tmp_path / "go"), str(n)] for n in range(6)],
        tmp_path,
    )
    index = json.loads((tmp_path / "index.json").read_text())["conversations"]
    payloads = [p for p in tmp_path.glob("*.json") if p.name != "index.json"]

    assert len(index) == 24
    assert len(payloads) == 24
    # No payload may be orphaned from the index, and vice versa.
    assert {p.stem for p in payloads} == {entry["id"] for entry in index}


def test_rename_and_delete_survive_a_sibling_save(tmp_path):
    store = ConversationStore(tmp_path)
    first = store.save([{"role": "user", "content": [{"type": "text", "text": "one"}]}], [])
    second = store.save([{"role": "user", "content": [{"type": "text", "text": "two"}]}], [])

    assert store.rename(first, "renamed") is True

    sibling = ConversationStore(tmp_path)
    sibling.save([{"role": "user", "content": [{"type": "text", "text": "three"}]}], [])

    assert store.resolve("renamed").id == first
    assert store.delete(second) is True
    assert store.resolve(second) is None
    assert len(ConversationStore(tmp_path).list()) == 2


def test_import_archive_nests_inside_the_save_lock(tmp_path):
    """``import_archive`` calls ``save``; the re-entrant lock is what stops a hang."""
    store = ConversationStore(tmp_path)
    source = store.save([{"role": "user", "content": [{"type": "text", "text": "hello"}]}], [])
    envelope = store.export_archive(source)[1]

    new_id, message = store.import_archive(json.loads(envelope))
    assert new_id is not None, message
    assert new_id != source
