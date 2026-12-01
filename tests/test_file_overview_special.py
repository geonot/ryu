"""file_overview must never open special files or choke on non-UTF-8 source (task 88)."""

from __future__ import annotations

import os
import threading

import pytest

from ryu_ai.file_overview import dir_overview, file_structure_overview


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs mkfifo")
def test_fifo_does_not_hang_dir_or_file_overview(tmp_path):
    os.mkfifo(tmp_path / "pipe")
    (tmp_path / "a.py").write_text("def f():\n    pass\n")
    out: dict[str, str] = {}

    def run() -> None:
        out["dir"] = dir_overview(tmp_path)
        out["file"] = file_structure_overview(tmp_path / "pipe")

    t = threading.Thread(target=run, daemon=True)
    t.start()
    t.join(5)
    if t.is_alive():
        # Unblock the stuck open() so the daemon thread can exit.
        fd = os.open(tmp_path / "pipe", os.O_WRONLY | os.O_NONBLOCK)
        os.close(fd)
        pytest.fail("file_overview opened a FIFO and blocked")
    assert "pipe" in out["dir"] and "special file" in out["dir"]
    assert "a.py" in out["dir"]
    assert "special file" in out["file"]


def test_non_utf8_python_file_does_not_raise(tmp_path):
    p = tmp_path / "bad.py"
    p.write_bytes(b"x = 1\n# \xff\xfe\x00x\n")
    assert "bad.py" in file_structure_overview(p)
    assert "bad.py" in dir_overview(tmp_path)

