"""`/update`: every path is driven by fake runners — no network, no real pip."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from ryu_ai import commands
from ryu_ai.updater import Install, detect_install, is_newer, update, upgrade_command


def _proc(rc=0, out="", err=""):
    return subprocess.CompletedProcess([], rc, out, err)


class Runner:
    """Scripted subprocess: first matching key (substring of the joined argv) wins."""

    def __init__(self, script):
        self.script = script
        self.calls: list[str] = []

    def __call__(self, cmd, **kw):
        line = " ".join(map(str, cmd))
        self.calls.append(line)
        for key, result in self.script.items():
            if key in line:
                if isinstance(result, BaseException):
                    raise result
                return result
        return _proc()


def _pypi(version):
    return lambda url: {"info": {"version": version}}


def test_version_comparison():
    assert is_newer("501", "500")
    assert not is_newer("500", "500")
    assert not is_newer("499", "500")
    assert is_newer("1.10.0", "1.9.2")


def test_up_to_date_is_a_no_op():
    run = Runner({})
    out = update("", run=run, fetch=_pypi("500"), install=Install("pip", "500"))
    assert "up to date" in out and run.calls == []


def test_check_reports_without_installing():
    run = Runner({})
    out = update("check", run=run, fetch=_pypi("501"), install=Install("pip", "500"))
    assert "501 is available" in out and run.calls == []


def test_pypi_upgrade_verifies_installed_version():
    run = Runner({"importlib.metadata": _proc(out="501\n")})
    seen: list[str] = []
    out = update("", progress=seen.append, run=run, fetch=_pypi("501"), install=Install("pip", "500"))
    assert "500 → 501" in out and "restart" in out
    assert any("pip install --upgrade ryu-ai" in c for c in run.calls)
    assert seen and any("upgrading" in s for s in seen)


def test_upgrade_that_did_not_take_is_reported():
    run = Runner({"importlib.metadata": _proc(out="500\n")})
    out = update("", run=run, fetch=_pypi("501"), install=Install("pip", "500"))
    assert "expected 501" in out


def test_offline_permission_timeout_and_missing_tool():
    def offline(url):
        raise OSError("Name or service not known")

    assert "Could not reach PyPI" in update("", run=Runner({}), fetch=offline, install=Install("pip", "500"))
    denied = Runner({"--upgrade": _proc(1, err="ERROR: [Errno 13] Permission denied")})
    assert "Permission denied" in update("", run=denied, fetch=_pypi("501"), install=Install("pip", "500"))
    slow = Runner({"--upgrade": subprocess.TimeoutExpired(["pip"], 180)})
    assert "Timed out" in update("", run=slow, fetch=_pypi("501"), install=Install("pip", "500"))
    nopipx = Runner({"pipx": FileNotFoundError(2, "no", "pipx")})
    assert "not found: pipx" in update("", run=nopipx, fetch=_pypi("501"), install=Install("pipx", "500"))
    assert update("bogus").startswith("Usage")


def test_upgrade_command_per_installer():
    assert upgrade_command("pipx") == ["pipx", "upgrade", "ryu-ai"]
    assert upgrade_command("uv")[:3] == ["uv", "pip", "install"]
    assert upgrade_command("pip")[1:] == ["-m", "pip", "install", "--upgrade", "ryu-ai"]


def _checkout(tmp_path) -> Install:
    (tmp_path / ".git").mkdir()
    return Install("editable", "500", tmp_path)


def test_editable_dirty_tree_is_refused(tmp_path):
    run = Runner({"rev-list": _proc(out="3\n"), "status --porcelain": _proc(out=" M core.py\n")})
    out = update("", run=run, install=_checkout(tmp_path))
    assert "uncommitted changes" in out
    assert not any("pull" in c for c in run.calls)


def test_editable_clean_tree_pulls_and_reinstalls(tmp_path):
    run = Runner({"rev-list": _proc(out="2\n"), "importlib.metadata": _proc(out="502\n")})
    out = update("", run=run, install=_checkout(tmp_path))
    assert "500 → 502" in out
    assert any("pull --ff-only" in c for c in run.calls)
    assert any("pip install -e ." in c for c in run.calls)


def test_editable_up_to_date_and_check(tmp_path):
    inst = _checkout(tmp_path)
    assert "up to date" in update("", run=Runner({"rev-list": _proc(out="0\n")}), install=inst)
    run = Runner({"rev-list": _proc(out="4\n")})
    assert "4 commit(s) behind" in update("check", run=run, install=inst)
    assert not any("pull" in c for c in run.calls)


class _Dist:
    def __init__(self, files):
        self.version = "500"
        self.files = files

    def read_text(self, name):
        return self.files.get(name)


def test_detect_install_kinds(tmp_path):
    site = tmp_path / "site"
    site.mkdir()
    editable = _Dist({"direct_url.json": json.dumps({"url": f"file://{tmp_path}", "dir_info": {"editable": True}})})
    assert detect_install(editable, site) == Install("editable", "500", Path(str(tmp_path)))
    spaced = _Dist({"direct_url.json": json.dumps({"url": "file:///opt/my%20proj", "dir_info": {"editable": True}})})
    assert detect_install(spaced, site).source == Path("/opt/my proj")
    assert detect_install(_Dist({"INSTALLER": "uv\n"}), site).kind == "uv"
    assert detect_install(_Dist({"INSTALLER": "pip\n"}), site).kind == "pip"


def test_git_checkout_without_direct_url_is_editable(tmp_path):
    """Legacy egg-info develop installs carry no direct_url.json."""
    (tmp_path / ".git").mkdir()
    (tmp_path / "pyproject.toml").write_text("")
    assert detect_install(_Dist({}), tmp_path) == Install("editable", "500", tmp_path)


def test_update_is_registered():
    res = commands.resolve("/update check")
    assert res.ok and res.command.handler == "_cmd_update" and res.command.wants_progress
