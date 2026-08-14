"""Sandbox layer tests: path policy semantics, tier-2/3 command generation,
and the exec_tool choke-point integration.

Key invariant (mirrors permissions): **off mode is a no-op** — zero
behavior change from the classic fully-permissive harness.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from ryu_ai.sandbox import (
    SANDBOX_MODES,
    SandboxPolicy,
    read_paths_of,
    write_paths_of,
)


def _policy(tmp_path, mode="jail", **kw) -> SandboxPolicy:
    return SandboxPolicy(
        mode=mode,
        project_root=tmp_path,
        data_root=tmp_path / ".ryu",
        **kw,
    )


# ── path extraction ───────────────────────────────────────────────────────

def test_write_paths_edit_tool_mutating_vs_view():
    assert write_paths_of("str_replace_based_edit_tool",
                          {"command": "create", "path": "/x"}) == ["/x"]
    assert write_paths_of("str_replace_based_edit_tool",
                          {"command": "view", "path": "/x"}) == []


def test_write_paths_multi_file_edit():
    inp = {"edits": [{"path": "a.py"}, {"path": "b.py"}, "garbage"]}
    assert write_paths_of("multi_file_edit", inp) == ["a.py", "b.py"]


def test_write_paths_apply_patch_targets():
    patch = (
        "--- a/src/mod.py\n+++ b/src/mod.py\n@@ -1 +1 @@\n-x\n+y\n"
        "--- /dev/null\n+++ b/new.py\n@@ -0,0 +1 @@\n+z\n"
        "--- a/gone.py\n+++ /dev/null\n@@ -1 +0,0 @@\n-q\n"
    )
    assert write_paths_of("apply_patch", {"patch": patch}) == ["src/mod.py", "new.py"]


def test_read_paths_multi_file_read_and_view():
    assert read_paths_of("multi_file_read",
                         {"files": [{"path": "/a"}, {"path": "/b"}]}) == ["/a", "/b"]
    assert read_paths_of("str_replace_based_edit_tool",
                         {"command": "view", "path": "/a"}) == ["/a"]


# ── write jail ────────────────────────────────────────────────────────────

def test_off_mode_is_a_total_noop(tmp_path):
    sb = _policy(tmp_path, mode="off")
    assert sb.gate("str_replace_based_edit_tool",
                   {"command": "create", "path": "/etc/passwd"}) is None
    assert sb.wrap_bash("rm -rf /") == ("rm -rf /", "")


def test_jail_allows_writes_inside_project_and_data_root(tmp_path):
    sb = _policy(tmp_path)
    assert sb.write_allowed(str(tmp_path / "src" / "x.py"))
    assert sb.write_allowed(str(tmp_path / ".ryu" / "tasks" / "1.task"))
    assert sb.gate("multi_file_edit",
                   {"edits": [{"path": str(tmp_path / "a.py")}]}) is None


def test_jail_denies_writes_outside_project(tmp_path):
    sb = _policy(tmp_path)
    denial = sb.gate("str_replace_based_edit_tool",
                     {"command": "create", "path": "/etc/cron.d/evil"})
    assert denial is not None and "sandbox denied write" in denial
    denial = sb.gate("multi_file_edit",
                     {"edits": [{"path": str(Path.home() / ".bashrc")}]})
    assert denial is not None


def test_jail_relative_paths_resolve_against_project(tmp_path):
    sb = _policy(tmp_path)
    assert sb.write_allowed("src/inside.py")
    assert not sb.write_allowed("../outside.py")


def test_jail_symlink_escape_denied(tmp_path):
    outside = tmp_path.parent / "outside-target"
    outside.mkdir(exist_ok=True)
    link = tmp_path / "sneaky"
    link.symlink_to(outside)
    sb = _policy(tmp_path)
    assert not sb.write_allowed(str(link / "f.txt"))


def test_extra_write_roots(tmp_path):
    scratch = tmp_path.parent / "scratch-area"
    scratch.mkdir(exist_ok=True)
    sb = _policy(tmp_path, extra_write_roots=[scratch])
    assert sb.write_allowed(str(scratch / "notes.txt"))


def test_apply_patch_targets_are_jailed(tmp_path):
    sb = _policy(tmp_path)
    patch = "--- a/../../etc/passwd\n+++ b/../../etc/passwd\n@@ -1 +1 @@\n-x\n+y\n"
    denial = sb.gate("apply_patch", {"patch": patch})
    assert denial is not None


# ── secret read denial ────────────────────────────────────────────────────

def test_jail_denies_secret_reads(tmp_path):
    sb = _policy(tmp_path)
    home = Path.home()
    for secret in (home / ".ssh" / "id_rsa",
                   home / ".aws" / "credentials",
                   home / ".kube" / "config"):
        denial = sb.gate("multi_file_read", {"files": [{"path": str(secret)}]})
        assert denial is not None and "secret" in denial, secret


def test_jail_allows_normal_reads(tmp_path):
    sb = _policy(tmp_path)
    assert sb.gate("multi_file_read",
                   {"files": [{"path": str(tmp_path / "README.md")}]}) is None
    # reads OUTSIDE the project are fine (only writes are jailed) as long
    # as they are not secrets
    assert sb.gate("multi_file_read",
                   {"files": [{"path": "/etc/hostname"}]}) is None


def test_read_tools_all_covered(tmp_path):
    sb = _policy(tmp_path)
    secret = str(Path.home() / ".ssh" / "id_ed25519")
    assert sb.gate("str_replace_based_edit_tool",
                   {"command": "view", "path": secret}) is not None
    assert sb.gate("file_overview", {"path": secret}) is not None
    assert sb.gate("diff_files", {"path_a": secret}) is not None


# ── tier 2: bash wrapping ─────────────────────────────────────────────────

def test_bwrap_command_shape(tmp_path):
    sb = _policy(tmp_path)
    wrapped = sb._bwrap_command("echo hi", str(tmp_path))
    assert wrapped.startswith("bwrap ")
    assert "--ro-bind / /" in wrapped
    assert f"--bind {tmp_path} {tmp_path}" in wrapped
    assert "'echo hi'" in wrapped or "echo hi" in wrapped


def test_bwrap_network_unshare(tmp_path):
    sb = _policy(tmp_path, network=False)
    assert "--unshare-net" in sb._bwrap_command("true", str(tmp_path))
    sb2 = _policy(tmp_path, network=True)
    assert "--unshare-net" not in sb2._bwrap_command("true", str(tmp_path))


def test_seatbelt_profile_confines_writes(tmp_path):
    sb = _policy(tmp_path)
    profile = sb._seatbelt_profile()
    assert "(deny file-write*)" in profile
    assert f'(subpath "{tmp_path.resolve()}")' in profile


def test_wrap_bash_degrades_loudly_without_wrapper(tmp_path, monkeypatch):
    import ryu_ai.sandbox as sbmod
    monkeypatch.setattr(sbmod.shutil, "which", lambda name: None)
    sb = _policy(tmp_path)
    cmd, notice = sb.wrap_bash("echo hi")
    assert cmd == "echo hi"
    assert "sandbox notice" in notice


def test_wrap_bash_prefers_bwrap(tmp_path, monkeypatch):
    import ryu_ai.sandbox as sbmod
    monkeypatch.setattr(sbmod.shutil, "which",
                        lambda name: "/usr/bin/bwrap" if name == "bwrap" else None)
    sb = _policy(tmp_path)
    cmd, notice = sb.wrap_bash("echo hi")
    assert cmd.startswith("bwrap ") and notice == ""


# ── tier 3: docker ────────────────────────────────────────────────────────

def test_docker_command_shape(tmp_path):
    sb = _policy(tmp_path, mode="docker", docker_image="alpine:3")
    cmd, notice = sb.wrap_bash("echo hi")
    assert notice == ""
    proj = str(tmp_path.resolve())
    assert "docker run --rm" in cmd
    assert f"-v {proj}:{proj}" in cmd
    assert "alpine:3" in cmd
    assert "'echo hi'" in cmd or "echo hi" in cmd


def test_docker_network_none(tmp_path):
    sb = _policy(tmp_path, mode="docker", network=False)
    cmd, _ = sb.wrap_bash("true")
    assert "--network none" in cmd


# ── config + choke point integration ──────────────────────────────────────

def test_from_config_defaults_off():
    sb = SandboxPolicy.from_config(SimpleNamespace())
    assert sb.mode == "off"
    sb2 = SandboxPolicy.from_config(SimpleNamespace(sandbox_mode="chroot"))
    assert sb2.mode == "off"  # unknown mode degrades to off


def _make_executor(tmp_path, sandbox_mode: str):
    from ryu_ai.tools import ToolExecutor

    tools_json = Path(__file__).parent.parent / "ryu_ai" / "tools.json"
    agent = SimpleNamespace(
        config=SimpleNamespace(
            tools=json.loads(tools_json.read_text()),
            data_root=tmp_path / ".ryu",
            dangerous_commands="warn",
            shell_timeout=30,
            permission_mode="yolo",
            sandbox_mode=sandbox_mode,
        ),
        api=None,
        messages=[],
        _undo_history={},
    )
    return ToolExecutor(agent)


def test_exec_tool_jail_denies_outside_write(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    te = _make_executor(tmp_path, "jail")
    te.sandbox.project_root = tmp_path
    out = te.exec_tool({
        "name": "str_replace_based_edit_tool",
        "input": {"command": "create", "path": "/tmp/escape-attempt.txt",
                  "file_text": "x"},
        "id": "t1",
    })
    assert "sandbox denied write" in out
    assert te._session_tool_errors == 1


def test_exec_tool_jail_allows_inside_write(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    te = _make_executor(tmp_path, "jail")
    te.sandbox.project_root = tmp_path
    out = te.exec_tool({
        "name": "str_replace_based_edit_tool",
        "input": {"command": "create", "path": str(tmp_path / "ok.txt"),
                  "file_text": "fine"},
        "id": "t1",
    })
    assert "File created" in out


def test_exec_tool_off_mode_unchanged(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    te = _make_executor(tmp_path, "off")
    outside = tmp_path.parent / "outside-write.txt"
    out = te.exec_tool({
        "name": "str_replace_based_edit_tool",
        "input": {"command": "create", "path": str(outside), "file_text": "y"},
        "id": "t1",
    })
    assert "File created" in out
    outside.unlink()


def test_modes_constant():
    assert SANDBOX_MODES == ("off", "jail", "docker")
