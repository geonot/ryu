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


def test_write_paths_multi_file_edit():
    inp = {"edits": [{"path": "a.py"}, {"path": "b.py"}, "garbage"]}
    assert write_paths_of("multi_file_edit", inp) == ["a.py", "b.py"]


def test_write_paths_multi_file_edit_commands():
    assert write_paths_of("multi_file_edit", {"edits": [{"command": "create", "path": "/x"}]}) == ["/x"]
    assert write_paths_of("multi_file_edit", {"edits": [{"command": "undo", "path": "/x"}]}) == ["/x"]


def test_read_paths_multi_file_read():
    assert read_paths_of("multi_file_read", {"files": [{"path": "/a"}, {"path": "/b"}]}) == ["/a", "/b"]


def test_read_paths_covers_search_files_multiple_roots():
    """A deny rule that only saw 'path' was bypassable via the 'paths' list."""
    assert read_paths_of("search_files", {"paths": ["/a", "/b"]}) == ["/a", "/b"]
    assert read_paths_of("search_files", {"path": "/solo"}) == ["/solo"]
    assert read_paths_of("search_files", {"paths": "/one"}) == ["/one"]
    assert read_paths_of("search_files", {"query": "x"}) == []


def test_off_mode_is_a_total_noop(tmp_path):
    sb = _policy(tmp_path, mode="off")
    assert sb.gate("multi_file_edit", {"edits": [{"command": "create", "path": "/etc/passwd"}]}) is None
    assert sb.wrap_bash("rm -rf /") == ("rm -rf /", "")


def test_jail_allows_writes_inside_project_and_data_root(tmp_path):
    sb = _policy(tmp_path)
    assert sb.write_allowed(str(tmp_path / "src" / "x.py"))
    assert sb.write_allowed(str(tmp_path / ".ryu" / "tasks" / "1.task"))
    assert sb.gate("multi_file_edit", {"edits": [{"path": str(tmp_path / "a.py")}]}) is None


def test_jail_denies_writes_outside_project(tmp_path):
    sb = _policy(tmp_path)
    denial = sb.gate("multi_file_edit", {"edits": [{"command": "create", "path": "/etc/cron.d/evil"}]})
    assert denial is not None and "sandbox denied write" in denial
    denial = sb.gate("multi_file_edit", {"edits": [{"path": str(Path.home() / ".bashrc")}]})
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


def test_multi_file_edit_relative_escape_is_jailed(tmp_path):
    sb = _policy(tmp_path)
    denial = sb.gate("multi_file_edit", {"edits": [{"path": "../../etc/passwd"}]})
    assert denial is not None


def test_jail_denies_secret_reads(tmp_path):
    sb = _policy(tmp_path)
    home = Path.home()
    for secret in (home / ".ssh" / "id_rsa", home / ".aws" / "credentials", home / ".kube" / "config"):
        denial = sb.gate("multi_file_read", {"files": [{"path": str(secret)}]})
        assert denial is not None and "secret" in denial, secret


def test_jail_allows_normal_reads(tmp_path):
    sb = _policy(tmp_path)
    assert sb.gate("multi_file_read", {"files": [{"path": str(tmp_path / "README.md")}]}) is None
    assert sb.gate("multi_file_read", {"files": [{"path": "/etc/hostname"}]}) is None


def test_read_tools_all_covered(tmp_path):
    sb = _policy(tmp_path)
    secret = str(Path.home() / ".ssh" / "id_ed25519")
    assert sb.gate("multi_file_read", {"files": [{"path": secret}]}) is not None
    assert sb.gate("file_overview", {"path": secret}) is not None
    assert sb.gate("search_files", {"path": secret}) is not None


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

    monkeypatch.setattr(sbmod.shutil, "which", lambda name: "/usr/bin/bwrap" if name == "bwrap" else None)
    sb = _policy(tmp_path)
    cmd, notice = sb.wrap_bash("echo hi")
    assert cmd.startswith("bwrap ") and notice == ""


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


def test_from_config_defaults_off():
    sb = SandboxPolicy.from_config(SimpleNamespace())
    assert sb.mode == "off"
    sb2 = SandboxPolicy.from_config(SimpleNamespace(sandbox_mode="chroot"))
    assert sb2.mode == "off"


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
    out = te.exec_tool(
        {
            "name": "multi_file_edit",
            "input": {"edits": [{"command": "create", "path": "/tmp/escape-attempt.txt", "file_text": "x"}]},
            "id": "t1",
        }
    )
    assert "sandbox denied write" in out
    assert te._session_tool_errors == 1


def _fake_home_with_secrets(tmp_path, monkeypatch) -> Path:
    home = tmp_path / "home"
    (home / ".ssh").mkdir(parents=True)
    (home / ".ssh" / "id_rsa").write_text("BEGIN SECRETMARK\n")
    (home / ".aws").mkdir()
    (home / ".aws" / "credentials").write_text("SECRETMARK aws\n")
    (home / "notes.txt").write_text("SECRETMARK public\n")
    monkeypatch.setenv("HOME", str(home))
    return home


def test_jail_search_from_home_skips_secret_dirs(tmp_path, monkeypatch):
    home = _fake_home_with_secrets(tmp_path, monkeypatch)
    monkeypatch.chdir(tmp_path)
    te = _make_executor(tmp_path, "jail")
    te.sandbox.project_root = tmp_path
    out = te.exec_tool({"name": "search_files", "input": {"query": "SECRETMARK", "path": str(home)}, "id": "t1"})
    assert "notes.txt" in out
    assert "id_rsa" not in out and "credentials" not in out


def test_off_mode_search_from_home_is_unfiltered(tmp_path, monkeypatch):
    home = _fake_home_with_secrets(tmp_path, monkeypatch)
    monkeypatch.chdir(tmp_path)
    te = _make_executor(tmp_path, "off")
    out = te.exec_tool({"name": "search_files", "input": {"query": "SECRETMARK", "path": str(home)}, "id": "t1"})
    assert "id_rsa" in out


def _overview_root_with_secret_link(tmp_path, monkeypatch) -> Path:
    home = _fake_home_with_secrets(tmp_path, monkeypatch)
    root = tmp_path / "browse"
    root.mkdir()
    (root / "keys").symlink_to(home / ".ssh")
    (root / "readme.txt").write_text("hi\n")
    return root


def test_jail_file_overview_skips_secret_symlink(tmp_path, monkeypatch):
    root = _overview_root_with_secret_link(tmp_path, monkeypatch)
    monkeypatch.chdir(tmp_path)
    te = _make_executor(tmp_path, "jail")
    te.sandbox.project_root = tmp_path
    out = te.exec_tool({"name": "file_overview", "input": {"path": str(root)}, "id": "t1"})
    assert "readme.txt" in out
    assert "id_rsa" not in out


def test_off_mode_file_overview_is_unfiltered(tmp_path, monkeypatch):
    root = _overview_root_with_secret_link(tmp_path, monkeypatch)
    monkeypatch.chdir(tmp_path)
    te = _make_executor(tmp_path, "off")
    out = te.exec_tool({"name": "file_overview", "input": {"path": str(root)}, "id": "t1"})
    assert "id_rsa" in out


def test_exec_tool_jail_allows_inside_write(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    te = _make_executor(tmp_path, "jail")
    te.sandbox.project_root = tmp_path
    out = te.exec_tool(
        {
            "name": "multi_file_edit",
            "input": {"edits": [{"command": "create", "path": str(tmp_path / "ok.txt"), "file_text": "fine"}]},
            "id": "t1",
        }
    )
    assert "CREATED" in out


def test_exec_tool_off_mode_unchanged(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    te = _make_executor(tmp_path, "off")
    outside = tmp_path.parent / "outside-write.txt"
    out = te.exec_tool(
        {
            "name": "multi_file_edit",
            "input": {"edits": [{"command": "create", "path": str(outside), "file_text": "y"}]},
            "id": "t1",
        }
    )
    assert "CREATED" in out
    outside.unlink()


def test_modes_constant():
    assert SANDBOX_MODES == ("off", "jail", "docker")
