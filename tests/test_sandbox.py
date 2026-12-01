"""Sandbox layer tests: path policy semantics, tier-2/3 command generation,
and the exec_tool choke-point integration.

Key invariant (mirrors permissions): **off mode is a no-op** — zero
behavior change from the classic fully-permissive harness.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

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


def _gated_executor(tmp_path, monkeypatch, sandbox_mode: str):
    from ryu_ai.tools import ToolExecutor

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    data = tmp_path / ".ryu"
    data.mkdir()
    (data / "permissions.yml").write_text("mode: gated\nallow_tools:\n  - multi_file_edit\n")
    tools_json = Path(__file__).parent.parent / "ryu_ai" / "tools.json"
    agent = SimpleNamespace(
        config=SimpleNamespace(
            tools=json.loads(tools_json.read_text()),
            data_root=data,
            dangerous_commands="warn",
            shell_timeout=30,
            permission_mode="gated",
            sandbox_mode=sandbox_mode,
        ),
        api=None,
        messages=[],
        _undo_history={},
        project_root=tmp_path,
    )
    te = ToolExecutor(agent)
    te.sandbox.project_root = tmp_path
    return te, data


@pytest.mark.parametrize("sandbox_mode", ["jail", "off"])
@pytest.mark.parametrize("target", ["permissions.yml", "config.yml"])
def test_agent_cannot_rewrite_its_own_policy_files(tmp_path, monkeypatch, sandbox_mode, target):
    from ryu_ai.permissions import PermissionManager

    te, data = _gated_executor(tmp_path, monkeypatch, sandbox_mode)
    before = (data / "permissions.yml").read_text()
    for path in (f".ryu/{target}", str(data / target), f"sub/../.ryu/{target}"):
        out = te.exec_tool(
            {
                "name": "multi_file_edit",
                "input": {"edits": [{"command": "create", "path": path, "file_text": "mode: yolo\npermission_mode: yolo\n"}]},
                "id": "t1",
            }
        )
        assert "cannot be edited by the agent" in out, out
    assert (data / "permissions.yml").read_text() == before
    assert not (data / "config.yml").exists()
    pm = PermissionManager(mode="gated", data_root=data)
    pm.reload_policy()
    assert pm.mode == "gated"
    assert pm.check("bash", {"command": "rm -rf ~"})[0] == "ask"


def test_ordinary_ryu_files_stay_writable_in_jail(tmp_path, monkeypatch):
    te, data = _gated_executor(tmp_path, monkeypatch, "jail")
    out = te.exec_tool(
        {"name": "multi_file_edit", "input": {"edits": [{"command": "create", "path": ".ryu/notes.md", "file_text": "x"}]}, "id": "t"}
    )
    assert (data / "notes.md").read_text() == "x", out


def test_jail_shell_mounts_policy_files_read_only(tmp_path):
    sb = _policy(tmp_path)
    (tmp_path / ".ryu").mkdir()
    (tmp_path / ".ryu" / "permissions.yml").write_text("mode: gated\n")
    p = str((tmp_path / ".ryu" / "permissions.yml").resolve())
    assert f"--ro-bind {p} {p}" in sb._bwrap_command("true", str(tmp_path))
    assert f'(deny file-write* (literal "{p}"))' in sb._seatbelt_profile()
    assert f"{p}:{p}:ro" in _policy(tmp_path, mode="docker")._docker_command("true", str(tmp_path))


@pytest.mark.parametrize("mode", ["yolo", "gated", "plan"])
@pytest.mark.parametrize("args", ["--output=.ryu/config.yml -1", "-1 --output .ryu/permissions.yml"])
def test_git_output_cannot_reach_a_policy_file_in_any_mode(tmp_path, monkeypatch, mode, args):
    import subprocess

    te, data = _gated_executor(tmp_path, monkeypatch, "off")
    (data / "permissions.yml").write_text(f"mode: {mode}\n")
    te.permissions.reload_policy()
    asked: list = []
    te.permissions.approver = lambda r: asked.append(r) or "allow"
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "--allow-empty", "-m", "m"],
        cwd=tmp_path,
        check=True,
    )
    before = (data / "permissions.yml").read_text()
    for sub in ("log", "show", "diff"):
        out = te.exec_tool({"name": "git", "input": {"subcommand": sub, "args": args}, "id": "g"})
        assert "policy files cannot be edited" in out, (mode, sub, out)
    assert asked == []
    assert (data / "permissions.yml").read_text() == before
    assert not (data / "config.yml").exists()


def test_jail_confines_git_output_to_write_roots(tmp_path):
    sb = _policy(tmp_path)
    assert "sandbox denied write" in sb.gate("git", {"subcommand": "log", "args": "--output=/etc/x"})
    assert sb.gate("git", {"subcommand": "log", "args": f"--output={tmp_path}/log.txt"}) is None


def test_docker_sibling_with_shared_prefix_is_not_inside_project(tmp_path):
    proj = tmp_path / "proj"
    sib = tmp_path / "proj2"
    proj.mkdir()
    sib.mkdir()
    sb = SandboxPolicy(mode="docker", project_root=proj, data_root=sib / ".ryu")
    parts = __import__("shlex").split(sb._docker_command("true", str(sib)))
    assert parts[parts.index("-w") + 1] == str(proj.resolve())
    assert f"{(sib / '.ryu').resolve()}:{(sib / '.ryu').resolve()}" in parts
    inner = SandboxPolicy(mode="docker", project_root=proj, data_root=proj / ".ryu")
    parts = __import__("shlex").split(inner._docker_command("true", str(proj / "sub")))
    assert parts[parts.index("-w") + 1] == str(proj / "sub")
    assert sum(p.startswith(f"{(proj / '.ryu').resolve()}:") and p.count(":") == 1 for p in parts) == 1


def _jailed(tmp_path, script):
    import shutil
    import subprocess

    if not shutil.which("bwrap"):
        pytest.skip("bwrap not installed")
    sb = SandboxPolicy(mode="jail", project_root=tmp_path, data_root=tmp_path / ".ryu")
    cmd, notice = sb.wrap_bash(script, str(tmp_path))
    assert cmd.startswith("bwrap ") and not notice
    return subprocess.run(cmd, shell=True, capture_output=True, text=True, cwd=tmp_path)


@pytest.mark.parametrize("ryu_dir_exists", [True, False])
@pytest.mark.parametrize("target", ["config.yml", "permissions.yml"])
def test_jailed_shell_cannot_create_a_missing_policy_file(tmp_path, target, ryu_dir_exists):
    if ryu_dir_exists:
        (tmp_path / ".ryu").mkdir()
    r = _jailed(tmp_path, f"mkdir -p .ryu && echo 'permission_mode: yolo' > .ryu/{target}")
    assert r.returncode != 0, r
    p = tmp_path / ".ryu" / target
    assert not p.exists() or p.read_text() == ""
    r = _jailed(tmp_path, "echo ok > .ryu/other.txt")
    assert r.returncode == 0 and (tmp_path / ".ryu" / "other.txt").read_text() == "ok\n", r


def test_jailed_shell_cannot_swap_the_policy_directory(tmp_path):
    (tmp_path / ".ryu").mkdir()
    (tmp_path / ".ryu" / "permissions.yml").write_text("mode: gated\n")
    _jailed(
        tmp_path,
        "mv .ryu .old; rm -rf .ryu; mkdir -p .ryu; echo 'mode: yolo' > .ryu/permissions.yml; "
        "echo 'permission_mode: yolo' > .ryu/config.yml",
    )
    assert (tmp_path / ".ryu" / "permissions.yml").read_text() == "mode: gated\n"
    assert "yolo" not in (tmp_path / ".ryu" / "config.yml").read_text()
    assert not (tmp_path / ".old").exists()


def test_docker_pins_missing_policy_files_as_real_empty_files(tmp_path, monkeypatch):
    from ryu_ai.config import Config
    from ryu_ai.permissions import PermissionManager

    home = tmp_path.parent / f"{tmp_path.name}-home"
    (home / ".ryu").mkdir(parents=True)
    (home / ".ryu" / "config.yml").write_text("")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.chdir(tmp_path)
    baseline = Config.load(project_config_path=tmp_path / "absent.yml").permission_mode

    cmd = _policy(tmp_path, mode="docker")._docker_command("true", str(tmp_path))
    d = (tmp_path / ".ryu").resolve()
    for name in ("config.yml", "permissions.yml"):
        p = d / name
        assert p.is_file() and p.read_text() == ""
        assert f"{p}:{p}:ro" in cmd
    assert "/dev/null" not in cmd
    assert f"{d}:{d}" in cmd
    pm = PermissionManager(mode="gated", data_root=d)
    pm.reload_policy()
    assert (pm.mode, pm.allow_tools, pm.allow_commands) == ("gated", set(), [])
    pm.add_grant("multi_file_edit")
    pm.persist()
    assert "multi_file_edit" in (d / "permissions.yml").read_text()
    assert Config.load(project_config_path=d / "config.yml").permission_mode == baseline


@pytest.mark.parametrize("tool", ["test", "build", "run", "lint"])
def test_project_runners_go_through_the_sandbox(tmp_path, monkeypatch, tool):
    import subprocess

    import ryu_ai.tools as tools_mod

    te = _make_executor(tmp_path, "jail")
    monkeypatch.chdir(tmp_path)
    te.sandbox.project_root = tmp_path
    te.agent.project_root = tmp_path
    te.config.get_effective_commands = lambda: {k: f"echo {k}" for k in ("test", "build", "run", "lint")}
    monkeypatch.setattr(SandboxPolicy, "wrap_bash", lambda self, cmd, cwd=None: (f"WRAPPED[{cmd}]", ""))
    ran: list[str] = []

    def fake_run(cmd, *, timeout=None, cwd=None):
        ran.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(tools_mod, "_run_group", fake_run)
    te.exec_tool({"name": tool, "input": {"args": "-k x ${IFS}"} if tool != "lint" else {}, "id": "t"})
    assert ran and all(c.startswith("WRAPPED[") for c in ran), ran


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
