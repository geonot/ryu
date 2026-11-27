"""Tests for /build /test /run /lint commands, project auto-detection, and multi-facet subprojects."""

from __future__ import annotations

import json
import textwrap
from pathlib import Path
from types import SimpleNamespace

import pytest

from ryu_ai import commands as cmdreg
from ryu_ai.config import (
    Config,
    Subproject,
    detect_project_commands,
    detect_project_type,
    detect_subprojects,
)
from ryu_ai.core import Ryu
from ryu_ai.tools import ToolExecutor

TOOLS = json.loads((Path(__file__).resolve().parent.parent / "ryu_ai" / "tools.json").read_text())


def _write_yaml(path: Path, body: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(body))


def _make_config(tmp_path: Path, monkeypatch, project_yaml: str | None = None) -> Config:
    home = tmp_path / "home"
    _write_yaml(home / ".ryu" / "config.yml", "backend: openrouter\nmodel: test-m\n")
    monkeypatch.setattr(Path, "home", lambda: home)
    proj = tmp_path / "proj"
    proj.mkdir(parents=True, exist_ok=True)
    cfg_path = proj / ".ryu" / "config.yml"
    if project_yaml is not None:
        _write_yaml(cfg_path, project_yaml)
    return Config.load(project_config_path=cfg_path)


def _make_agent_and_executor(cfg: Config, root: Path) -> tuple[Ryu, ToolExecutor]:
    cfg.tools = TOOLS
    cfg.data_root = root / ".ryu"
    cfg.data_root.mkdir(parents=True, exist_ok=True)
    cfg.permission_mode = "yolo"
    cfg.dangerous_commands = "yolo"
    cfg.project_root = root

    ryu = object.__new__(Ryu)
    ryu.config = cfg
    ryu.sessions = SimpleNamespace(
        active=SimpleNamespace(project_root=str(root)),
        default_root=str(root),
    )
    ryu.api = None
    ryu.messages = []
    ryu._undo_history = {}
    te = ToolExecutor(ryu)
    te._audit_log = lambda *a, **kw: None
    ryu.tool_executor = te
    return ryu, te


# ── auto-detection of project_type & commands ────────────────────────────


@pytest.mark.parametrize(
    ("filename", "content", "expected"),
    [
        ("Cargo.toml", "[package]\nname='x'\n", "rust"),
        ("go.mod", "module example.com/x\n", "go"),
        ("pyproject.toml", "[project]\nname='x'\n", "python"),
        ("setup.py", "from setuptools import setup\n", "python"),
        ("pom.xml", "<project/>", "java"),
        ("build.gradle", "plugins {}", "java"),
        ("CMakeLists.txt", "cmake_minimum_required(VERSION 3.20)\n", "cpp"),
        ("App.csproj", "<Project/>", "dotnet"),
        ("Makefile", "build:\n\techo hi\ntest:\n\techo ok\n", "make"),
        ("package.json", '{"name": "app"}', "node"),
        ("package.json", '{"dependencies": {"next": "15.0.0"}}', "web-fullstack"),
    ],
)
def test_detect_project_type_markers(tmp_path, filename, content, expected):
    (tmp_path / filename).write_text(content)
    assert detect_project_type(tmp_path) == expected


def test_detect_node_package_manager_and_scripts(tmp_path):
    (tmp_path / "pnpm-lock.yaml").write_text("")
    (tmp_path / "package.json").write_text(
        json.dumps(
            {
                "name": "web",
                "scripts": {
                    "build": "vite build",
                    "test": "vitest",
                    "dev": "vite",
                    "lint": "eslint .",
                    "lint:fix": "eslint . --fix",
                },
            }
        )
    )
    cmds = detect_project_commands(tmp_path)
    assert cmds["build"] == "pnpm run build"
    assert cmds["test"] == "pnpm test"
    assert cmds["run"] == "pnpm run dev"
    assert cmds["lint"] == "pnpm run lint"
    assert cmds["lint_fix"] == "pnpm run lint:fix"


def test_detect_gradle_wrapper_and_makefile_targets(tmp_path):
    gdir = tmp_path / "g"
    gdir.mkdir()
    (gdir / "build.gradle.kts").write_text("")
    (gdir / "gradlew").write_text("#!/bin/sh\n")
    gcmds = detect_project_commands(gdir)
    assert gcmds["build"] == "./gradlew build"
    assert gcmds["test"] == "./gradlew test"

    mdir = tmp_path / "m"
    mdir.mkdir()
    (mdir / "Makefile").write_text(".PHONY: all\nbuild:\n\t@true\ncheck:\n\t@true\nlint:\n\t@true\nfmt:\n\t@true\n")
    mcmds = detect_project_commands(mdir)
    assert mcmds["build"] == "make build"
    assert mcmds["test"] == "make check"
    assert mcmds["lint"] == "make lint"
    assert mcmds["lint_fix"] == "make fmt"
    assert mcmds["run"] == ""


def test_config_load_autodetects_and_explicit_always_wins(tmp_path, monkeypatch):
    proj = tmp_path / "proj"
    proj.mkdir()
    (proj / "Cargo.toml").write_text("[package]\nname='demo'\n")

    cfg = _make_config(tmp_path, monkeypatch, project_yaml=None)
    assert cfg.project_type == "rust"
    assert "project_type" not in cfg.explicit
    cmds = cfg.get_effective_commands()
    assert cmds["build"] == "cargo build"
    assert cmds["test"] == "cargo test"

    # Explicit config overrides both project_type and individual commands
    cfg2 = _make_config(
        tmp_path,
        monkeypatch,
        project_yaml="project_type: python\ntest_command: pytest -x\nbuild_command: make wheel\n",
    )
    assert cfg2.project_type == "python"
    assert "project_type" in cfg2.explicit
    cmds2 = cfg2.get_effective_commands()
    assert cmds2["build"] == "make wheel"
    assert cmds2["test"] == "pytest -x"
    assert cmds2["lint"] == "ruff check ."


# ── multi-facet subprojects ──────────────────────────────────────────────


def test_detect_subprojects_direct_and_monorepo_containers(tmp_path):
    (tmp_path / "frontend").mkdir()
    (tmp_path / "frontend" / "package.json").write_text('{"scripts": {"build": "vite build", "test": "vitest"}}')
    (tmp_path / "backend").mkdir()
    (tmp_path / "backend" / "go.mod").write_text("module example.com/backend\n")
    (tmp_path / "packages" / "core").mkdir(parents=True)
    (tmp_path / "packages" / "core" / "Cargo.toml").write_text("[package]\nname='core'\n")
    # Skipped dirs must not be picked up
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "Makefile").write_text("test:\n\t@true\n")

    subs = detect_subprojects(tmp_path)
    assert set(subs) == {"frontend", "backend", "core"}
    assert subs["frontend"].project_type == "node"
    assert subs["backend"].project_type == "go"
    assert subs["core"].path == "packages/core"
    assert subs["core"].project_type == "rust"


def test_subprojects_config_overrides_and_disables_autodetect(tmp_path, monkeypatch):
    proj = tmp_path / "proj"
    (proj / "frontend").mkdir(parents=True)
    (proj / "frontend" / "package.json").write_text('{"name": "fe"}')
    (proj / "api").mkdir(parents=True)
    (proj / "api" / "pyproject.toml").write_text("[project]\nname='api'\n")

    cfg = _make_config(
        tmp_path,
        monkeypatch,
        project_yaml="""
        subprojects:
          frontend:
            path: frontend
            test_command: npm run test:ci
        """,
    )
    subs = cfg.get_subprojects(proj)
    assert set(subs) == {"frontend", "api"}
    assert subs["frontend"].auto_detected is False
    assert subs["frontend"].get_effective_commands(proj)["test"] == "npm run test:ci"
    assert subs["api"].auto_detected is True
    assert subs["api"].get_effective_commands(proj)["test"] == "pytest"

    # Empty subprojects: {} disables auto-detection
    cfg_off = _make_config(tmp_path, monkeypatch, project_yaml="subprojects: {}\n")
    assert cfg_off.get_subprojects(proj) == {}


# ── ToolExecutor cwd & target execution ──────────────────────────────────


def test_project_tools_run_in_project_root_and_subproject_cwd(tmp_path, monkeypatch):
    proj = tmp_path / "proj"
    fe = proj / "frontend"
    fe.mkdir(parents=True)
    (proj / "root.txt").write_text("root-marker")
    (fe / "fe.txt").write_text("fe-marker")

    # Deliberately chdir somewhere completely different to prove cwd=project_root/subproject
    other = tmp_path / "elsewhere"
    other.mkdir()
    monkeypatch.chdir(other)

    cfg = Config()
    cfg.build_command = "pwd"
    cfg.run_command = "cat root.txt"
    cfg.test_command = "python3 -c \"import os; print('1 passed in 0.01s'); print(os.getcwd())\""
    cfg.lint_command = "python3 -c \"import os; print(os.getcwd())\""
    cfg.subprojects = {
        "frontend": Subproject(
            name="frontend",
            path="frontend",
            build_command="pwd && cat fe.txt",
            test_command="python3 -c \"import os; print('CWD=' + os.getcwd())\"",
            lint_command="python3 -c \"import os; print('LINTCWD=' + os.getcwd())\"",
        )
    }

    _ryu, te = _make_agent_and_executor(cfg, proj)

    assert str(proj.resolve()) in te._exec_project_cmd("build", {})
    assert "root-marker" in te._exec_project_cmd("run", {})
    assert str(proj.resolve()) in te._exec_test({"verbose": True})
    assert str(proj.resolve()) in te._exec_lint({})

    # Subproject target runs inside frontend/
    fe_build = te._exec_project_cmd("build", {"target": "frontend"})
    assert str(fe.resolve()) in fe_build and "fe-marker" in fe_build

    fe_test = te._exec_test({"target": "frontend", "verbose": True})
    assert f"CWD={fe.resolve()}" in fe_test

    fe_lint = te._exec_lint({"target": "frontend"})
    assert f"LINTCWD={fe.resolve()}" in fe_lint

    # Unknown target gives actionable error
    err = te._exec_project_cmd("build", {"target": "nope"})
    assert err.startswith("Error:") and "frontend" in err


def test_build_test_command_resolves_selector_relative_to_work_dir(tmp_path, monkeypatch):
    proj = tmp_path / "proj"
    (proj / "tests").mkdir(parents=True)
    (proj / "tests" / "test_one.py").write_text("")
    other = tmp_path / "other"
    other.mkdir()
    monkeypatch.chdir(other)

    cfg = Config()
    _ryu, te = _make_agent_and_executor(cfg, proj)
    got = te._build_test_command("pytest tests/ -q", "tests/test_one.py -q", work_dir=proj)
    assert got == "pytest tests/test_one.py -q"

    node = te._build_test_command("pytest tests/ -q", "tests/test_one.py::test_fn -q", work_dir=proj)
    assert node == "pytest tests/test_one.py::test_fn -q"

    cls_node = te._build_test_command(
        "python -m pytest tests/ -q",
        "tests/test_one.py::TestSuite::test_case -x",
        work_dir=proj,
    )
    assert cls_node == "python -m pytest -q tests/test_one.py::TestSuite::test_case -x"


# ── slash commands /build /test /run /lint + /project & system prompt ────


def test_slash_commands_registered_and_delegate_to_executor(tmp_path):
    proj = tmp_path / "proj"
    (proj / "backend").mkdir(parents=True)

    cfg = Config()
    cfg.project_name = "demo"
    cfg.project_type = "python"
    cfg.build_command = "echo built-root"
    cfg.run_command = "echo ran-root"
    cfg.test_command = "echo '2 passed in 0.01s'"
    cfg.lint_command = "echo 'All checks passed!'"
    cfg.subprojects = {
        "backend": Subproject(
            name="backend",
            path="backend",
            project_type="go",
            build_command="echo built-backend",
            run_command="echo ran-backend",
            test_command="echo 'backend-test-ok'",
            lint_command="echo 'All checks passed!'",
        )
    }

    ryu, te = _make_agent_and_executor(cfg, proj)

    for name in ("build", "test", "run", "lint"):
        assert cmdreg.get(name) is not None

    assert "built-root" in ryu.handle_slash_command("/build")
    assert "built-backend" in ryu.handle_slash_command("/build backend")
    assert "built-backend" in ryu.handle_slash_command("/build -t backend --flag")
    assert "ran-root" in ryu.handle_slash_command("/run")
    assert "ran-backend" in ryu.handle_slash_command("/run backend")
    assert "backend-test-ok" in ryu.handle_slash_command("/test backend --raw")
    assert "clean" in ryu.handle_slash_command("/lint").lower()

    # Verify /lint --fix passes fix=True and paths
    captured: list[dict] = []
    te._exec_lint = lambda inp: (captured.append(inp) or "ok")  # type: ignore[method-assign]
    ryu.handle_slash_command("/lint backend --fix pkg/")
    assert captured == [{"target": "backend", "fix": True, "paths": "pkg/"}]


def test_project_cmd_and_system_prompt_render_subprojects(tmp_path):
    proj = tmp_path / "proj"
    (proj / "web").mkdir(parents=True)
    (proj / "web" / "package.json").write_text('{"scripts": {"build": "vite build", "test": "vitest"}}')

    cfg = Config()
    cfg.project_name = "mono"
    cfg.project_type = "python"
    cfg.project_root = proj
    cfg.subprojects = detect_subprojects(proj)

    ryu, _te = _make_agent_and_executor(cfg, proj)

    proj_out = ryu.handle_slash_command("/project")
    assert "Subprojects" in proj_out
    assert "web" in proj_out
    assert "lint" in proj_out

    sec = ryu._build_project_commands_section()
    assert "## Project Commands" in sec
    assert "## Subprojects" in sec
    assert "**web**" in sec
    assert 'target="<name>"' in sec
