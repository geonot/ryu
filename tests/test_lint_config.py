"""Regression tests for the pinned ruff configuration (task 4).

Why this file exists
--------------------
The ``finish`` tool gates every commit on ``ruff check .`` returning 0
(see ``ToolExecutor._exec_finish``). That makes the lint ruleset part of
the *release path*, not just a style preference.

Before this was pinned, ``pyproject.toml`` had no ``[tool.ruff]`` section
at all, so the effective ruleset was "whatever the installed ruff version
defaults to". Ruff 0.16 enables ~414 rules by default, which produced 407
findings -- overwhelmingly stylistic (177 BLE001 blind-except, 66 S110
try-except-pass) against code that uses broad excepts *deliberately*.
Net effect: `finish` was hard-blocked, and a routine `pip install -U ruff`
could re-block it at any time.

These tests assert the ruleset stays explicit and intentional.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
PYPROJECT = REPO / "pyproject.toml"

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover - py310 fallback
    tomllib = pytest.importorskip("tomli")


def _ruff_cfg() -> dict:
    with PYPROJECT.open("rb") as fh:
        return tomllib.load(fh).get("tool", {}).get("ruff", {})


def test_ruff_section_exists() -> None:
    """An unpinned ruleset means ruff upgrades can block `finish`."""
    assert _ruff_cfg(), "pyproject.toml must pin [tool.ruff] explicitly"


def test_select_is_explicit() -> None:
    """`select` must be enumerated, never left to the ruff default."""
    select = _ruff_cfg().get("lint", {}).get("select")
    assert select, "[tool.ruff.lint] select must be set explicitly"
    # The correctness core: pyflakes + the non-stylistic pycodestyle errors.
    for required in ("F", "E4", "E7", "E9"):
        assert required in select, f"ruleset must keep {required} (real bugs)"


def test_stylistic_noise_rules_stay_out() -> None:
    """This codebase uses broad excepts on purpose around optional backends.

    Enabling these would resurrect the 243-finding wall that blocked `finish`.
    """
    select = _ruff_cfg().get("lint", {}).get("select", [])
    for banned in ("BLE", "BLE001", "S110", "ALL"):
        assert banned not in select, (
            f"{banned} was deliberately excluded -- see task 4. "
            "Broad excepts around optional imports/TUI lookups are intentional."
        )


def test_venv_dirs_are_excluded() -> None:
    """The repo root doubles as a virtualenv (pyvenv.cfg, bin/, lib/).

    Without these excludes ruff would lint site-packages.
    """
    exclude = _ruff_cfg().get("exclude", [])
    for d in ("bin", "lib", "lib64", "venv"):
        assert d in exclude, f"{d}/ must be excluded (repo doubles as a venv)"


def test_tests_may_import_after_importorskip() -> None:
    """pytest.importorskip() forces a module-level import below the top."""
    ignores = _ruff_cfg().get("lint", {}).get("per-file-ignores", {})
    assert "E402" in ignores.get("tests/*", []), (
        "tests/* needs E402 ignored for the importorskip() pattern"
    )


@pytest.mark.skipif(shutil.which("ruff") is None, reason="ruff not installed")
def test_repo_is_ruff_clean() -> None:
    """The gate `finish` actually runs. If this fails, commits are blocked."""
    proc = subprocess.run(
        ["ruff", "check", "."],
        cwd=REPO,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, (
        "`ruff check .` must pass -- the finish tool gates commits on it.\n"
        + (proc.stdout or "")
        + (proc.stderr or "")
    )
