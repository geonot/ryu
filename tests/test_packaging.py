"""Regression tests for setuptools package discovery.

Why this file exists
--------------------
``pyproject.toml`` used to enumerate packages by hand::

    [tool.setuptools]
    packages = ["ryu_ai", "ryu_ai.freebie"]

``ryu_ai.dialects`` was not on that list, and ``backends.py`` imports it at
module load (``from .dialects.anthropic import AnthropicDialect``). So every
wheel and sdist built without a pre-existing ``ryu_ai.egg-info/SOURCES.txt``
shipped *without* the dialects package and raised ImportError on first use.

Nobody noticed, because a working-tree ``pip install -e .`` ships the files
anyway: the gitignored, stale ``SOURCES.txt`` lists ``ryu_ai/dialects/*.py``
as manifest data, so they land in the wheel as package *data* rather than as
a declared package. The bug only surfaced in a clean build, where the build
backend also emitted the warning that started this investigation::

    Package 'ryu_ai.templates' is absent from the `packages` configuration.

The lesson is that the package list must not be hand-maintained: a new
subpackage is invisible to it. These tests pin discovery instead.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover - py310 fallback
    tomllib = pytest.importorskip("tomli")

setuptools = pytest.importorskip("setuptools")


def _setuptools_cfg() -> dict:
    with (REPO / "pyproject.toml").open("rb") as fh:
        return tomllib.load(fh).get("tool", {}).get("setuptools", {})


def _include_patterns() -> list[str]:
    return _setuptools_cfg().get("packages", {}).get("find", {}).get("include", [])


def _discovered() -> list[str]:
    cfg = _setuptools_cfg()
    find = cfg.get("packages", {}).get("find", {})
    return setuptools.find_namespace_packages(
        where=str(REPO),
        include=find.get("include", []),
        exclude=find.get("exclude", []),
    )


def test_packages_use_discovery_not_a_hand_written_list() -> None:
    """An explicit `packages = [...]` is the bug; it goes stale silently."""
    packages = _setuptools_cfg().get("packages")
    assert not isinstance(packages, list), (
        "[tool.setuptools] must not hand-list `packages` -- use "
        "[tool.setuptools.packages.find] so new subpackages are picked up "
        "automatically. See the module docstring for what a stale list cost us."
    )
    assert _include_patterns(), "[tool.setuptools.packages.find] include must be set explicitly"


def test_dialects_package_is_discovered() -> None:
    """The concrete regression: dialects is imported at load time by backends.py."""
    assert "ryu_ai.dialects" in _discovered()


def test_every_code_subpackage_is_discovered() -> None:
    """Guards the general case: any ryu_ai/* dir holding .py code must ship.

    This is the assertion that would have failed the moment `dialects/` was
    added, whatever the include pattern happened to be.
    """
    discovered = set(_discovered())
    for pkg_dir in sorted((REPO / "ryu_ai").iterdir()):
        if not pkg_dir.is_dir() or not any(pkg_dir.glob("*.py")):
            continue
        pkg = f"ryu_ai.{pkg_dir.name}"
        assert pkg in discovered, f"{pkg} contains modules but is not discovered for packaging"


def test_templates_is_discovered_as_a_namespace_package() -> None:
    """templates/ holds no .py files; without namespace discovery it warns.

    The BuildBackendWarning that motivated this work is emitted for data-only
    directories that Python would still treat as importable.
    """
    cfg = _setuptools_cfg()
    find = cfg.get("packages", {}).get("find", {})
    assert find.get("namespaces") is True, (
        "namespaces = true is required so data-only dirs like ryu_ai/templates "
        "count as declared packages (otherwise: BuildBackendWarning)"
    )
    assert "ryu_ai.templates" in _discovered()


def test_template_data_files_are_declared() -> None:
    """Discovering the package is not enough -- the .txt prompts must be packaged."""
    data = _setuptools_cfg().get("package-data", {}).get("ryu_ai", [])
    joined = " ".join(data)
    assert "templates/*.txt" in joined, "system/planner prompts must ship as package data"

    templates = sorted((REPO / "ryu_ai" / "templates").glob("*.txt"))
    assert templates, "ryu_ai/templates should contain the built-in prompts"
