"""Shared fixtures and fakes for the ryu test suite.

Design notes
------------
* No test may require network access, real API keys, or the optional
  ``anthropic`` SDK (which is not installed in CI).  Backends are exercised
  through their pure message-conversion helpers and a ``FakeBackend``.
* ``TaskManager`` and ``ContextManager`` operate on ``Path.cwd()`` / a
  ``Config``; tests chdir into a tmp dir so task files never pollute the repo.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pytest

from ryu_ai.backends import Backend
from ryu_ai.config import Config


class FakeBackend(Backend):
    """A scriptable backend for deterministic tool-loop / context tests.

    ``responses`` is a list of ryu-format response dicts returned in order on
    successive ``send_message`` calls.  Once exhausted, an ``end_turn`` text
    response is returned so loops always terminate.
    """

    def __init__(self, responses: list[dict[str, Any]] | None = None) -> None:
        self.responses = list(responses or [])
        self.calls: list[dict[str, Any]] = []

    def send_message(
        self,
        messages: list[dict[str, Any]],
        system: str | None = None,
        tools_override: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        self.calls.append({"messages": messages, "system": system, "tools_override": tools_override})
        if self.responses:
            return self.responses.pop(0)
        return {"content": [{"type": "text", "text": "done"}], "stop_reason": "end_turn"}

    @property
    def backend_name(self) -> str:
        return "fake"


@pytest.fixture(autouse=True)
def isolated_registry_root(tmp_path_factory, monkeypatch):
    """Keep the cross-instance registry out of the real ``~/.ryu``.

    ``InstanceRegistry.start()`` always records its project in a user-level
    index, so any test that constructs a ``RyuTUI`` would otherwise leave a
    ``/tmp/pytest-of-*`` entry behind — which then shows up as an offline row in
    the real projects pane.  Patching the root (rather than ``$HOME``) leaves
    every other ``Path.home()`` consumer untouched.
    """
    from ryu_ai import projects

    root = tmp_path_factory.mktemp("ryu-home")
    monkeypatch.setattr(projects, "_root", lambda: root)
    return root


@pytest.fixture(autouse=True)
def no_real_project_config_writes(monkeypatch):
    """Never let a test write into the real repo's ``.ryu/config.yml``.

    Settings are per project now, so ``/model`` and ``/backend`` persist into
    the *project's* config. Tests that construct a ``Ryu`` rooted at the repo
    and then call those commands were appending ``backend:`` / ``model:`` to
    ryu's own tracked config file — measured, not hypothesised: running
    ``tests/test_toolsets.py`` and ``tests/test_model_limits.py`` each dirtied
    it.

    That is not merely untidy. The injected ``backend:`` lands in ``explicit``,
    and ``__init__`` refuses to apply ``default_package`` when ``backend`` was
    explicitly configured — so one test's write broke
    ``test_default_package_applies_on_construction`` in a later file. Silent,
    order-dependent, and invisible unless you happened to check ``git status``.

    Tests that want the real writer keep it: ``tests/test_workspace.py`` imports
    ``persist_project_settings`` directly, so it holds its own reference and is
    unaffected by patching the module attribute.
    """
    from ryu_ai import workspace

    def _noop(root, changes):
        return True, "(suppressed in tests)"

    monkeypatch.setattr(workspace, "persist_project_settings", _noop)


@pytest.fixture(autouse=True)
def restore_model_aliases():
    """Snapshot and restore ``MODEL_ALIASES`` around every test.

    Constructing a ``Ryu`` is not side-effect free: ``create_backend`` for an
    openrouter config does ``MODEL_ALIASES["openrouter"] = dict(registry.aliases)``
    (backends.py:294), a whole-dict *replacement* that drops statically declared
    aliases such as ``fable``. That makes ``MODEL_ALIASES`` depend on which
    tests ran first, and ``test_fable_alias_exists_on_every_anthropic_backend``
    then fails only when something constructed a real Ryu earlier in the run —
    it passes in isolation.

    The root cause is in ``backends.py`` and is left alone deliberately: whether
    live-fetched registry aliases should be authoritative for openrouter is a
    product question, and changing a replacement into a merge would alter real
    behaviour to fix a test-order symptom. Restoring between tests keeps the
    suite order-independent without that risk. Two test modules already did this
    locally; doing it once here means a new test cannot forget.
    """
    from ryu_ai.config import MODEL_ALIASES

    saved = {k: dict(v) for k, v in MODEL_ALIASES.items()}
    try:
        yield
    finally:
        MODEL_ALIASES.clear()
        MODEL_ALIASES.update(saved)


@pytest.fixture
def fake_backend() -> FakeBackend:
    return FakeBackend()


@pytest.fixture
def base_config(tmp_path: Path) -> Config:
    """A minimal in-memory Config that does not touch the user's home dir.

    ``data_root`` is pinned explicitly. Its default is ``Path.cwd()/".ryu"``,
    which is only safe if the test has already chdir'd — and fixture setup order
    does not guarantee that. Any fixture that consumed a bare ``Config()`` could
    therefore audit into the real repo: ``tui_app`` was appending six
    ``origin=test`` entries per run to the real ``.ryu/audit.log``, including a
    512-byte NUL run. Pinning it here fixes every consumer at once.
    """
    cfg = Config()
    cfg.data_root = tmp_path / ".ryu"
    cfg.max_context_token_count = 100_000
    cfg.max_response_token_count = 8_000
    cfg.max_compaction_token_count = 4_000
    return cfg


@pytest.fixture
def chdir_tmp(tmp_path: Path):
    """Chdir into an isolated tmp dir for the duration of a test.

    TaskManager writes to ``Path.cwd()/.ryu/tasks``; isolating cwd keeps the
    real repo clean and gives each test a fresh task namespace.
    """
    prev = Path.cwd()
    os.chdir(tmp_path)
    try:
        yield tmp_path
    finally:
        os.chdir(prev)
