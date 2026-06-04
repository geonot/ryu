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
        self.calls.append(
            {"messages": messages, "system": system, "tools_override": tools_override}
        )
        if self.responses:
            return self.responses.pop(0)
        return {"content": [{"type": "text", "text": "done"}], "stop_reason": "end_turn"}

    @property
    def backend_name(self) -> str:
        return "fake"


@pytest.fixture
def fake_backend() -> FakeBackend:
    return FakeBackend()


@pytest.fixture
def base_config() -> Config:
    """A minimal in-memory Config that does not touch the user's home dir."""
    cfg = Config()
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
