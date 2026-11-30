"""The Backend ABC must declare what callers use through it.

core.py and setup_wizard.py read ``api.backend_name`` typed as ``Backend``. Before
task 56 only the concrete classes defined it, so a new backend that forgot it
failed at runtime on the first branch, not when the class was instantiated.
"""

from __future__ import annotations

import inspect
from typing import Any

import pytest

from ryu_ai.backends import AnthropicBackend, Backend, OpenAIBackend


def test_backend_abc_declares_backend_name() -> None:
    assert isinstance(inspect.getattr_static(Backend, "backend_name"), property)
    assert set(Backend.__abstractmethods__) == {"send_message", "backend_name"}
    assert not OpenAIBackend.__abstractmethods__
    assert not AnthropicBackend.__abstractmethods__


def test_backend_subclass_missing_backend_name_cannot_instantiate() -> None:
    class _NoName(Backend):
        def send_message(self, messages, system=None, tools_override=None) -> dict[str, Any]:
            return {}

    with pytest.raises(TypeError, match="backend_name"):
        _NoName()


def test_backend_subclass_missing_send_message_cannot_instantiate() -> None:
    class _NoSend(Backend):
        @property
        def backend_name(self) -> str:
            return "x"

    with pytest.raises(TypeError, match="send_message"):
        _NoSend()
