"""``/free refresh`` must accept the backend that ``/backend openrouter`` produces.

THE BUG THIS FILE EXISTS TO PREVENT:

    ``create_backend`` returns an ``OpenAIBackend`` for the ``openrouter``
    profile -- it never constructs ``OpenRouterBackend`` (a deprecated alias
    kept only for the token-counting tests). ``_cmd_free_refresh`` guarded on
    ``isinstance(self.api, OpenRouterBackend)``, which is therefore *always*
    False. The command printed "freebie requires the openrouter backend (switch
    with /backend openrouter)" even immediately after a successful
    ``/backend openrouter`` -- dead-ending the exact repair it recommended.

The tests below assert the guard keys off the *profile name* (``backend_name``)
and the *catalogue capability* (``registry``), not the class identity. They are
hermetic: the guard runs before any network call, so a passing guard surfaces
as the next honest error ("No OpenRouter API key found") rather than a bogus
backend mismatch.
"""

from __future__ import annotations

from ryu_ai.context import ContextManager
from ryu_ai.core import Ryu
from ryu_ai.memory import MemoryStore
from ryu_ai.sessions import SessionManager
from ryu_ai.tools import ToolExecutor

from .conftest import FakeBackend

# The string the broken guard emitted. Its absence is the whole point.
MISMATCH = "freebie requires the openrouter backend"


class _OpenRouterishBackend(FakeBackend):
    """An ``OpenAIBackend``-shaped fake for the openrouter profile.

    Deliberately *not* an ``OpenRouterBackend`` instance: this reproduces the
    real object graph ``create_backend`` produces, which is what exposed the
    class-identity bug.
    """

    def __init__(self, registry=None) -> None:
        super().__init__()
        self.registry = registry

    @property
    def backend_name(self) -> str:
        return "openrouter"


def _ryu_with_backend(base_config, backend) -> Ryu:
    r = object.__new__(Ryu)
    r.config = base_config
    r.config.tools = []
    r.allow_user_input = False
    r.api = backend
    r.session_cost = 0.0
    r.active_package = None
    r._system_prompt_cache = "SYSTEM"
    r._system_prompt_mtime = 0.0
    r.sessions = SessionManager(ContextManager(base_config, r.api))
    r.messages = []
    r._undo_history = {}
    r.system_mode = "code"
    r.tool_executor = ToolExecutor(r)
    r.memory = MemoryStore(base_config.data_root)
    r.orchestrator = None
    return r


def test_free_refresh_accepts_openrouter_backend(base_config, chdir_tmp, monkeypatch):
    """A real openrouter backend (class ``OpenAIBackend``) must pass the guard.

    With no API key configured, the guard passing surfaces as the API-key
    error -- NOT the backend-mismatch message. Before the fix this returned the
    mismatch message and never reached the key check.
    """
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    base_config.openrouter_api_key = ""
    ryu = _ryu_with_backend(base_config, _OpenRouterishBackend())

    out = ryu._cmd_free_refresh("")

    assert MISMATCH not in out
    assert "No OpenRouter API key found" in out


def test_free_refresh_rejects_a_different_backend(base_config, chdir_tmp, monkeypatch):
    """A non-openrouter backend still gets the actionable mismatch message."""
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    backend = _OpenRouterishBackend()
    type(backend).backend_name = property(lambda self: "venice")
    ryu = _ryu_with_backend(base_config, backend)

    out = ryu._cmd_free_refresh("")

    assert MISMATCH in out
    assert "/backend openrouter" in out


def test_models_catalogue_path_keys_off_registry_not_class(base_config, chdir_tmp):
    """``/model info`` uses the live catalogue when ``registry`` is present.

    Same class-identity bug: the old ``isinstance(..., OpenRouterBackend)``
    check meant a real openrouter backend took the catalogue-less fallback.
    """

    class _Reg:
        models: list = []
        aliases: dict = {}

        def search(self, _q):
            return []

    ryu = _ryu_with_backend(base_config, _OpenRouterishBackend(registry=_Reg()))
    # A catalogue is present, so this must not raise and must resolve through
    # the registry branch rather than the "no such model" fallback.
    out = ryu._cmd_model_info("openrouter/elephant-alpha")
    assert "openrouter/elephant-alpha" in out
