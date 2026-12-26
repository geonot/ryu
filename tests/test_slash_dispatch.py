"""End-to-end slash dispatch against a real (offline) ``Ryu`` instance.

test_commands.py proves the registry is internally consistent. This proves
the registry actually drives ``Ryu.handle_slash_command`` — that every
command returns a string rather than raising, and that the consolidated
namespaces route to the behaviour their old spellings had.
"""

from __future__ import annotations

import pytest

from ryu_ai import commands as cmdreg
from ryu_ai.context import ContextManager
from ryu_ai.core import Ryu
from ryu_ai.memory import MemoryStore
from ryu_ai.sessions import SessionManager
from ryu_ai.tools import ToolExecutor

from .conftest import FakeBackend


@pytest.fixture
def ryu(base_config, chdir_tmp) -> Ryu:
    """A hermetic Ryu: no config file, no network, no real backend."""
    r = object.__new__(Ryu)
    r.config = base_config
    r.config.tools = []
    r.allow_user_input = False
    r.api = FakeBackend()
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


def test_unknown_command_returns_repair_not_none(ryu):
    """An unknown slash must not silently fall through to the model as chat."""
    out = ryu.handle_slash_command("/thin")
    assert out is not None
    assert "/think" in out


def test_non_slash_returns_none(ryu):
    assert ryu.handle_slash_command("hello there") is None


@pytest.mark.parametrize(
    "line",
    [
        "/help",
        "/help free",
        "/help frontier",
        "/help all",
        "/status",
        "/context",
        "/context budget",
        "/think",
        "/think high",
        "/think off",
        "/cost",
        "/cost rate",
        "/trace",
        "/trace on",
        "/trace off",
        "/danger",
        "/backend",
        "/backends",
        "/backend list",
        "/provider list",
        "/provider moonshot",
        "/provider kimi",
        "/route",
        "/package",
        "/packages",
        "/project",
        "/memory",
        "/session",
        "/sessions",
    ],
)
def test_read_only_commands_return_text(ryu, line):
    out = ryu.handle_slash_command(line)
    assert isinstance(out, str) and out.strip(), f"{line} returned {out!r}"


def test_help_is_generated_from_registry(ryu):
    out = ryu.handle_slash_command("/help")
    for cmd in cmdreg.COMMANDS:
        assert cmd.slash in out


def test_help_no_longer_advertises_the_phantom_free_refresh_command(ryu):
    """Regression: old help documented `/free-refresh`, which never routed."""
    out = ryu.handle_slash_command("/help")
    assert "/free-refresh" not in out
    assert not cmdreg.resolve("/free-refresh").ok


def test_clear_folds_into_context_namespace(ryu):
    ryu.messages = [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]
    out = ryu.handle_slash_command("/clear")
    assert "cleared" in out.lower()
    assert ryu.messages == []


def test_context_clear_is_the_same_operation(ryu):
    ryu.messages = [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]
    out = ryu.handle_slash_command("/context clear")
    assert "cleared" in out.lower()
    assert ryu.messages == []


def test_context_evict_is_not_a_subcommand(ryu):
    out = ryu.handle_slash_command("/context evict")
    assert "evicted with strategy" not in out.lower()


def test_think_sets_reasoning_effort_and_budget(ryu):
    ryu.handle_slash_command("/think high")
    assert ryu.config.reasoning_effort == "high"
    assert ryu.config.thinking_budget_tokens > 0
    ryu.handle_slash_command("/think off")
    assert ryu.config.reasoning_effort == "off"
    assert ryu.config.thinking_budget_tokens == 0


def test_think_numeric_argument_maps_to_nearest_level(ryu):
    out = ryu.handle_slash_command("/think 9000")
    assert ryu.config.thinking_budget_tokens == 9000
    assert ryu.config.reasoning_effort == "medium"
    assert "9,000" in out


def test_think_rejects_garbage(ryu):
    out = ryu.handle_slash_command("/think sideways")
    assert "unknown level" in out.lower()
    assert ryu.config.reasoning_effort == ""


def test_free_auto_toggle_round_trips(ryu):
    assert ryu.config.free_auto_failover is False
    ryu.handle_slash_command("/free auto on")
    assert ryu.config.free_auto_failover is True
    ryu.handle_slash_command("/free auto off")
    assert ryu.config.free_auto_failover is False
    assert "off" in ryu.handle_slash_command("/free auto")


def test_freebie_alias_reaches_free_status(ryu):
    out = ryu.handle_slash_command("/freebie")
    assert isinstance(out, str) and out.strip()


def test_trace_records_are_empty_until_enabled(ryu):
    out = ryu.handle_slash_command("/trace last")
    assert "no trace records" in out.lower()


def test_trace_toggle_reports_state(ryu):
    assert "enabled" in ryu.handle_slash_command("/trace on").lower()
    assert "disabled" in ryu.handle_slash_command("/trace off").lower()


def test_trace_actually_records_backend_calls(ryu):
    """/trace must not be decorative — it has to capture real envelopes."""
    ryu.handle_slash_command("/trace on")
    ryu.api.send_message([{"role": "user", "content": []}], system="SYS")
    out = ryu.handle_slash_command("/trace last")
    assert "latency" in out.lower()
    assert "system hash" in out.lower()
    assert len(ryu._trace_buffer) == 1


def test_trace_hook_is_idempotent(ryu):
    ryu.handle_slash_command("/trace on")
    first = ryu.api.send_message
    ryu.handle_slash_command("/trace on")
    assert ryu.api.send_message is first, "hook double-wrapped the backend"


def test_trace_records_nothing_while_disabled(ryu):
    ryu.handle_slash_command("/trace on")
    ryu.handle_slash_command("/trace off")
    ryu.api.send_message([{"role": "user", "content": []}], system="SYS")
    assert len(ryu._trace_buffer) == 0


def test_trace_dump_writes_jsonl(ryu, tmp_path):
    import json as _json

    ryu.handle_slash_command("/trace on")
    ryu.api.send_message([{"role": "user", "content": []}], system="SYS")
    target = tmp_path / "trace.jsonl"
    out = ryu.handle_slash_command(f"/trace dump {target}")
    assert "1 trace record" in out
    rows = [_json.loads(x) for x in target.read_text().splitlines()]
    assert rows[0]["model"] == ryu.config.model


def test_danger_policy_round_trips(ryu):
    ryu.handle_slash_command("/danger block")
    assert ryu.config.dangerous_commands == "block"
    ryu.handle_slash_command("/danger warn")
    assert ryu.config.dangerous_commands == "warn"


def test_backends_listing_shows_credential_state(ryu):
    out = ryu.handle_slash_command("/backends")
    assert "venice" in out and "anthropic" in out
    assert "compat" not in out, "compat is not an endpoint; the five backends are"
    assert "✓" in out or "✗" in out


def test_provider_is_deprecated_but_points_at_backends(ryu):
    """/provider used to carry three unrelated meanings. It now forwards to
    /backend, so the old compat table is gone by design."""
    out = ryu.handle_slash_command("/provider list")
    assert "Backends:" in out or "backend" in out.lower()
    assert "moonshot" not in out, "the 16-row compat table was deleted"


def test_provider_alias_veniceai_resolves_to_venice():
    from ryu_ai.profiles import get_endpoint

    assert get_endpoint("veniceai").name == "venice"
    assert get_endpoint("venice-ai").name == "venice"


def test_backend_unknown_token_still_reports_unknown_backend(ryu):
    """The redirect must not swallow genuinely unknown backends."""
    out = ryu.handle_slash_command("/backend doesnotexist")
    assert "Unknown backend" in out


def test_venice_aliases_expand_and_unknown_ids_pass_through():
    from ryu_ai.profiles import get_profile

    venice = get_profile("venice")
    assert venice.resolve("glm-4.7") == "zai-org-glm-4.7"
    assert venice.resolve("coder") == "qwen3-coder-480b-a35b-instruct-turbo"
    # Venice model *traits* must survive untouched — they are server-resolved.
    assert venice.resolve("default") == "default"
    assert venice.resolve("most_uncensored") == "most_uncensored"
    assert venice.resolve("") == venice.default_model


def test_venice_aliases_do_not_clobber_shared_compat_aliases(ryu):
    """Constraint the outcome, not the mechanism (cf. global-alias pollution).

    ``OpenAIBackend.__init__`` folds profile aliases into the process-global
    ``MODEL_ALIASES[<profile>]`` with ``update()``. If Venice reused a generic
    key like ``glm`` or ``deepseek`` it would silently rewire those aliases
    for *every endpoint* once a Venice backend is constructed.
    """
    from ryu_ai.config import MODEL_ALIASES
    from ryu_ai.profiles import LEGACY_ENDPOINTS, PROFILES

    baseline = dict(MODEL_ALIASES.get("compat", {}))
    endpoints = {**LEGACY_ENDPOINTS, **PROFILES}
    others = {
        key
        for name, p in endpoints.items()
        if name != "venice"
        for key in p.aliases
    }
    collisions = set(PROFILES["venice"].aliases) & others
    assert not collisions, f"venice alias keys collide with another endpoint's: {sorted(collisions)}"
    assert baseline.get("glm") != "zai-org-glm-4.7"


def test_route_reports_bedrock_only_on_other_backends(ryu):
    out = ryu.handle_slash_command("/route")
    assert "bedrock" in out.lower()


def test_agents_without_orchestrator_degrades_gracefully(ryu):
    out = ryu.handle_slash_command("/agents")
    assert "unavailable" in out.lower()


def test_ensemble_without_prompt_shows_usage(ryu):
    out = ryu.handle_slash_command("/ensemble")
    assert "usage" in out.lower()


def test_memory_set_get_delete_round_trip(ryu):
    ryu._build_system_prompt = lambda: None
    ryu.handle_slash_command("/memory set k=v")
    assert "v" in ryu.handle_slash_command("/memory get k")
    ryu.handle_slash_command("/memory delete k")
    assert "not found" in ryu.handle_slash_command("/memory get k").lower()


def test_cost_reset_zeroes_the_counter(ryu):
    ryu.session_cost = 1.25
    out = ryu.handle_slash_command("/cost reset")
    assert "1.25" in out
    assert ryu.session_cost == 0.0


def test_fable_alias_exists_on_every_anthropic_backend():
    from ryu_ai.config import MODEL_ALIASES

    for backend in ("anthropic-aws", "claude-code", "openrouter"):
        assert "fable" in MODEL_ALIASES[backend], f"{backend} has no fable alias"


def test_fable_is_priced_above_opus():
    """Fable is Mythos-class — it must never be picked as a cheap default."""
    from ryu_ai.config import ANTHROPIC_AWS_PRICING

    fable = ANTHROPIC_AWS_PRICING["claude-fable-5"]
    opus = ANTHROPIC_AWS_PRICING["claude-opus-5"]
    assert fable["input"] > opus["input"]
    assert fable["output"] > opus["output"]


def test_fable_package_is_registered():
    from ryu_ai.config import DEFAULT_PACKAGES

    assert DEFAULT_PACKAGES["fable"]["model"] == "claude-fable-5"


def test_fable_package_stays_off_the_metered_default_path():
    """Fable is priced above Opus, so it must be an explicit choice -- never a
    silent default, and never on api_key auth without the user asking."""
    from ryu_ai.config import DEFAULT_PACKAGES

    assert DEFAULT_PACKAGES["fable"]["auth"] == "subscription"
    assert DEFAULT_PACKAGES["fable"]["model"] == "claude-fable-5"


def test_cheap_packages_are_registered():
    from ryu_ai.config import DEFAULT_PACKAGES

    for name in ("venice", "google", "openai", "free", "sonnet", "opus"):
        assert name in DEFAULT_PACKAGES, f"missing package '{name}'"


def test_model_with_a_backend_name_switches_backend_not_model(ryu):
    """`/model claude-code` names a backend. Repair it, don't store garbage.

    Previously this wrote "claude-code" into config.model and failed several
    seconds later at API-call time with an opaque provider error.
    """
    calls = []
    ryu._cmd_backend = lambda a: calls.append(a) or f"Backend switched to {a}"
    out = ryu.handle_slash_command("/model claude-code")
    assert calls == ["claude-code"]
    assert "is a backend, not a model" in out
    assert ryu.config.model != "claude-code"


def test_unrecognised_backendish_string_falls_through_as_a_raw_id(ryu):
    """Only *known* backend tokens are repaired; everything else is a model."""
    ryu.config.packages = {}
    ryu.handle_slash_command("/model fake")
    assert ryu.config.model == "fake"


def test_model_with_the_active_backend_name_explains_without_churning(ryu):
    """Naming the backend you are already on should not re-create it."""
    calls = []
    ryu._cmd_backend = lambda a: calls.append(a) or "switched"
    ryu.api = FakeBackend()
    ryu.config.packages = {}
    type(ryu.api).backend_name = property(lambda self: "claude-code")
    try:
        out = ryu.handle_slash_command("/model claude-code")
        assert calls == [], "should not switch to the backend already active"
        assert "already on" in out
    finally:
        type(ryu.api).backend_name = property(lambda self: "fake")


def test_model_with_a_package_name_activates_the_package(ryu):
    from ryu_ai.config import DEFAULT_PACKAGES, Package

    ryu.config.packages = {n: Package.from_dict(n, d) for n, d in DEFAULT_PACKAGES.items()}
    calls = []
    ryu._cmd_package = lambda a: calls.append(a) or f"Activated {a}"
    out = ryu.handle_slash_command("/model venice")
    assert calls == ["venice"]
    assert "is a package, not a model" in out


def test_model_with_a_provider_name_explains_the_two_step(ryu):
    """A legacy endpoint name is one step away now: /backend <name>.

    The old repair said "/backend compat then /provider kimi" because provider
    and backend were two namespaces for one thing. They are one thing now, so
    the repair must not resurrect the deleted two-step.
    """
    ryu.config.packages = {}
    out = ryu.handle_slash_command("/model ollama")
    assert "is an endpoint" in out
    assert "/backend ollama" in out
    assert "/provider" not in out
    assert ryu.config.model != "ollama"


def test_raw_model_ids_still_pass_through_untouched(ryu):
    """The repair must not swallow legitimate raw model identifiers."""
    ryu.config.packages = {}
    ryu.handle_slash_command("/model moonshotai/kimi-k2-thinking")
    assert ryu.config.model == "moonshotai/kimi-k2-thinking"


def test_backend_then_model_is_the_canonical_two_step(ryu):
    """The spelling the repair message recommends must actually work."""
    from ryu_ai.config import MODEL_ALIASES

    MODEL_ALIASES["fake"] = {"opus": "claude-opus-5", "fable": "claude-fable-5"}
    ryu.handle_slash_command("/model opus")
    assert ryu.config.model == "claude-opus-5"


def test_model_setting_resolves_fable_alias(ryu):
    ryu.api = FakeBackend()
    from ryu_ai.config import MODEL_ALIASES

    MODEL_ALIASES["fake"] = {"fable": "claude-fable-5"}
    out = ryu.handle_slash_command("/model fable")
    assert ryu.config.model == "claude-fable-5"
    assert "fable" in out


def test_every_endpoint_has_a_url_and_default_model():
    from ryu_ai.profiles import LEGACY_ENDPOINTS, PROFILES

    for name, p in {**LEGACY_ENDPOINTS, **PROFILES}.items():
        if name == "codex":
            assert (p.dialect, p.base_url, p.default_model, p.needs_key) == ("codex", "", "", False)
            continue
        assert p.base_url.startswith("http"), name
        assert p.default_model, name
        # needs_key is derived from env_var now, so this is the only invariant
        # that can go wrong: a keyed endpoint with no env var to read it from.
        if p.needs_key:
            assert p.env_var, f"{name} needs a key but declares no env var"


def test_legacy_aliases_point_at_real_endpoints():
    from ryu_ai.profiles import LEGACY_ALIASES, get_endpoint

    for alias, target in LEGACY_ALIASES.items():
        resolved = get_endpoint(alias)
        assert resolved is not None, f"alias '{alias}' -> unknown '{target}'"
        assert resolved.name == target


def test_local_endpoints_need_no_key():
    from ryu_ai.profiles import LEGACY_ENDPOINTS

    for name in ("ollama", "lmstudio", "vllm"):
        assert LEGACY_ENDPOINTS[name].needs_key is False


def test_resolve_model_expands_provider_alias():
    from ryu_ai.profiles import get_endpoint

    moonshot = get_endpoint("kimi")
    assert moonshot.name == "moonshot"
    assert moonshot.resolve("k2") == "kimi-k2-0905-preview"
    assert moonshot.resolve("") == moonshot.default_model
    assert moonshot.resolve("some-new-model") == "some-new-model"


def test_backend_accepts_a_legacy_provider_name():
    """`/backend venice` is now the correct spelling: the endpoint *is* the
    backend. The old redirect existed only because provider and backend were
    two namespaces for one thing."""
    from ryu_ai.backends import create_backend
    from ryu_ai.config import Config

    cfg = Config()
    cfg.backend = "claude-code"
    cfg.auth = "subscription"
    be = create_backend(cfg)
    assert be.backend_name == "anthropic"
    assert be.auth == "subscription"


def test_backend_compat_spelling_maps_to_an_endpoint():
    from ryu_ai.backends import create_backend
    from ryu_ai.config import Config

    cfg = Config()
    cfg.backend = "compat"
    cfg.provider = "venice"
    cfg.compat_api_keys = {"venice": "k"}
    assert create_backend(cfg).backend_name == "venice"
