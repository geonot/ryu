"""Tool set selection: membership, resolution, config wiring, TUI defaults."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ryu_ai import toolsets
from ryu_ai.config import Config

TOOLS = json.loads((Path(__file__).parent.parent / "ryu_ai" / "tools.json").read_text())
ALL_NAMES = {t["name"] for t in TOOLS}


def _names(sel):
    return {t["name"] for t in sel}


def test_groups_cover_every_tool_exactly_once():
    """Complete, disjoint cover: a new tool cannot be silently left ungrouped,
    and no tool can be claimed by two groups."""
    seen: dict[str, str] = {}
    for group, members in toolsets.GROUPS.items():
        for tool in members:
            assert tool not in seen, f"{tool} in both {seen[tool]} and {group}"
            seen[tool] = group
    assert set(seen) == ALL_NAMES, f"ungrouped: {ALL_NAMES - set(seen)}; unknown: {set(seen) - ALL_NAMES}"


def test_every_group_has_a_description():
    assert set(toolsets.GROUPS) == set(toolsets.GROUP_DESCRIPTIONS)


@pytest.mark.parametrize(
    "ref,expected",
    [
        ("+edit", "edit"),
        ("group:edit", "edit"),
        ("GROUP:Edit", "edit"),
        ("+task-s", "task_s"),
        ("bash", None),
        ("", None),
    ],
)
def test_parse_group_ref(ref, expected):
    assert toolsets.parse_group_ref(ref) == expected


def test_group_prefix_is_yaml_safe():
    """`@` is a YAML reserved indicator and `&` parses as an anchor (silently
    yielding None). The prefix must survive unquoted in flow AND block style."""
    import yaml

    ref = f"{toolsets.GROUP_PREFIX}edit"
    assert yaml.safe_load(f"x: [{ref}, bash]")["x"] == [ref, "bash"]
    assert yaml.safe_load(f"x:\n  - {ref}\n  - bash")["x"] == [ref, "bash"]


def test_expand_unpacks_groups_and_passes_through_tools():
    out = toolsets.expand(["+edit", "bash"])
    assert out == toolsets.GROUPS["edit"] | {"bash"}


def test_expand_reports_unknown_group_and_does_not_leak_it_as_a_tool():
    """A typo'd group must not become a phantom tool name — that error would
    blame tools.json instead of the set definition."""
    warns: list[str] = []
    out = toolsets.expand(["+edti", "bash"], warns)
    assert out == {"bash"}
    assert warns and "unknown group" in warns[0]
    assert "+edit" in warns[0]


def test_group_expansion_is_flat():
    """Groups contain tools only — no nesting, so expansion is single-pass."""
    for group, members in toolsets.GROUPS.items():
        for tool in members:
            assert toolsets.parse_group_ref(tool) is None, f"{group} nests {tool}"


def test_set_can_mix_groups_and_individual_tools():
    sel, warns = toolsets.resolve("m", TOOLS, {"m": ["+project", "bash", "memory"]})
    assert _names(sel) == toolsets.GROUPS["project"] | {"bash", "memory"}
    assert not warns


def test_remove_accepts_a_group():
    """`coding but no version control` should be one line."""
    custom = {"m": {"extends": "coding", "remove": ["+vcs"]}}
    sel, _ = toolsets.resolve("m", TOOLS, custom)
    assert not (_names(sel) & toolsets.GROUPS["vcs"])
    assert "multi_file_edit" in _names(sel)


def test_add_accepts_a_group():
    custom = {"m": {"extends": "min", "add": ["+drives"]}}
    sel, _ = toolsets.resolve("m", TOOLS, custom)
    assert toolsets.GROUPS["drives"] <= _names(sel)


def test_builtin_sets_are_authored_with_groups():
    """The built-ins should dogfood the primitive, not bypass it."""
    for spec in (toolsets.MINIMAL, toolsets.CODING, toolsets.ORCHESTRATOR):
        assert any(toolsets.parse_group_ref(e) for e in spec)


def test_capabilities_reflect_unpacked_tools_only():
    """The contract: a set's capability profile is its individual tools'.
    Adding +edit must add exactly the write capabilities of its members."""
    from ryu_ai.permissions import capability_of

    base, _ = toolsets.resolve("b", TOOLS, {"b": ["+inspect"]})
    with_edit, _ = toolsets.resolve("e", TOOLS, {"e": ["+inspect", "+edit"]})
    caps = lambda sel: {capability_of(t["name"]) for t in sel}  # noqa: E731
    assert "write" not in caps(base)
    assert "write" in caps(with_edit)
    assert caps(with_edit) - caps(base) <= {capability_of(n) for n in toolsets.GROUPS["edit"]}


def test_group_reference_in_a_set_never_survives_resolution():
    """No group token may leak into the tool list handed to the model."""
    for name in toolsets.known_sets():
        sel, _ = toolsets.resolve(name, TOOLS)
        for t in sel:
            assert toolsets.parse_group_ref(t["name"]) is None


def test_every_builtin_set_references_real_tools():
    """A set naming a tool that does not exist is a typo that must not ship."""
    for name in ("min", "coding", "orchestrator"):
        members = toolsets._resolve_named(name, ALL_NAMES, {})
        assert members <= ALL_NAMES, f"{name} references unknown: {members - ALL_NAMES}"


def test_base_is_shell_plus_file_reads_and_writes():
    """The base toolchain is exactly: shell, multifile/overview reads, edit,
    and finish so work can be committed. It must NOT carry search, context
    control, or project tools."""
    members = toolsets.expand(toolsets.BASE)
    assert {"bash", "multi_file_read", "file_overview", "multi_file_edit", "finish"} <= members
    assert "search_files" not in members
    assert "clear_context" not in members
    assert "build" not in members


def test_base_is_a_proper_subset_of_min():
    """The ladder now starts one rung lower: base ⊂ min. base drops search and
    clear_context from min's measured-by-breadth core."""
    b = toolsets.expand(toolsets.BASE)
    m = toolsets.expand(toolsets.MINIMAL)
    assert b < m
    assert m - b == {"search_files", "clear_context"}


def test_sets_are_ordered_by_capability():
    assert toolsets.expand(toolsets.MINIMAL) < toolsets.expand(toolsets.CODING)
    orch = toolsets.expand(toolsets.ORCHESTRATOR)
    assert "multi_file_edit" not in orch
    assert "agent_dispatch" in orch


def test_minimal_is_selected_by_session_breadth_not_call_volume():
    """`finish` must be in; the audit's core finding is that call-volume
    ranking is the wrong selector."""
    members = toolsets.expand(toolsets.MINIMAL)
    assert "finish" in members
    assert "file_overview" in members
    assert {"bash", "multi_file_read", "multi_file_edit"} <= members


def test_minimal_is_actually_small():
    assert len(toolsets.expand(toolsets.MINIMAL)) <= 10


def test_kit_is_min_plus_the_tools_that_finish_work():
    """kit = base/extended-min + search, memory, task tracking, sequence.
    It must NOT drag in build/run/test/lint (bypassed via bash per audit),
    agents, drives, or fleet orchestration."""
    members = toolsets.expand(toolsets.KIT)
    assert toolsets.expand(toolsets.MINIMAL) <= members
    for n in ("search_files", "memory", "sequence", "task_create", "task_list",
              "task_get", "task_update", "task_complete", "finish"):
        assert n in members, f"kit is missing {n}"
    # project commands + orchestration must stay out of a lean kit.
    assert not ({"build", "test", "agent_create", "drive_start", "projects", "orchestrate"} & members)


def test_kit_slots_between_min_and_coding():
    """kit ⊂ coding is what makes it a real rung, not an off-ladder oddity."""
    k = toolsets.expand(toolsets.KIT)
    c = toolsets.expand(toolsets.CODING)
    m = toolsets.expand(toolsets.MINIMAL)
    assert m < k < c
    assert k - m == {"memory", "memory_list", "memory_get", "sequence",
                     "task_create", "task_list", "task_get", "task_update", "task_complete"}


LADDER = ["base", "min", "kit", "coding", "standard", "meta", "complete", "max"]


def test_sets_form_a_strict_ladder():
    """min ⊂ coding ⊂ standard ⊂ meta ⊂ complete ⊂ max — moving up a rung only
    ever ADDS tools, so 'a bigger set' is never a downgrade."""
    prev = None
    for name in LADDER:
        cur = _names(toolsets.resolve(name, TOOLS)[0])
        if prev is not None:
            assert prev <= cur, f"{name} drops tools present in the rung below: {prev - cur}"
        prev = cur


def test_orchestration_tools_are_excluded_from_coding_and_below():
    """Drive, fleet, and workflow tools stay out of single-agent sets; subagents ship from coding up."""
    agents = toolsets.GROUPS["agents"]
    orch_tools = toolsets.GROUPS["drives"] | toolsets.GROUPS["projects"] | toolsets.GROUPS["workflows"]
    for name in ["base", "min", "kit", "coding", "standard", "meta"]:
        members = _names(toolsets.resolve(name, TOOLS)[0])
        assert not (orch_tools & members), f"{name} exposes orchestration tools: {orch_tools & members}"
    for name in ["base", "min", "kit"]:
        assert not (agents & _names(toolsets.resolve(name, TOOLS)[0]))
    for name in ["coding", "standard", "meta"]:
        assert agents <= _names(toolsets.resolve(name, TOOLS)[0]), f"{name} cannot delegate to subagents"
    orch_tools |= agents
    for name in ["orchestrator", "complete", "max"]:
        members = _names(toolsets.resolve(name, TOOLS)[0])
        assert orch_tools <= members, f"{name} is missing orchestration tools: {orch_tools - members}"


def test_finish_is_available_everywhere_in_ladder():
    """Every actionable rung on the ladder keeps `finish` so work can be committed."""
    for name in LADDER:
        assert "finish" in _names(toolsets.resolve(name, TOOLS)[0]), name


def test_complete_is_curated_not_max():
    """A preset identical to `max` would not justify existing."""
    complete = _names(toolsets.resolve("complete", TOOLS)[0])
    assert complete < ALL_NAMES
    assert "get_user_input" not in complete


def test_every_set_is_meaningfully_smaller_than_max():
    """Guards against the 'preset indistinguishable from max' failure — an
    earlier orchestrator draft was 46/48 and saved 3%. complete is exempt:
    being near-max curated is its entire purpose."""
    for name in toolsets.known_sets():
        if name in ("max", "complete"):
            continue
        n, saved = toolsets.size_of(name, TOOLS)
        assert saved >= 15, f"{name} saves only {saved}% — it does not earn its existence"


@pytest.mark.parametrize(
    "alias,expected",
    [
        ("minimal", "min"),
        ("core", "min"),
        ("MIN", "min"),
        ("all", "max"),
        ("full", "max"),
        ("read-only", "readonly"),
        ("default", "coding"),
        ("leader", "orchestrator"),
        ("std", "standard"),
        ("ryu", "meta"),
        ("harness", "meta"),
    ],
)
def test_aliases_resolve(alias, expected):
    assert toolsets.canonical(alias) == expected


def test_max_returns_everything():
    sel, warns = toolsets.resolve("max", TOOLS)
    assert _names(sel) == ALL_NAMES
    assert not warns


def test_readonly_is_derived_from_permission_capabilities():
    """Not a hardcoded list — it must track TOOL_CAPABILITIES."""
    from ryu_ai.permissions import TOOL_CAPABILITIES

    sel, _ = toolsets.resolve("readonly", TOOLS)
    for name in _names(sel):
        if name == "str_replace_based_edit_tool":
            continue
        assert TOOL_CAPABILITIES.get(name) == "read", name
    assert "multi_file_edit" not in _names(sel)


def test_readonly_never_gets_a_shell():
    """`bash` is capability `exec`; injecting it via FLOOR would make the
    read-only set a lie."""
    sel, _ = toolsets.resolve("readonly", TOOLS)
    assert "bash" not in _names(sel)


def test_bash_survives_every_actionable_set():
    """FLOOR guarantee: any set meant to *do* work keeps an escape hatch."""
    for name in toolsets.known_sets():
        if name in toolsets.NO_FLOOR:
            continue
        sel, _ = toolsets.resolve(name, TOOLS)
        assert "bash" in _names(sel), f"{name} filtered out bash"


def test_floor_cannot_mask_an_empty_custom_set():
    """A set of pure typos must fall back loudly, not resolve to just bash."""
    sel, warns = toolsets.resolve("t", TOOLS, {"t": ["nope", "alsonope"]})
    assert _names(sel) == ALL_NAMES
    assert any("zero tools" in w for w in warns)


def test_unknown_set_falls_back_to_full_registry_loudly():
    sel, warns = toolsets.resolve("nonsense", TOOLS)
    assert _names(sel) == ALL_NAMES
    assert warns and "unknown tool_set" in warns[0]


def test_never_returns_empty_toolset():
    sel, warns = toolsets.resolve("empty", TOOLS, {"empty": []})
    assert _names(sel) == ALL_NAMES
    assert any("zero tools" in w for w in warns)


def test_set_referencing_removed_tool_warns_but_works():
    sel, warns = toolsets.resolve("t", TOOLS, {"t": ["bash", "ghost_tool"]})
    assert _names(sel) == {"bash"}
    assert any("ghost_tool" in w for w in warns)


def test_plugin_tools_are_always_protected():
    tools = TOOLS + [{"name": "my_plugin", "description": "x", "input_schema": {}}]
    sel, _ = toolsets.resolve("min", tools, protected={"my_plugin"})
    assert "my_plugin" in _names(sel)


def test_custom_set_as_list():
    sel, _ = toolsets.resolve("tiny", TOOLS, {"tiny": ["bash", "multi_file_read"]})
    assert _names(sel) == {"bash", "multi_file_read"}


def test_custom_set_extends_add_remove():
    custom = {"mine": {"extends": "min", "add": ["drive_start"], "remove": ["search_files"]}}  # noqa: E501
    sel, _ = toolsets.resolve("mine", TOOLS, custom)
    names = _names(sel)
    assert "drive_start" in names
    assert "search_files" not in names
    assert "bash" in names


def test_custom_set_cycle_does_not_hang():
    custom = {"a": {"extends": "b"}, "b": {"extends": "a", "add": ["bash"]}}
    sel, _ = toolsets.resolve("a", TOOLS, custom)
    assert "bash" in _names(sel)


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def test_config_defaults_to_coding(tmp_path, monkeypatch):
    _write(tmp_path / "home" / ".ryu" / "config.yml", "log_level: ERROR\n")
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "home")
    cfg = Config.load(project_config_path=tmp_path / "absent.yml")
    assert cfg.tool_set == "coding"
    names = {t["name"] for t in cfg.tools}
    assert names == toolsets.expand(toolsets.CODING)
    assert len(cfg.all_tools) == len(TOOLS)
    assert not ({"drive_start", "projects", "orchestrate"} & names)
    assert "agent_create" in names


def test_config_applies_tool_set_from_yaml(tmp_path, monkeypatch):
    _write(tmp_path / "home" / ".ryu" / "config.yml", "tool_set: min\nlog_level: ERROR\n")
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "home")
    cfg = Config.load(project_config_path=tmp_path / "absent.yml")
    assert len(cfg.tools) == len(toolsets.expand(toolsets.MINIMAL))
    assert len(cfg.all_tools) == len(TOOLS)


def test_switching_sets_is_reversible(tmp_path, monkeypatch):
    _write(tmp_path / "home" / ".ryu" / "config.yml", "tool_set: min\nlog_level: ERROR\n")
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "home")
    cfg = Config.load(project_config_path=tmp_path / "absent.yml")
    cfg.apply_tool_set("max")
    assert len(cfg.tools) == len(TOOLS)
    cfg.apply_tool_set("min")
    assert len(cfg.tools) == len(toolsets.expand(toolsets.MINIMAL))


def test_custom_tool_sets_from_yaml(tmp_path, monkeypatch):
    _write(
        tmp_path / "home" / ".ryu" / "config.yml",
        "tool_set: tiny\nlog_level: ERROR\ntool_sets:\n  tiny: [bash, memory]\n",
    )
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "home")
    cfg = Config.load(project_config_path=tmp_path / "absent.yml")
    assert {t["name"] for t in cfg.tools} == {"bash", "memory"}


def test_is_field_default_distinguishes_set_from_unset():
    cfg = Config()
    assert cfg.is_field_default("model")
    cfg.model = "something-else"
    assert not cfg.is_field_default("model")


def test_free_and_local_packages_ship_a_small_tool_set():
    """Picking a cheap/uncached model must pick a small surface automatically —
    these models are billed per turn for schema and degrade on a 48-way choice."""
    from ryu_ai.config import DEFAULT_PACKAGES

    assert DEFAULT_PACKAGES["free"].get("tool_set") == "min"
    # Per-turn-billed endpoints pair a competent tool-caller with `coding`
    # rather than the full surface: schema is paid for on every turn.
    assert DEFAULT_PACKAGES["venice"].get("tool_set") == "coding"


def test_frontier_packages_do_not_pin_a_tool_set():
    """Cached frontier backends should keep the full surface unless asked."""
    from ryu_ai.config import DEFAULT_PACKAGES

    for name in ("fable", "opus", "claude-code"):
        assert DEFAULT_PACKAGES[name].get("tool_set") is None, name


def test_sonnet_package_wires_the_base_tool_chain():
    """The active default model paired with the minimum working surface."""
    from ryu_ai.config import DEFAULT_PACKAGES

    pkg = DEFAULT_PACKAGES["sonnet"]
    assert pkg["model"] == "claude-sonnet-4-6"
    assert pkg["backend"] == "anthropic"
    assert pkg.get("tool_set") == "base"


def test_venice_package_pairs_the_provider_with_a_coding_surface():
    """Venice is a per-turn-billed compat provider, so it follows the
    kimi/glm/deepseek pattern: a competent tool-caller paired with `coding`,
    not the full 48-tool surface."""
    from ryu_ai.config import DEFAULT_PACKAGES

    pkg = DEFAULT_PACKAGES["venice"]
    # Venice is an endpoint now, not a provider under `compat`.
    assert pkg["backend"] == "venice"
    assert "provider" not in pkg
    assert pkg["model"] == "deepseek-v4-1-flash-1017"
    assert pkg.get("tool_set") == "coding"


def test_venice_is_the_shipped_default_package():
    """`venice` (deepseek-v4-1-flash-1017) loads on every Ryu() unless overridden."""
    from ryu_ai.config import DEFAULT_PACKAGES, Config

    assert Config().default_package == "venice"
    assert DEFAULT_PACKAGES["venice"]["model"] == "deepseek-v4-1-flash-1017"


def test_default_package_applies_on_construction(tmp_path, monkeypatch):
    """A bare config must land on the venice package, not just hold its name.

    Guards the wiring that makes `default_package` an actual default: Ryu()
    applies the named package (backend/provider/model/tool_set), rather than
    merely recording it for `/packages` to print.
    """
    import textwrap

    from ryu_ai.core import Ryu

    home = tmp_path / "home"
    (home / ".ryu").mkdir(parents=True)
    (home / ".ryu" / "config.yml").write_text(
        textwrap.dedent(
            """
            log_level: ERROR
            compat_api_keys:
              venice: VENICE_ADMIN_KEY_test
            """
        )
    )
    monkeypatch.setattr(Path, "home", lambda: home)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("VENICE_API_KEY", "VENICE_ADMIN_KEY_test")

    ryu = Ryu(allow_user_input=False)
    assert ryu.active_package == "venice"
    assert ryu.api.backend_name == "venice"
    assert ryu.api.profile.name == "venice"
    assert ryu.config.model == "deepseek-v4-1-flash-1017"
    assert ryu.config.tool_set == "coding"


def test_deepseek_flash_package_wires_kit():
    """deepseek-v4-flash on openrouter: non-frontier, per-turn-billed — the case
    where base alone is too thin to finish work but a full surface wastes tokens.
    kit is the bank-for-buck middle rung."""
    from ryu_ai.config import DEFAULT_PACKAGES

    pkg = DEFAULT_PACKAGES["deepseek-flash"]
    assert pkg["model"] == "deepseek/deepseek-v4-flash-0731"
    assert pkg["backend"] == "openrouter"
    assert pkg.get("tool_set") == "kit"


def test_package_tool_set_round_trips_through_from_dict():
    from ryu_ai.config import Package

    pkg = Package.from_dict("p", {"backend": "openrouter", "tool_set": "min"})
    assert pkg.tool_set == "min"
    assert "tool_set=min" in pkg.summary()


def test_applying_a_package_switches_the_tool_set():
    """The wiring that makes `/package free` also mean `/toolset min`."""
    from ryu_ai.config import Package
    from ryu_ai.core import Ryu

    ryu = Ryu(allow_user_input=False)
    out = ryu._apply_package(Package(name="tiny", tool_set="min"))
    assert "tool_set" in out
    assert len(ryu.config.tools) == len(toolsets.expand(toolsets.MINIMAL))
    ryu._apply_package(Package(name="big", tool_set="complete"))
    assert len(ryu.config.tools) > len(toolsets.expand(toolsets.MINIMAL))
    assert ryu.tool_executor._get_tool_def("agent_dispatch") is not None


def test_applying_a_compat_package_actually_switches_the_upstream(tmp_path, monkeypatch):
    """`/package <compat-vendor>` must move the live client to that upstream.

    Regression: ``_apply_package`` only honoured ``pkg.provider`` for the
    Bedrock backend, so activating ``venice``/``glm``/``deepseek`` from an
    existing ``compat`` session printed "applied" while leaving the built
    client pointed at the *previous* provider's base URL — the model ID was
    then sent to the wrong vendor.
    """
    import textwrap

    from ryu_ai.config import Package
    from ryu_ai.core import Ryu

    home = tmp_path / "home"
    (home / ".ryu").mkdir(parents=True)
    (home / ".ryu" / "config.yml").write_text(
        textwrap.dedent(
            """
            backend: compat
            model: kimi-k2-thinking
            provider: moonshot
            default_package: ""
            compat_api_keys:
              moonshot: mk-test
              venice: VENICE_ADMIN_KEY_test
            """
        )
    )
    monkeypatch.setattr(Path, "home", lambda: home)
    monkeypatch.setenv("VENICE_API_KEY", "VENICE_ADMIN_KEY_test")

    monkeypatch.chdir(tmp_path)
    ryu = Ryu(allow_user_input=False)
    # A legacy `compat` + provider spelling still resolves to a live endpoint.
    assert ryu.api.backend_name == "moonshot"

    out = ryu._apply_package(Package(name="venice", backend="venice", model="deepseek-v4-1-flash-1017"))
    assert ryu.config.backend == "venice", out
    # The live client must be rebuilt, not merely the config label.
    assert ryu.api.backend_name == "venice", out
    assert "api.venice.ai" in ryu.api.profile.base_url


def test_readme_group_sizes_match_code():
    """Hand-written counts in README have drifted twice. Pin them."""
    import re

    md = (Path(__file__).parent.parent / "README.md").read_text()
    rows = re.findall(r"\| `\+(\w+)`\s*\|\s*(\d+) \|", md)
    assert rows, "group table not found in README"
    for group, count in rows:
        assert group in toolsets.GROUPS, f"README documents unknown group +{group}"
        assert len(toolsets.GROUPS[group]) == int(count), (
            f"+{group}: README says {count}, code has {len(toolsets.GROUPS[group])}"
        )
    assert {g for g, _ in rows} == set(toolsets.GROUPS), "README group table incomplete"


def test_readme_set_sizes_match_code():
    import re

    md = (Path(__file__).parent.parent / "README.md").read_text()
    rows = re.findall(
        r"\| `(base|min|kit|coding|standard|orchestrator|meta|complete|readonly|max)`"
        r"\s*\|\s*(\d+) \|",
        md,
    )
    assert {r[0] for r in rows} == set(toolsets._STATIC_SETS), "README set table must document every built-in set"
    for name, count in rows:
        actual, _ = toolsets.size_of(name, TOOLS)
        assert actual == int(count), f"{name}: README says {count}, code has {actual}"


def test_tui_default_model_is_opus():
    import tui as tui_mod

    assert tui_mod.RyuTUI.TUI_DEFAULT_MODEL == "opus"


def test_tui_default_applies_only_to_untouched_config():
    """An explicit model in config.yml must beat the TUI's preset."""
    import tui as tui_mod

    app = object.__new__(tui_mod.RyuTUI)
    app._tui_settings = {}

    fresh = Config()
    tui_mod.RyuTUI._apply_tui_config_defaults(app, fresh)
    assert fresh.model == "opus"

    explicit = Config()
    explicit.model = "glm-4.6"
    tui_mod.RyuTUI._apply_tui_config_defaults(app, explicit)
    assert explicit.model == "glm-4.6"


def test_tui_settings_model_beats_tui_default():
    import tui as tui_mod

    app = object.__new__(tui_mod.RyuTUI)
    app._tui_settings = {"model": "sonnet"}
    cfg = Config()
    tui_mod.RyuTUI._apply_tui_config_defaults(app, cfg)
    assert cfg.model == "sonnet"


def test_tui_settings_toolset_is_applied():
    import tui as tui_mod

    app = object.__new__(tui_mod.RyuTUI)
    app._tui_settings = {"tool_set": "min"}
    cfg = Config()
    cfg.tools = list(TOOLS)
    tui_mod.RyuTUI._apply_tui_config_defaults(app, cfg)
    assert len(cfg.tools) == len(toolsets.expand(toolsets.MINIMAL))


def test_every_toolset_choice_in_settings_is_resolvable():
    """Guards the picker against drifting from the registry."""
    import tui as tui_mod

    for key in tui_mod._TOOLSET_CHOICES:
        if not key:
            continue
        assert toolsets._resolve_named(key, ALL_NAMES, {}) is not None, key


def test_cli_exposes_tool_set_flag():
    """Part 3 of the tool-selection program (schema economics) needs the tool
    surface settable per RUN, so bench/harness_ab.py can A/B `min` vs `max`
    with the model pinned. Config-only, the experiment cannot be an arm.

    Driven through the real CLI so a renamed dest or a dropped wiring fails
    here, not three hours into a benchmark run.
    """
    import subprocess
    import sys

    out = subprocess.run(
        [sys.executable, "-m", "ryu_ai.core", "--help"],
        capture_output=True,
        text=True,
        timeout=60,
    ).stdout
    assert "--tool-set" in out, "ryu-cli must expose --tool-set for A/B arms"


def test_tool_set_actually_shrinks_the_surface():
    """The flag must FILTER, not just parse. min is the arm that matters."""
    cfg = Config.load()
    cfg.apply_tool_set("max")
    full = len(cfg.tools)
    assert not cfg.apply_tool_set("min")
    assert len(cfg.tools) == len(toolsets.expand(toolsets.MINIMAL)) < full
    cfg.apply_tool_set("max")
    assert len(cfg.tools) == full


def test_second_project_gets_default_package_not_front_end_default(tmp_path, monkeypatch):
    """A project opened AFTER boot must resolve the shipped default package.

    ``default_package`` was applied inside ``Ryu.__init__`` only, so the boot
    project was correct while every later-opened project kept its raw,
    untouched model — and the TUI's ``opus`` preset then won, because it is
    applied to any model still holding the dataclass default. The wire carried
    ``venice:opus``: an Anthropic alias on a Venice backend.
    """
    import tui as tui_mod
    from ryu_ai.workspace import WorkspaceRegistry

    home = tmp_path / "home"
    (home / ".ryu").mkdir(parents=True)
    (home / ".ryu" / "config.yml").write_text(
        "log_level: ERROR\ncompat_api_keys:\n  venice: VENICE_ADMIN_KEY_test\n"
    )
    monkeypatch.setattr(Path, "home", lambda: home)
    monkeypatch.setenv("VENICE_API_KEY", "VENICE_ADMIN_KEY_test")

    app = object.__new__(tui_mod.RyuTUI)
    app._tui_settings = {}
    registry = WorkspaceRegistry(mutator=tui_mod.RyuTUI._apply_tui_config_defaults.__get__(app))
    project = tmp_path / "late-project"
    project.mkdir()

    ctx = registry.open(project)
    assert ctx.config.backend == "venice"
    assert ctx.config.model == "deepseek-v4-1-flash-1017", ctx.config.model
    assert ctx.api.build_model_id() == "venice:deepseek-v4-1-flash-1017"
