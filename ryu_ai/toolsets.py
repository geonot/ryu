"""Named tool sets — which slice of the tool space a model actually sees.

Ryu ships 48 tools.  Every one of them rides in the system prompt on every
turn (7,570 tiktoken tokens of JSON schema, measured — see ``tool-audit.md``),
and every one of them is a branch the model can take.  That is the right
default for a frontier model driving a self-modifying harness, and the wrong
default for a cheap 8B local model that starts hallucinating tool names once
the menu passes ~20 entries.

A **tool set** is a named subset of ``tools.json``, selected by config or by
the TUI settings pane, so the toolspace can be matched to the model.

Selection principle (this is the load-bearing design decision)
-------------------------------------------------------------
Membership in :data:`MINIMAL` is chosen by **session breadth** — the fraction
of sessions that touch a tool at least once — *not* by call volume.  The
distinction is not academic; the audit of 4,335 real calls shows the two
rankings disagree sharply:

===========================  =============  ==============
tool                         call-share     session-breadth
===========================  =============  ==============
``search_files``             5th (3.6%)     13th (29%)
``save``                     15th (0.7%)    7th  (49%)
``file_overview``            10th (1.4%)    4th  (66%)
===========================  =============  ==============

A tool used twice in every session is load-bearing; a tool used 200 times in
one atypical session is not.  Ranking by call-count would put ``search_files``
in the core and drop ``save`` — exactly backwards, since a core set without
``save`` cannot commit its own work.

Two deliberate departures from the measured data:

1. ``build``/``run``/``test`` have **zero** recorded calls, because this repo
   is pure Python with no build step.  They are kept in :data:`CODING` anyway:
   their absence is a property of *one* environment, and on a Rust or npm
   project they would be top-10.  Pruning them would be overfitting the tool
   space to the machine that happened to produce the log.
2. ``search_files`` is kept in :data:`MINIMAL` despite ranking 13th by
   breadth, because 24.9% of all ``bash`` calls are ``grep``/``rg`` — the
   model is *re-implementing a tool it already has*.  Dropping the real tool
   would ratify the bypass rather than fix it.

A tool set is NOT a security boundary
-------------------------------------
Filtering removes a tool from the schema the model is *shown*; it does not
remove the handler.  A tool omitted from the active set still executes if
something calls it anyway (a subagent, a ``sequence`` step, a replayed
transcript).  This is deliberate — the alternative is a second, parallel
enforcement path that would inevitably drift from the real one — but it means
``tool_set: readonly`` is an attention-and-cost control, **not** a sandbox.
For actual enforcement use ``permission_mode`` (:mod:`ryu_ai.permissions`) or
``sandbox_mode`` (:mod:`ryu_ai.sandbox`), which gate at dispatch time inside
``exec_tool``.  Conflating the two would hand users a safety guarantee this
module does not provide.

Sets are validated against the live tool registry at load time; an unknown
name is a warning, never a crash.  Plugin-provided tools are **always**
retained regardless of the active set: a user who wrote a plugin and listed
it in ``plugins:`` has expressed intent far more explicit than a preset.
"""

from __future__ import annotations

import logging
from typing import Any

log = logging.getLogger("ryu")

# ── Tool groups ──────────────────────────────────────────────────────────────
# A *group* names a set of related tool functions so sets can be composed from
# coarse, meaningful units instead of 30-element name lists.
#
# Groups are purely an authoring primitive. They are **unpacked** into plain
# tool names during resolution, and nothing downstream — the schema sent to the
# model, the permission gate, the capability profile — ever sees a group. A
# set's capabilities are therefore exactly the capabilities of its unpacked
# individual tools; a group contributes no semantics of its own beyond the
# members it expands to.
#
# The groups below form a complete, disjoint cover of tools.json (asserted in
# tests), so every tool has exactly one home and a newly added tool cannot be
# quietly left un-grouped.
GROUPS: dict[str, frozenset[str]] = {
    "shell": frozenset({"bash"}),
    "edit": frozenset({
        "multi_file_edit", "str_replace_based_edit_tool", "apply_patch",
    }),
    "inspect": frozenset({
        "multi_file_read", "file_overview", "search_files", "diff_files",
    }),
    "project": frozenset({"build", "run", "test"}),
    "vcs": frozenset({"save", "upgrade", "finish"}),
    "tasks": frozenset({
        "task_create", "task_list", "task_get", "task_update", "task_delete",
        "task_complete", "task_next", "task_expand", "task_notes", "focus_task",
    }),
    "context": frozenset({
        "clear_context", "compact", "context_status", "context_evict",
        "evict_file", "effort",
    }),
    "knowledge": frozenset({"memory", "checkpoint", "update_metadata"}),
    "agents": frozenset({
        "agent_create", "agent_templates", "agent_run_template",
        "agent_dispatch", "agent_send", "agent_list", "agent_get", "advisory",
    }),
    "drives": frozenset({"drive_start", "drive_status", "drive_close"}),
    "meta": frozenset({"sequence", "tool_help", "set_system", "get_user_input"}),
}

GROUP_DESCRIPTIONS: dict[str, str] = {
    "shell": "Arbitrary command execution — the universal escape hatch.",
    "edit": "Mutate files: batch edits, single-file edits, unified diffs.",
    "inspect": "Read without mutating: batch read, structure, search, diff.",
    "project": "Configured build / run / test commands.",
    "vcs": "Durability: commit, reinstall, finish-and-verify.",
    "tasks": "Hierarchical task tracking and planning.",
    "context": "Shape the context window: clear, compact, evict, scope.",
    "knowledge": "Persistent recall: memory store, checkpoints, metadata.",
    "agents": "Subagent creation, dispatch, messaging, shared advisories.",
    "drives": "Supervised background auto-drive units.",
    "meta": "Harness self-reference: composition, tool docs, prompts, asking.",
}

#: Prefix marking a group reference inside a set definition.
#:
#: ``+`` and not ``@``: ``@`` is a YAML *reserved indicator*, so the natural
#: spelling ``tools: [@edit]`` raises a ScannerError and forces every user to
#: quote it. ``&edit`` is worse — YAML reads it as an anchor and silently
#: yields ``None``, so a typo'd group would vanish rather than fail loudly.
#: ``+edit`` parses as a plain string in both flow and block style, unquoted.
GROUP_PREFIX = "+"

#: Alternative explicit spelling, for readers who prefer it to the sigil.
GROUP_NAMESPACE = "group:"


# ── Sets, composed from groups + individual tools ────────────────────────────
# The core: highest session-breadth, plus the search correction. Eight tools.
# Deliberately spelled mostly as individual names — it is a hand-picked,
# evidence-selected core, and rounding it up to whole groups would drag in
# apply_patch and diff_files that the data does not justify. This is exactly
# the mixed form (a group plus individual tools) that sets are meant to allow.
MINIMAL: tuple[str, ...] = (
    "+shell",                       # bash — 94% of sessions
    "str_replace_based_edit_tool",  # 83% — single-file edit + view
    "multi_file_edit",              # 71% — batch edit
    "file_overview",                # 66% — structure without burning context
    "multi_file_read",              # 63% — batch read
    "clear_context",                # 60% — the only in-band context control
    "save",                         # 49% — commit; without it work is not durable
    "search_files",                 # the anti-`bash grep` lever (see module doc)
)

# Daily driver, sized for a capable model on a normal project. Whole groups
# carry their weight for editing, inspection, project commands and context.
# Tasks are taken partially — only the planning verbs a solo coding session
# actually uses, which is why `+tasks` is not used here.
#
# `save` is taken individually rather than via `+vcs`, because that group also
# holds `upgrade` and `finish`, whose own descriptions read "after making
# changes to ryu itself": they reinstall the package. On any project that is
# not ryu they are inert at best and destructive to invoke by accident. They
# belong to `meta`, not to the general coding surface.
CODING: tuple[str, ...] = (
    "+shell", "+edit", "+inspect", "+project", "+context",
    "save",
    "memory",
    "task_create", "task_list", "task_get", "task_update", "task_complete",
    "sequence", "tool_help",
)

# Coordinator: plan, delegate, verify — deliberately NOT "coding + agents".
# That obvious definition measured 46/48 tools and 3.4% token savings: a preset
# indistinguishable from `max`, which is a preset that should not exist. Built
# the other way round instead, from the leader tier agents.py already
# validates — a coordinator reads, plans, delegates and verifies; it does not
# grind through multi-file edits itself. Note the absence of `+edit`. Editing
# stays reachable through `bash` (the FLOOR guarantee), so this constrains the
# default path without creating a dead end.
ORCHESTRATOR: tuple[str, ...] = (
    "+shell", "+inspect", "+project",    # verify
    "+tasks",                            # plan
    "+agents", "+drives",                # delegate
    "memory", "checkpoint",              # remember
    "clear_context", "compact", "context_status",
)

# The recommended set, and what `default` aliases to. `coding` plus the full
# task surface and checkpoints — the things a real multi-hour session reaches
# for once the work outgrows a single file. Still no upgrade/finish: acting on
# the harness is `meta`'s job.
#
# `update_metadata` is excluded despite living in +knowledge: 0 calls in the
# entire audit log, superseded by `memory`, and already marked for retirement
# by task 20-4. Shipping it in the *recommended* set would be endorsing a tool
# we intend to delete.
STANDARD: tuple[str, ...] = (
    "+shell", "+edit", "+inspect", "+project", "+context", "+tasks",
    "save",
    "memory", "checkpoint",
    "sequence", "tool_help",
)

# Ryu working on Ryu. The distinguishing tools are `upgrade` and `finish`,
# whose own descriptions say "after making changes to ryu itself" — they
# reinstall the package and re-enter the loop, which is meaningless on any
# other project and destructive to reach for by accident.
#
# Deliberately NOT `standard + everything`. A first draft took +agents and
# +meta whole and landed at 45/48 tools — a preset indistinguishable from
# `max`, the same flaw already rejected for `orchestrator`. Checked against a
# recent window of the audit log (since 2026-08-09, n=1,799): of the 8 tools in
# +agents only agent_create (4) and agent_dispatch (4) are used at all;
# agent_send/list/get/templates/run_template are 0, as are all of +drives and
# tool_help. So delegation is included at the two verbs that carry it, and the
# introspection tail is left to `complete`.
META: tuple[str, ...] = (
    "+shell", "+edit", "+inspect", "+project", "+vcs", "+context", "+tasks",
    "memory", "checkpoint",              # +knowledge minus update_metadata
    "agent_create", "agent_dispatch", "advisory",
    "sequence", "tool_help",             # introspecting the tool space IS meta work
)

# Everything that is genuinely usable, which is not the same as everything
# registered. `max` is the raw registry; `complete` is the largest set you
# would choose on purpose. It drops only what is inert or actively wrong to
# offer: set_system (rewrites the system prompt — a deliberate, rare act, not
# something to leave lying in the default surface), get_user_input (absent in
# non-interactive runs anyway, and the agent has never called it), and
# update_metadata (0 calls ever, superseded by memory — task 20-4 has it
# marked for retirement).
COMPLETE: tuple[str, ...] = (
    "+shell", "+edit", "+inspect", "+project", "+vcs", "+context",
    "+tasks", "+agents", "+drives",
    "memory", "checkpoint",
    "sequence", "tool_help",
)

# Sets whose membership is computed from other sources of truth are resolved
# lazily in resolve() rather than frozen here.
DERIVED = ("readonly", "max")

# Canonical name → membership (or None when derived).
_STATIC_SETS: dict[str, tuple[str, ...] | None] = {
    "min": MINIMAL,
    "coding": CODING,
    "standard": STANDARD,
    "orchestrator": ORCHESTRATOR,
    "meta": META,
    "complete": COMPLETE,
    "readonly": None,
    "max": None,
}

ALIASES: dict[str, str] = {
    "minimal": "min",
    "core": "min",
    "small": "min",
    "code": "coding",
    "dev": "coding",
    "default": "standard",
    "std": "standard",
    "normal": "standard",
    "self": "meta",
    "harness": "meta",
    "ryu": "meta",
    "everything-useful": "complete",
    "agent": "orchestrator",
    "orchestration": "orchestrator",
    "lead": "orchestrator",
    "leader": "orchestrator",
    "plan": "readonly",
    "read-only": "readonly",
    "ro": "readonly",
    "all": "max",
    "full": "max",
    "maximal": "max",
    "everything": "max",
}

# Prose only — sizes are computed at display time by size_of(). Hardcoding
# counts here already drifted once: `readonly` was documented as "16 tools,
# -72%" while the NO_FLOOR fix had made it 15/-74% in the same commit.
DESCRIPTIONS: dict[str, str] = {
    "min": "Edit, read, search, shell, save. For small/local models.",
    "coding": "min + build/run/test, tasks, memory, context control.",
    "standard": "Recommended. Full coding surface, no harness self-modification.",
    "orchestrator": "Read, plan, delegate, verify. No direct editing.",
    "meta": "Ryu working on Ryu: adds upgrade/finish and subagents.",
    "complete": "Everything genuinely usable — curated, unlike max.",
    "readonly": "Inspection only. Derived from permission capabilities.",
    "max": "The raw registry, including plugin tools. The default.",
}

#: Tools that must never be filtered out — removing them leaves the harness
#: unable to act at all.  Deliberately just ``bash``: it is the universal
#: escape hatch (52% of all measured calls), so a set that drops it can dead-end
#: the agent with no way to recover.
FLOOR: frozenset[str] = frozenset({"bash"})

#: Sets exempt from :data:`FLOOR`.  ``readonly`` must not be handed a shell —
#: `bash` is classified ``exec`` and can do anything, so injecting it would
#: make the set a lie.  Here the floor's dead-end risk is the *point*: a
#: read-only set is chosen precisely to prevent action.
NO_FLOOR: frozenset[str] = frozenset({"readonly"})

DEFAULT_SET = "max"


def canonical(name: str) -> str:
    """Normalise a user-supplied set name through the alias table."""
    key = (name or "").strip().lower().replace("_", "-")
    key = ALIASES.get(key, key)
    return ALIASES.get(key.replace("-", ""), key)


# ── group expansion ──────────────────────────────────────────────────────────

def parse_group_ref(entry: str) -> str | None:
    """Return the group name if *entry* is a group reference, else ``None``.

    Accepts both ``+edit`` and ``group:edit``. Returns the bare name without
    validating that the group exists — callers report unknown groups with
    context, which produces a better message than a bare ``None`` here.
    """
    text = (entry or "").strip()
    if text.startswith(GROUP_PREFIX):
        return text[len(GROUP_PREFIX):].strip().lower().replace("-", "_")
    if text.lower().startswith(GROUP_NAMESPACE):
        return text[len(GROUP_NAMESPACE):].strip().lower().replace("-", "_")
    return None


def expand(
    entries: Any,
    warnings: list[str] | None = None,
    where: str = "tool set",
) -> set[str]:
    """Unpack an iterable of entries into a flat set of individual tool names.

    Each entry is either a group reference (``+edit`` / ``group:edit``) or a
    plain tool name. Groups are expanded to their members; everything else
    passes through untouched. The result contains **only** individual tool
    names — this is the single place group-ness disappears, which is what makes
    "a set's capabilities are its tools' capabilities" true by construction
    rather than by convention.

    Unknown groups are reported into *warnings* and skipped. They are not
    silently treated as tool names: ``+edti`` must not become a phantom tool
    that later reports as "unregistered", because that error blames the wrong
    thing and sends the reader looking in tools.json.
    """
    out: set[str] = set()
    for raw in entries or ():
        entry = str(raw).strip()
        if not entry:
            continue
        group = parse_group_ref(entry)
        if group is None:
            out.add(entry)
            continue
        members = GROUPS.get(group)
        if members is None:
            if warnings is not None:
                near = _closest_group(group)
                hint = f" Did you mean '{GROUP_PREFIX}{near}'?" if near else ""
                warnings.append(
                    f"{where} references unknown group "
                    f"'{GROUP_PREFIX}{group}'.{hint} "
                    f"Known groups: {', '.join(sorted(GROUPS))}"
                )
            continue
        out |= members
    return out


def _closest_group(name: str) -> str | None:
    import difflib

    match = difflib.get_close_matches(name, sorted(GROUPS), n=1, cutoff=0.6)
    return match[0] if match else None


def groups_of(tool_names: set[str]) -> dict[str, set[str]]:
    """Invert GROUPS: which group each tool belongs to, for display.

    Tools in no group land under ``"ungrouped"`` so ``/toolset groups`` shows
    the gap instead of quietly omitting them.
    """
    out: dict[str, set[str]] = {}
    claimed: set[str] = set()
    for group, members in GROUPS.items():
        hit = members & tool_names
        if hit:
            out[group] = hit
            claimed |= hit
    leftover = tool_names - claimed
    if leftover:
        out["ungrouped"] = leftover
    return out


def known_sets(custom: dict[str, Any] | None = None) -> list[str]:
    """Canonical set names, built-ins first, then any user-defined ones."""
    names = list(_STATIC_SETS)
    for extra in (custom or {}):
        if canonical(extra) not in names:
            names.append(canonical(extra))
    return names


def _readonly_members(all_names: set[str]) -> set[str]:
    """Every tool classified ``read`` by the permission layer.

    Derived, not duplicated: ``permissions.TOOL_CAPABILITIES`` is already the
    single source of truth for what a tool *does*, so a read-only tool set
    that hardcoded its own list would silently drift the first time a tool
    changed capability.  ``str_replace_based_edit_tool`` is admitted because
    its ``view`` command is a pure read (the permission gate rejects its
    mutating commands in plan mode).
    """
    from .permissions import TOOL_CAPABILITIES

    members = {n for n in all_names if TOOL_CAPABILITIES.get(n) == "read"}
    if "str_replace_based_edit_tool" in all_names:
        members.add("str_replace_based_edit_tool")
    return members


def _expand_custom(
    spec: Any,
    all_names: set[str],
    custom: dict[str, Any],
    _seen: frozenset[str] = frozenset(),
    warnings: list[str] | None = None,
) -> set[str] | None:
    """Expand a user-defined set spec from config YAML.

    Two accepted shapes::

        tool_sets:
          tiny: [+edit, bash, multi_file_read]   # groups and/or tool names
          mine:                                  # derived from another set
            extends: coding
            add: [+drives]
            remove: [+vcs, upgrade]

    Group references (``+name``) are valid everywhere a tool name is: in a bare
    list, in ``add``, and in ``remove``. ``remove: [+vcs]`` subtracts every
    member of the group, which is the whole point of the primitive — you can
    say "coding, but no version control" in one line.

    ``extends`` may name a built-in or another custom set; cycles are broken
    and reported rather than blowing the stack.
    """
    if isinstance(spec, (list, tuple, set)):
        return expand(spec, warnings, where="tool set")
    if not isinstance(spec, dict):
        msg = f"tool_sets: entry must be a list or a mapping, got {type(spec).__name__}"
        log.warning(msg)
        if warnings is not None:
            warnings.append(msg)
        return None

    base: set[str] = set()
    parent = spec.get("extends") or spec.get("base")
    if parent:
        pname = canonical(str(parent))
        if pname in _seen:
            log.warning("tool_sets: cyclic 'extends' at '%s' — treating as empty base", pname)
        else:
            resolved = _resolve_named(pname, all_names, custom, _seen | {pname}, warnings)
            base = set(resolved) if resolved is not None else set()
    base |= expand(spec.get("add") or [], warnings, where="tool set 'add'")
    base -= expand(
        spec.get("remove") or spec.get("drop") or [], warnings, where="tool set 'remove'"
    )
    return base


def _resolve_named(
    name: str,
    all_names: set[str],
    custom: dict[str, Any],
    _seen: frozenset[str] = frozenset(),
    warnings: list[str] | None = None,
) -> set[str] | None:
    """Resolve one set name to individual tool names, or None if unknown.

    Always returns plain tool names — group references are unpacked here, so
    every caller downstream deals in individuals only.
    """
    if name == "max":
        return set(all_names)
    if name == "readonly":
        return _readonly_members(all_names)
    static = _STATIC_SETS.get(name)
    if static is not None:
        return expand(static, warnings, where=f"built-in set '{name}'")
    for key, spec in (custom or {}).items():
        if canonical(key) == name:
            return _expand_custom(spec, all_names, custom, _seen | {name}, warnings)
    return None


def resolve(
    name: str,
    tools: list[dict[str, Any]],
    custom: dict[str, Any] | None = None,
    protected: set[str] | None = None,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Filter *tools* down to the named set.

    Returns ``(filtered_tools, warnings)``.  Never raises and never returns an
    empty tool list: an unknown set name, an empty custom set, or a spec that
    filters everything away all fall back to the full registry with a warning.
    Silently handing a model zero tools would look like a model failure and
    cost an afternoon of debugging — it must be loud.

    *protected* names (plugin tools) bypass filtering entirely.
    """
    warnings: list[str] = []
    custom = custom or {}
    all_names = {t.get("name") for t in tools if t.get("name")}
    all_names.discard(None)

    key = canonical(name or DEFAULT_SET)
    if key == "max":
        return list(tools), warnings

    members = _resolve_named(key, all_names, custom, warnings=warnings)
    if members is None:
        warnings.append(
            f"unknown tool_set '{name}' — using '{DEFAULT_SET}'. "
            f"Known: {', '.join(known_sets(custom))}"
        )
        return list(tools), warnings

    # Names in the set that no longer exist in the registry: a typo or a tool
    # that was renamed/removed. Report, don't fail.
    missing = sorted(n for n in members if n not in all_names)
    if missing:
        warnings.append(
            f"tool_set '{key}' references unregistered tool(s): {', '.join(missing)}"
        )

    members = {n for n in members if n in all_names}
    # Emptiness is checked BEFORE the floor/plugin injections: otherwise an
    # empty or fully-typo'd set silently resolves to just `bash` and looks
    # like it worked, which is exactly the failure this guard exists to catch.
    if not members:
        warnings.append(
            f"tool_set '{key}' resolved to zero tools — falling back to '{DEFAULT_SET}'"
        )
        return list(tools), warnings

    if key not in NO_FLOOR:
        members |= (FLOOR & all_names)
    members |= (protected or set()) & all_names
    return [t for t in tools if t.get("name") in members], warnings


def size_of(
    name: str,
    tools: list[dict[str, Any]],
    custom: dict[str, Any] | None = None,
) -> tuple[int, int]:
    """Return ``(n_tools, pct_schema_saved)`` for a set, measured not asserted.

    Schema cost is real token count when ``tiktoken`` is importable, and a
    chars/4 approximation otherwise — the same fallback the backends use.
    """
    sel, _ = resolve(name, tools, custom or {})
    return len(sel), _pct_saved(sel, tools)


def _schema_tokens(tools: list[dict[str, Any]]) -> int:
    import json

    blob = json.dumps(tools)
    try:
        import tiktoken

        return len(tiktoken.get_encoding("cl100k_base").encode(blob))
    except Exception:
        return len(blob) // 4


def _pct_saved(sel: list[dict[str, Any]], tools: list[dict[str, Any]]) -> int:
    full = _schema_tokens(tools)
    if not full:
        return 0
    return round(100 * (full - _schema_tokens(sel)) / full)


def describe(name: str, tools: list[dict[str, Any]], custom: dict[str, Any] | None = None) -> str:
    """Human-readable summary of a set: size, description, membership."""
    custom = custom or {}
    key = canonical(name or DEFAULT_SET)
    filtered, warnings = resolve(key, tools, custom)
    names = {t.get("name", "") for t in filtered}
    desc = DESCRIPTIONS.get(key, "user-defined set")
    lines = [
        f"Tool set: {key}  ({len(names)}/{len(tools)} tools, "
        f"-{_pct_saved(filtered, tools)}% schema)",
        f"  {desc}",
        "",
    ]
    # Grouped listing: the set was authored in groups, so read it back in
    # groups. Partial groups are marked so "did I get all of +tasks?" is
    # answerable at a glance rather than by diffing two lists.
    for group, members in sorted(groups_of(names).items()):
        whole = GROUPS.get(group)
        marker = "" if whole and members == set(whole) else f"  ({len(members)} of {len(whole)})" if whole else ""
        lines.append(f"  {GROUP_PREFIX}{group}{marker}")
        lines += ["    " + row for row in _columnate(sorted(members))]
    if warnings:
        lines += ["", "  ⚠ " + "\n  ⚠ ".join(warnings)]
    return "\n".join(lines)


def describe_groups(tools: list[dict[str, Any]] | None = None) -> str:
    """List every group, its size, and its members."""
    known = {t.get("name") for t in tools} if tools else None
    lines = ["Tool groups — reference in a set as +name (or group:name):", ""]
    for group in sorted(GROUPS):
        members = sorted(GROUPS[group])
        if known is not None:
            members = [m for m in members if m in known]
        if not members:
            continue
        lines.append(f"  {GROUP_PREFIX}{group:<12} {len(members):>2}  {GROUP_DESCRIPTIONS.get(group, '')}")
        lines += ["      " + row for row in _columnate(members)]
        lines.append("")
    lines.append("Groups are unpacked into individual tools when a set is")
    lines.append("resolved; a set's capabilities are exactly its tools'.")
    return "\n".join(lines)


def _columnate(names: list[str], per_row: int = 3, width: int = 30) -> list[str]:
    rows = []
    for i in range(0, len(names), per_row):
        rows.append("".join(n.ljust(width) for n in names[i:i + per_row]).rstrip())
    return rows
