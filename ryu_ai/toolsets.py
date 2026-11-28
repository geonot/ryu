"""Named tool sets — which slice of the tool space a model actually sees.

Ryu ships 42 tools.  Every one of them rides in the system prompt on every
turn, and every one of them is a branch the model can take.  Matching the
toolset to the role and model keeps schema cost low and tool selection sharp.

A **tool set** is a named subset of ``tools.json``, selected by config or by
the TUI settings pane, so the toolspace can be matched to the model.

Selection principle (this is the load-bearing design decision)
-------------------------------------------------------------
Membership in :data:`MINIMAL` is chosen by **session breadth** — the fraction
of sessions that touch a tool at least once — *not* by call volume.  A tool
used twice in every session is load-bearing; a tool used 200 times in one
atypical session is not.  Every actionable set keeps ``finish`` so work can
be verified and committed cleanly, and ``CODING`` is the default surface for
standard single-agent sessions; orchestration tools (subagents, drives,
fleet, workflows) are scoped to ``orchestrator`` / ``complete`` / ``max``.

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

GROUPS: dict[str, frozenset[str]] = {
    "shell": frozenset({"bash", "job"}),
    "edit": frozenset({"multi_file_edit"}),
    "inspect": frozenset(
        {
            "multi_file_read",
            "file_overview",
            "search_files",
            "git",
            "fetch_result",
        }
    ),
    "project": frozenset({"build", "run", "test", "lint"}),
    "vcs": frozenset({"finish"}),
    "tasks": frozenset(
        {
            "task_create",
            "task_list",
            "task_get",
            "task_update",
            "task_delete",
            "task_complete",
        }
    ),
    "context": frozenset(
        {
            "clear_context",
            "compact",
            "context_evict",
        }
    ),
    "knowledge": frozenset({"memory", "memory_list", "memory_get", "update_metadata"}),
    "media": frozenset({"image_generate"}),
    "agents": frozenset(
        {
            "agent_create",
            "agent_dispatch",
            "agent_collect",
            "agent_send",
            "agent_list",
            "agent_get",
            "advisory",
        }
    ),
    "drives": frozenset({"drive_start", "drive_status", "drive_close"}),
    "projects": frozenset({"projects"}),
    "workflows": frozenset({"orchestrate"}),
    "meta": frozenset({"sequence", "set_system", "get_user_input"}),
}

GROUP_DESCRIPTIONS: dict[str, str] = {
    "shell": "Arbitrary command execution — the universal escape hatch.",
    "edit": "Mutate files: replace, create, insert, and undo edits.",
    "inspect": "Read without mutating: batch read, structure, search, git, results.",
    "project": "Configured build / run / test / lint commands.",
    "vcs": "Durability: verify, commit, and finish work.",
    "tasks": "Hierarchical task tracking, notes, and automatic context scoping.",
    "context": "Shape the context window: clear, compact, evict turns or files.",
    "knowledge": "Persistent recall: memory store and project metadata.",
    "media": "Image generation — paid outbound requests, saved to disk.",
    "agents": "Subagent creation, dispatch, messaging, shared advisories.",
    "drives": "Supervised background auto-drive units.",
    "projects": "The fleet of sibling ryu terminals: observe, dispatch, steer.",
    "workflows": "Dependency-ordered workflows spanning local commands and peer dispatches.",
    "meta": "Harness self-reference: composition, system prompt, asking the user.",
}

GROUP_PREFIX = "+"

GROUP_NAMESPACE = "group:"


BASE: tuple[str, ...] = (
    "+shell",
    "multi_file_read",
    "file_overview",
    "+edit",
    "+vcs",
    "fetch_result",
)

MINIMAL: tuple[str, ...] = (
    "+shell",
    "multi_file_read",
    "file_overview",
    "+edit",
    "+vcs",
    "search_files",
    "clear_context",
    "fetch_result",
)

KIT: tuple[str, ...] = (
    "+shell",
    "multi_file_read",
    "file_overview",
    "+edit",
    "+vcs",
    "search_files",
    "clear_context",
    "fetch_result",
    "memory",
    "memory_list",
    "memory_get",
    "task_create",
    "task_list",
    "task_get",
    "task_update",
    "task_complete",
    "sequence",
)

CODING: tuple[str, ...] = (
    "+shell",
    "+edit",
    "+inspect",
    "+project",
    "+vcs",
    "+context",
    "+agents",
    "memory",
    "memory_list",
    "memory_get",
    "task_create",
    "task_list",
    "task_get",
    "task_update",
    "task_complete",
    "sequence",
    "set_system",
)

ORCHESTRATOR: tuple[str, ...] = (
    "+shell",
    "+inspect",
    "+tasks",
    "+agents",
    "+drives",
    "+projects",
    "+workflows",
    "+knowledge",
    "+context",
    "sequence",
    "set_system",
)

STANDARD: tuple[str, ...] = (
    "+shell",
    "+edit",
    "+inspect",
    "+project",
    "+vcs",
    "+context",
    "+agents",
    "+tasks",
    "memory",
    "memory_list",
    "memory_get",
    "sequence",
    "set_system",
)

META: tuple[str, ...] = (
    "+shell",
    "+edit",
    "+inspect",
    "+project",
    "+vcs",
    "+context",
    "+agents",
    "+tasks",
    "+knowledge",
    "sequence",
    "set_system",
)

COMPLETE: tuple[str, ...] = (
    "+shell",
    "+edit",
    "+inspect",
    "+project",
    "+vcs",
    "+context",
    "+tasks",
    "+agents",
    "+drives",
    "+projects",
    "+workflows",
    "+media",
    "+knowledge",
    "sequence",
    "set_system",
)

DERIVED = ("readonly", "max")

_STATIC_SETS: dict[str, tuple[str, ...] | None] = {
    "base": BASE,
    "min": MINIMAL,
    "kit": KIT,
    "coding": CODING,
    "standard": STANDARD,
    "orchestrator": ORCHESTRATOR,
    "meta": META,
    "complete": COMPLETE,
    "readonly": None,
    "max": None,
}

ALIASES: dict[str, str] = {
    "baseline": "base",
    "bare": "base",
    "minimal": "min",
    "core": "min",
    "small": "min",
    "kitchen": "kit",
    "starter": "kit",
    "code": "coding",
    "dev": "coding",
    "default": "coding",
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

DESCRIPTIONS: dict[str, str] = {
    "base": "Shell + file reads + edits + finish. The minimum working surface.",
    "min": "base + search + clear_context. For small/local models.",
    "kit": "min + memory, tasks, sequence — finish real work, stay lean.",
    "coding": "Default. Full coding surface plus in-project subagents (no fleet/drive/workflow tools).",
    "standard": "coding + task_delete (full task management).",
    "orchestrator": "Coordinate fleet, subagents, tasks, workflows, and context. No direct editing.",
    "meta": "standard + update_metadata (full project metadata).",
    "complete": "Everything except get_user_input — curated, unlike max.",
    "readonly": "Inspection only. Derived from permission capabilities.",
    "max": "The raw registry, including plugin tools.",
}

FLOOR: frozenset[str] = frozenset({"bash"})

NO_FLOOR: frozenset[str] = frozenset({"readonly"})

DEFAULT_SET = "coding"


def canonical(name: str) -> str:
    """Normalise a user-supplied set name through the alias table."""
    key = (name or "").strip().lower().replace("_", "-")
    key = ALIASES.get(key, key)
    return ALIASES.get(key.replace("-", ""), key)


def parse_group_ref(entry: str) -> str | None:
    """Return the group name if *entry* is a group reference, else ``None``.

    Accepts both ``+edit`` and ``group:edit``. Returns the bare name without
    validating that the group exists — callers report unknown groups with
    context, which produces a better message than a bare ``None`` here.
    """
    text = (entry or "").strip()
    if text.startswith(GROUP_PREFIX):
        return text[len(GROUP_PREFIX) :].strip().lower().replace("-", "_")
    if text.lower().startswith(GROUP_NAMESPACE):
        return text[len(GROUP_NAMESPACE) :].strip().lower().replace("-", "_")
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
    for extra in custom or {}:
        if canonical(extra) not in names:
            names.append(canonical(extra))
    return names


def _readonly_members(all_names: set[str]) -> set[str]:
    """Every tool classified ``read`` by the permission layer.

    Derived, not duplicated: ``permissions.TOOL_CAPABILITIES`` is already the
    single source of truth for what a tool *does*, so a read-only tool set
    that hardcoded its own list would silently drift the first time a tool
    changed capability.
    """
    from .permissions import TOOL_CAPABILITIES

    return {n for n in all_names if TOOL_CAPABILITIES.get(n) == "read"}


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
            remove: [+vcs, set_system]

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
    base -= expand(spec.get("remove") or spec.get("drop") or [], warnings, where="tool set 'remove'")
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
        warnings.append(f"unknown tool_set '{name}' — falling back to 'max'. Known: {', '.join(known_sets(custom))}")
        return list(tools), warnings

    missing = sorted(n for n in members if n not in all_names)
    if missing:
        warnings.append(f"tool_set '{key}' references unregistered tool(s): {', '.join(missing)}")

    members = {n for n in members if n in all_names}
    if not members:
        warnings.append(f"tool_set '{key}' resolved to zero tools — falling back to 'max'")
        return list(tools), warnings

    if key not in NO_FLOOR:
        members |= FLOOR & all_names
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
        f"Tool set: {key}  ({len(names)}/{len(tools)} tools, -{_pct_saved(filtered, tools)}% schema)",
        f"  {desc}",
        "",
    ]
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
        rows.append("".join(n.ljust(width) for n in names[i : i + per_row]).rstrip())
    return rows
