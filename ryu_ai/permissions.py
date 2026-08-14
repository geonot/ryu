"""Tool permission layer — capability model + approval gate.

Every tool is classified into exactly one capability:

* ``read``  — pure inspection (file reads, listings, status). Never gated.
* ``state`` — harness-internal state (tasks, memory, context ops, advisories).
  Never gated: prompting on ``task_create`` would make gated mode unusable,
  and these mutations are confined to ``.ryu/`` bookkeeping.
* ``write`` — filesystem mutation (edits, patches, file creation).
* ``exec``  — arbitrary or project command execution (bash, build/run/test,
  save/upgrade/finish — anything that shells out).
* ``spawn`` — creates autonomous subagents or drive units.

Three modes decide what happens per capability:

* ``yolo``  — everything runs, no prompts. **This is the default** and is
  byte-for-byte the harness's historical behavior. The permissive path is a
  first-class feature, not a legacy fallback.
* ``gated`` — ``write``/``exec``/``spawn`` require approval unless covered by
  a session grant or the persistent allowlist; ``read``/``state`` always run.
* ``plan``  — read-only planning: ``read``/``state`` run, everything else is
  denied outright (no prompt).

Design rules:

1. **Single choke point.** The gate lives in ``ToolExecutor.exec_tool``;
   every caller (TUI, CLI repl, ``sequence`` steps, subagent dispatch)
   already routes through it, so nothing else needs wiring.
2. **The mode is human-controlled.** There is deliberately no tool for
   changing permission mode — only the ``/permissions`` slash command.
   An agent must not be able to un-gate itself mid-turn.
3. **No approver ⇒ ask becomes deny.** In non-interactive contexts a
   gated tool call fails closed with an explanatory error the model can
   read, rather than hanging or silently running.
4. **Plugins default to ``exec``** (most conservative) unless their tool
   definition declares a ``capability`` key.

Persistent policy lives in ``<data_root>/permissions.yml``::

    mode: gated              # optional; overrides config.permission_mode
    allow_tools:             # tools that never prompt in gated mode
      - str_replace_based_edit_tool
    allow_commands:          # command prefixes that never prompt (bash-family)
      - pytest
      - git status
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import yaml

log = logging.getLogger("ryu.permissions")

MODES = ("yolo", "gated", "plan")

# Capabilities that require approval in gated mode / are denied in plan mode.
GATED_CAPABILITIES = frozenset({"write", "exec", "spawn"})

# ── capability classification for every built-in tool ─────────────────────
# Keep in sync with tools.json; test_permissions.py enforces total coverage.
TOOL_CAPABILITIES: dict[str, str] = {
    # read — pure inspection
    "task_list": "read",
    "task_get": "read",
    "task_next": "read",
    "file_overview": "read",
    "multi_file_read": "read",
    "context_status": "read",
    "search_files": "read",
    "diff_files": "read",
    "tool_help": "read",
    "agent_templates": "read",
    "agent_list": "read",
    "agent_get": "read",
    "drive_status": "read",
    "get_user_input": "read",
    # state — harness bookkeeping; never gated (gated mode stays usable)
    "task_create": "state",
    "task_update": "state",
    "task_delete": "state",
    "task_complete": "state",
    "task_expand": "state",
    "task_notes": "state",
    "focus_task": "state",
    "memory": "state",
    "checkpoint": "state",
    "update_metadata": "state",
    "set_system": "state",
    "advisory": "state",
    "effort": "state",
    "evict_file": "state",
    "context_evict": "state",
    "clear_context": "state",
    "compact": "state",
    # sequence executes each step through exec_tool, so steps are gated
    # individually — the wrapper itself needs no gate.
    "sequence": "state",
    # write — filesystem mutation
    "multi_file_edit": "write",
    "str_replace_based_edit_tool": "write",
    "apply_patch": "write",
    # exec — shells out
    "bash": "exec",
    "build": "exec",
    "run": "exec",
    "test": "exec",
    "save": "exec",
    "upgrade": "exec",
    "finish": "exec",
    # spawn — autonomous subagents
    "agent_create": "spawn",
    "agent_run_template": "spawn",
    "agent_dispatch": "spawn",
    "agent_send": "spawn",
    "drive_start": "spawn",
    "drive_close": "spawn",
}

# str_replace_based_edit_tool's `view` command is a pure read; only its
# mutating commands count as writes. Checked in capability_of().
_EDIT_TOOL_READ_COMMANDS = frozenset({"view"})


def capability_of(name: str, inp: dict | None = None,
                  tool_def: dict | None = None) -> str:
    """Resolve the capability of a tool call.

    Input-sensitive: ``str_replace_based_edit_tool`` with ``command: view``
    is a read. Plugin tools may declare ``capability`` in their definition;
    unknown tools default to ``exec`` (fail conservative).
    """
    if name == "str_replace_based_edit_tool" and inp is not None:
        if inp.get("command") in _EDIT_TOOL_READ_COMMANDS:
            return "read"
    cap = TOOL_CAPABILITIES.get(name)
    if cap:
        return cap
    if tool_def and tool_def.get("capability") in ("read", "state", "write", "exec", "spawn"):
        return tool_def["capability"]
    return "exec"


# Tools whose gating granularity is the *command string*, not the tool name.
_COMMAND_TOOLS = frozenset({"bash"})


def _summarize_call(name: str, inp: dict) -> str:
    """One-line human description of a tool call for the approval prompt."""
    if name == "bash":
        return (inp.get("command") or "")[:200]
    if name in ("build", "run", "test"):
        extra = inp.get("args") or ""
        return f"{name} {extra}".strip()
    if name == "str_replace_based_edit_tool":
        return f"{inp.get('command', '?')} {inp.get('path', '?')}"
    if name == "multi_file_edit":
        paths = {e.get("path", "?") for e in (inp.get("edits") or [])}
        return "edit " + ", ".join(sorted(paths)[:5])
    if name == "apply_patch":
        return "apply unified-diff patch"
    if name in ("save", "upgrade", "finish"):
        return f"{name}: {(inp.get('message') or '')[:120]}"
    if name in ("agent_dispatch",):
        return f"dispatch {len(inp.get('dispatches') or [])} agent task(s)"
    if name in ("drive_start",):
        return f"drive: {(inp.get('goal') or '')[:120]}"
    for key in ("task", "path", "query", "goal", "message"):
        if inp.get(key):
            return f"{key}={str(inp[key])[:120]}"
    return name


@dataclass
class ApprovalRequest:
    """What the human sees when a gated tool call asks for approval."""

    tool: str
    capability: str
    summary: str
    # What an "allow for session" grant would cover (tool name, or the
    # command's first token for bash-family calls).
    session_grant: str = ""


@dataclass
class PermissionManager:
    """Mode + grants + approval routing. One instance per ToolExecutor."""

    mode: str = "yolo"
    data_root: Path | None = None
    # Human approval callback: request -> "allow" | "allow_session" | "deny".
    # Set by the TUI (modal) or CLI repl (input()); None ⇒ ask fails closed.
    approver: Callable[[ApprovalRequest], str] | None = None
    # Session-scoped grants: tool names and bash command first-tokens.
    session_grants: set[str] = field(default_factory=set)
    # Persistent allowlist (permissions.yml).
    allow_tools: set[str] = field(default_factory=set)
    allow_commands: list[str] = field(default_factory=list)
    # ConfirmScreen interactions are serialized; concurrent agent threads
    # must not stack modal prompts.
    _ask_lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    # ── construction ──────────────────────────────────────────────────
    @classmethod
    def from_config(cls, config: Any) -> PermissionManager:
        mode = getattr(config, "permission_mode", "yolo") or "yolo"
        if mode not in MODES:
            log.warning("unknown permission_mode %r; falling back to yolo", mode)
            mode = "yolo"
        pm = cls(mode=mode, data_root=getattr(config, "data_root", None))
        pm.reload_policy()
        return pm

    @property
    def policy_path(self) -> Path | None:
        if self.data_root is None:
            return None
        return Path(self.data_root) / "permissions.yml"

    def reload_policy(self) -> None:
        """Load permissions.yml; its ``mode`` key overrides the config mode."""
        path = self.policy_path
        if path is None or not path.exists():
            return
        try:
            data = yaml.safe_load(path.read_text()) or {}
        except Exception as e:  # malformed policy degrades, never bricks
            log.warning("permissions.yml unreadable (%s); ignoring", e)
            return
        file_mode = str(data.get("mode") or "").strip().lower()
        if file_mode in MODES:
            self.mode = file_mode
        self.allow_tools = {str(t) for t in (data.get("allow_tools") or [])}
        self.allow_commands = [str(c) for c in (data.get("allow_commands") or [])]

    def persist(self) -> str:
        """Write mode + session grants into permissions.yml (merged)."""
        path = self.policy_path
        if path is None:
            return "Error: no data_root configured; cannot persist"
        # Session command-token grants become command prefixes; tool grants
        # become allow_tools entries.
        tools = set(self.allow_tools)
        commands = list(self.allow_commands)
        for g in sorted(self.session_grants):
            if g in TOOL_CAPABILITIES:
                tools.add(g)
            elif g not in commands:
                commands.append(g)
        data = {
            "mode": self.mode,
            "allow_tools": sorted(tools),
            "allow_commands": commands,
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump(data, sort_keys=False))
        self.allow_tools = tools
        self.allow_commands = commands
        return f"Persisted permission policy to {path}"

    # ── decision core ─────────────────────────────────────────────────
    def _command_allowed(self, cmd: str) -> bool:
        cmd = cmd.strip()
        if not cmd:
            return False
        first = cmd.split()[0] if cmd.split() else ""
        if first in self.session_grants:
            return True
        for prefix in self.allow_commands:
            if cmd.startswith(prefix.strip()):
                return True
        return False

    def check(self, name: str, inp: dict, tool_def: dict | None = None
              ) -> tuple[str, str]:
        """Return ``(decision, capability)``; decision ∈ allow / ask / deny."""
        cap = capability_of(name, inp, tool_def)
        if self.mode == "yolo":
            return ("allow", cap)
        if cap not in GATED_CAPABILITIES:
            return ("allow", cap)
        if self.mode == "plan":
            return ("deny", cap)
        # gated
        if name in self.allow_tools or name in self.session_grants:
            return ("allow", cap)
        if name in _COMMAND_TOOLS and self._command_allowed(inp.get("command") or ""):
            return ("allow", cap)
        return ("ask", cap)

    def gate(self, name: str, inp: dict, tool_def: dict | None = None
             ) -> str | None:
        """The exec_tool choke point. None ⇒ proceed; str ⇒ denial message."""
        decision, cap = self.check(name, inp, tool_def)
        if decision == "allow":
            return None
        if decision == "deny":
            return (
                f"Error: permission denied — tool '{name}' has capability "
                f"'{cap}', and permission mode is 'plan' (read-only). "
                "Present your plan instead; the user can switch modes with "
                "/permissions."
            )
        # ask
        if name in _COMMAND_TOOLS:
            cmd = (inp.get("command") or "").strip()
            grant = cmd.split()[0] if cmd.split() else name
        else:
            grant = name
        request = ApprovalRequest(
            tool=name,
            capability=cap,
            summary=_summarize_call(name, inp),
            session_grant=grant,
        )
        if self.approver is None:
            return (
                f"Error: permission required — tool '{name}' ({cap}) needs "
                "approval in gated mode, but no interactive approver is "
                "available. Continue with read/state tools, or the user can "
                "pre-approve via .ryu/permissions.yml or /permissions allow."
            )
        with self._ask_lock:
            try:
                answer = self.approver(request)
            except Exception as e:
                log.warning("approver failed: %s", e)
                answer = "deny"
        if answer == "allow_session":
            self.session_grants.add(request.session_grant)
            return None
        if answer == "allow":
            return None
        return (
            f"Error: permission denied by user — tool '{name}' "
            f"({request.summary!r}). Do not retry the identical call; ask "
            "the user how to proceed or choose a different approach."
        )

    # ── introspection for /permissions ────────────────────────────────
    def describe(self) -> str:
        mode_desc = {
            "yolo": "everything runs, no prompts (full permissive)",
            "gated": "write/exec/spawn tools require approval",
            "plan": "read-only: write/exec/spawn tools are denied",
        }
        lines = [
            f"Permission mode: {self.mode}  ({mode_desc.get(self.mode, '?')})",
            "",
            "Modes: yolo | gated | plan   (set with /permissions mode <m>)",
        ]
        if self.session_grants:
            lines += ["", "Session grants (cleared on restart):"]
            lines += [f"  • {g}" for g in sorted(self.session_grants)]
        if self.allow_tools or self.allow_commands:
            lines += ["", f"Persistent allowlist ({self.policy_path}):"]
            lines += [f"  • tool: {t}" for t in sorted(self.allow_tools)]
            lines += [f"  • command prefix: {c}" for c in self.allow_commands]
        if self.mode == "yolo":
            lines += ["", "Note: yolo bypasses all gating — the historical "
                          "default behavior, kept as a first-class mode."]
        return "\n".join(lines)
