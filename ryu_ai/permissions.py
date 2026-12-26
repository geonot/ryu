"""Tool permission layer — capability model + approval gate.

Every tool is classified into exactly one capability:

* ``read``  — pure inspection (file reads, listings, status). Never gated.
* ``state`` — harness-internal state (tasks, memory, context ops, advisories).
  Never gated: prompting on ``task_create`` would make gated mode unusable,
  and these mutations are confined to ``.ryu/`` bookkeeping.
* ``write`` — filesystem mutation (edits, patches, file creation).
* ``exec``  — arbitrary or project command execution (bash, build/run/test,
  finish — anything that shells out).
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
      - multi_file_edit
    allow_commands:          # command prefixes that never prompt (bash-family)
      - pytest
      - git status
"""

from __future__ import annotations

import logging
import re
import shlex
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import yaml

log = logging.getLogger("ryu.permissions")

MODES = ("yolo", "gated", "plan")

GATED_CAPABILITIES = frozenset({"write", "exec", "spawn"})

TOOL_CAPABILITIES: dict[str, str] = {
    "task_list": "read",
    "task_get": "read",
    "file_overview": "read",
    "multi_file_read": "read",
    "search_files": "read",
    "git": "read",
    "fetch_result": "read",
    "agent_list": "read",
    "agent_get": "read",
    "drive_status": "read",
    "get_user_input": "read",
    # Listing siblings is inspection; ``dispatch`` is gated as ``spawn`` by
    # ``capability_of`` below, because it starts a turn in another process.
    "projects": "read",
    # A workflow's *default* effect is to execute: run its command steps and
    # spawn a turn in each target project. Listed conservatively as ``spawn``
    # so it is never admitted to a read-only surface; ``capability_of`` then
    # relaxes the inspection-only actions to ``read``.
    "orchestrate": "spawn",
    "job": "state",  # polling is bookkeeping; killing only reaches jobs the agent started
    "task_create": "state",
    "task_update": "state",
    "task_delete": "state",
    "task_complete": "state",
    "memory": "state",
    "memory_list": "read",
    "memory_get": "read",
    "update_metadata": "state",
    "set_system": "state",
    "advisory": "state",
    "clear_context": "state",
    "compact": "state",
    "sequence": "state",
    "multi_file_edit": "write",
    "bash": "exec",
    # Paid outbound API call that also writes bytes: gated exactly like exec,
    # because the consequence the operator cares about is the bill, not the file.
    "image_generate": "exec",
    "build": "exec",
    "run": "exec",
    "test": "exec",
    "lint": "exec",
    "finish": "exec",
    "agent_create": "spawn",
    "agent_dispatch": "spawn",
    "agent_collect": "spawn",
    "agent_send": "spawn",
    "drive_start": "spawn",
    "drive_close": "spawn",
}

GIT_READ_SUBCOMMANDS: frozenset[str] = frozenset(
    {"status", "diff", "log", "show", "blame", "describe", "rev-parse", "shortlog"}
)
GIT_HYBRID_SUBCOMMANDS: frozenset[str] = frozenset({"branch", "stash", "remote", "tag"})
GIT_WRITE_SUBCOMMANDS: frozenset[str] = frozenset(
    {
        "add",
        "commit",
        "checkout",
        "switch",
        "merge",
        "rebase",
        "cherry-pick",
        "restore",
        "reset",
        "pull",
        "fetch",
        "push",
        "mv",
        "rm",
        "revert",
        "clean",
    }
)
GIT_ALL_SUBCOMMANDS: frozenset[str] = (
    GIT_READ_SUBCOMMANDS | GIT_HYBRID_SUBCOMMANDS | GIT_WRITE_SUBCOMMANDS
)

_GIT_BRANCH_MUTATING_FLAGS = frozenset(
    {
        "-d",
        "-D",
        "--delete",
        "-m",
        "-M",
        "--move",
        "-c",
        "-C",
        "--copy",
        "-f",
        "--force",
        "-u",
        "--set-upstream-to",
        "--unset-upstream",
        "--edit-description",
        "--create-reflog",
    }
)
_GIT_BRANCH_VALUE_FLAGS = frozenset(
    {
        "--merged",
        "--no-merged",
        "--contains",
        "--no-contains",
        "--points-at",
        "--sort",
        "--format",
        "--abbrev",
        "--color",
        "--column",
    }
)


# Flags that make an otherwise read-only git command run an external program.
# ``--no-textconv`` disables the filter and stays read-only.
_GIT_EXTERNAL_PROGRAM_FLAGS = frozenset({"--ext-diff", "--textconv"})


def git_output_paths(tokens: list[str]) -> list[str]:
    """Files a git invocation writes via ``--output=<p>`` or ``--output <p>``."""
    out: list[str] = []
    for i, t in enumerate(tokens):
        if t.startswith("--output="):
            out.append(t[len("--output=") :])
        elif t == "--output":
            out.append(tokens[i + 1] if i + 1 < len(tokens) else "")
    return out


def is_git_readonly(inp: dict | None) -> bool:
    """Return True iff a ``git`` tool call is purely read-only inspection."""
    if inp is None or not isinstance(inp, dict):
        return True
    sub = str(inp.get("subcommand") or "").strip().lower()
    if not sub:
        return True
    if sub in GIT_WRITE_SUBCOMMANDS:
        return False
    raw_args = str(inp.get("args") or "").strip()
    try:
        tokens = shlex.split(raw_args) if raw_args else []
    except ValueError:
        return False
    if git_output_paths(tokens) or any(t in _GIT_EXTERNAL_PROGRAM_FLAGS for t in tokens):
        return False
    if sub in GIT_READ_SUBCOMMANDS:
        return True
    if sub not in GIT_HYBRID_SUBCOMMANDS:
        return False
    if inp.get("message") or inp.get("files"):
        return False
    if sub == "stash":
        return bool(tokens) and tokens[0] in ("list", "show")
    if sub == "remote":
        if not tokens:
            return True
        if all(t in ("-v", "--verbose") for t in tokens):
            return True
        non_flags = [t for t in tokens if not t.startswith("-")]
        return bool(non_flags) and non_flags[0] in ("show", "get-url")
    if sub == "tag":
        if not tokens:
            return True
        has_list_or_verify = any(t in ("-l", "--list", "-v", "--verify") for t in tokens)
        has_mutating = any(
            t in ("-d", "--delete", "-a", "--annotate", "-s", "--sign", "-u", "--local-user", "-f", "--force", "-m", "--message")
            or t.startswith(("--message=", "--local-user="))
            for t in tokens
        )
        return has_list_or_verify and not has_mutating
    if sub == "branch":
        if not tokens:
            return True
        for t in tokens:
            if t in _GIT_BRANCH_MUTATING_FLAGS or t.startswith(("--set-upstream-to=",)):
                return False
            if t.startswith("-") and not t.startswith("--") and any(c in t[1:] for c in "dDmMcCfu"):
                return False
        if any(t in ("-l", "--list") for t in tokens):
            return True
        skip_next = False
        for t in tokens:
            if skip_next:
                skip_next = False
                continue
            if t in _GIT_BRANCH_VALUE_FLAGS:
                skip_next = True
                continue
            if t.startswith("-"):
                continue
            return False
        return True
    return False


def capability_of(name: str, inp: dict | None = None, tool_def: dict | None = None) -> str:
    """Resolve the capability of a tool call.

    Input-sensitive: ``git`` is ``read`` for inspection subcommands and ``exec``
    for mutating subcommands. Plugin tools may declare ``capability`` in their
    definition; unknown tools default to ``exec`` (fail conservative).
    """
    if name == "git" and inp is not None:
        return "read" if is_git_readonly(inp) else "exec"
    if name == "projects" and inp is not None:
        # Reading the fleet is inspection. Dispatch/deliver start turns in peer
        # processes (spawn); queue/drop/mark/task/open/close mutate fleet/task state.
        action = str(inp.get("action") or "list").lower()
        if action in ("dispatch", "deliver", "next", "review"):
            return "spawn"
        if action in ("queue", "drop", "mark", "task", "open", "close"):
            return "state"
        return "read"
    if name == "orchestrate" and inp is not None:
        # Only an *explicit* inspection action is a read. An absent action is
        # left to the static table ("spawn"), not relaxed to the handler's
        # list default: the resolver and TOOL_CAPABILITIES must agree about the
        # bare call, or ``readonly`` membership (derived from the table) and
        # plan-mode gating (derived from here) would disagree — and the failure
        # direction would be a read-only surface able to execute a DAG.
        action = str(inp.get("action") or "").lower()
        if action in ("list", "check", "show", "history"):
            return "read"
        if action:
            return "spawn"
    cap = TOOL_CAPABILITIES.get(name)
    if cap:
        return cap
    if tool_def and tool_def.get("capability") in ("read", "state", "write", "exec", "spawn"):
        return tool_def["capability"]
    return "exec"


_COMMAND_TOOLS = frozenset({"bash"})

#: Shell syntax that runs a second command or redirects output. A grant for
#: the first word never covers what follows it.
#: Tool inputs appended raw to a ``shell=True`` command. A grant for the tool
#: covers plain arguments, never a second command smuggled in through them.
_SHELL_ARG_FIELDS: dict[str, tuple[str, ...]] = {
    "test": ("args",),
    "build": ("args",),
    "run": ("args",),
    "lint": ("paths",),
}

_SHELL_CHAINING = re.compile(r"[;&|`<>\n]|\$\(")

#: Commands whose arguments are another command. Not the enforcement (that is
#: the argv-prefix rule in ``_command_allowed``); a UX guard that refuses a
#: deliberate bare-word grant (`/permissions allow time`, an allow_commands
#: entry) which would approve whatever follows (`time rm -rf ~`).
_COMMAND_WRAPPERS = frozenset(
    {
        "timeout", "env", "nice", "xargs", "sudo", "watch", "find", "ssh", "nohup", "ionice", "setsid",
        "stdbuf", "chroot", "command", "exec", "time", "flock", "script", "parallel", "busybox",
    }
)  # fmt: skip


def bare_wrapper_grant(grant: str) -> bool:
    """True when *grant* is a lone command wrapper: it would cover any command."""
    argv = _argv(grant)
    return argv is not None and len(argv) == 1 and argv[0] in _COMMAND_WRAPPERS


def _git_runs_config_program(tokens: list[str]) -> bool:
    """True for a git argv that sets config or aliases on the command line, which can name any program."""
    if not tokens or Path(tokens[0]).name != "git":
        return False
    return any(
        t == "-c" or (t.startswith("-c") and not t.startswith("--")) or t.startswith("--config-env")
        or "alias." in t or "!" in t
        for t in tokens[1:]
    )  # fmt: skip


def _argv(cmd: str) -> list[str] | None:
    """POSIX argv of *cmd*, or None when it does not tokenise (unbalanced quote)."""
    try:
        return shlex.split(cmd, posix=True)
    except ValueError:
        return None


def _summarize_call(name: str, inp: dict) -> str:
    """One-line human description of a tool call for the approval prompt."""
    if name == "bash":
        return (inp.get("command") or "")[:200]
    if name == "git":
        sub = str(inp.get("subcommand") or "").strip()
        parts = [f"git {sub}".strip()]
        if inp.get("args"):
            parts.append(str(inp["args"]).strip())
        if inp.get("message"):
            parts.append(f"-m {str(inp['message'])[:60]!r}")
        if inp.get("files"):
            fl = inp["files"] if isinstance(inp["files"], list) else [inp["files"]]
            parts.append(" ".join(str(x) for x in fl[:5]))
        return " ".join(parts)[:200]
    if name in ("build", "run", "test"):
        extra = inp.get("args") or ""
        return f"{name} {extra}".strip()
    if name == "multi_file_edit":
        paths = {e.get("path", "?") for e in (inp.get("edits") or [])}
        return "edit " + ", ".join(sorted(paths)[:5])
    if name == "finish":
        return f"finish: {(inp.get('message') or '')[:120]}"
    if name == "image_generate":
        return f"generate {inp.get('count') or 1} image(s): {(inp.get('prompt') or '')[:120]}"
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
    session_grant: str = ""


@dataclass
class PermissionManager:
    """Mode + grants + approval routing. One instance per ToolExecutor."""

    mode: str = "yolo"
    data_root: Path | None = None
    approver: Callable[[ApprovalRequest], str] | None = None
    session_grants: set[str] = field(default_factory=set)
    tool_grants: set[str] = field(default_factory=set)
    allow_tools: set[str] = field(default_factory=set)
    allow_commands: list[str] = field(default_factory=list)
    _ask_lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    @classmethod
    def from_config(cls, config: Any) -> PermissionManager:
        mode = getattr(config, "permission_mode", "yolo") or "yolo"
        if mode not in MODES:
            log.warning("unknown permission_mode %r; falling back to yolo", mode)
            mode = "yolo"
        pm = cls(mode=mode, data_root=getattr(config, "data_root", None))
        pm.reload_policy()
        if pm.mode != mode:
            # Backends and the tool executor must see the same effective policy.
            config.permission_mode = pm.mode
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
        except Exception as e:
            log.warning("permissions.yml unreadable (%s); ignoring", e)
            return
        file_mode = str(data.get("mode") or "").strip().lower()
        if file_mode in MODES:
            self.mode = file_mode
        self.allow_tools = {str(t) for t in (data.get("allow_tools") or [])}
        self.allow_commands = [str(c) for c in (data.get("allow_commands") or [])]

    def add_grant(self, grant: str) -> str:
        """``/permissions allow``: a tool name, or a command normalised to its argv."""
        grant = grant.strip()
        if grant in TOOL_CAPABILITIES:
            self.tool_grants.add(grant)
            return f"Session grant added: tool {grant}  (persist with /permissions persist)"
        if bare_wrapper_grant(grant):
            return (
                f"Refused: '{grant}' runs whatever command follows it, so a bare grant would "
                f"approve any command. Grant a fuller command, e.g. /permissions allow {grant} <cmd> ..."
            )
        argv = _argv(grant)
        if not argv:
            return f"Refused: '{grant}' does not parse as a command (unbalanced quote?)."
        grant = shlex.join(argv)
        self.session_grants.add(grant)
        return f"Session grant added: {grant}  (persist with /permissions persist)"

    def persist(self) -> str:
        """Write mode + session grants into permissions.yml (merged)."""
        path = self.policy_path
        if path is None:
            return "Error: no data_root configured; cannot persist"
        tools = set(self.allow_tools) | self.tool_grants
        commands = list(self.allow_commands)
        for g in sorted(self.session_grants):
            if bare_wrapper_grant(g):
                continue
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

    def _command_allowed(self, cmd: str) -> bool:
        cmd = cmd.strip()
        if not cmd or _SHELL_CHAINING.search(cmd):
            return False
        tokens = _argv(cmd)
        if not tokens or _git_runs_config_program(tokens):
            return False
        for grant in self.session_grants:
            approved = _argv(grant)
            if not approved or bare_wrapper_grant(grant):
                continue
            if tokens[: len(approved)] == approved:
                return True
        for prefix in self.allow_commands:
            p = prefix.strip()
            if p in _COMMAND_WRAPPERS:
                continue
            if p and (cmd == p or cmd.startswith(p + " ")):
                return True
        return False

    def check(self, name: str, inp: dict, tool_def: dict | None = None) -> tuple[str, str]:
        """Return ``(decision, capability)``; decision ∈ allow / ask / deny."""
        cap = capability_of(name, inp, tool_def)
        if self.mode == "yolo":
            return ("allow", cap)
        if cap not in GATED_CAPABILITIES:
            return ("allow", cap)
        if self.mode == "plan":
            return ("deny", cap)
        if name in self.allow_tools or name in self.tool_grants:
            extra = " ".join(str(inp.get(k) or "") for k in _SHELL_ARG_FIELDS.get(name, ()))
            if not _SHELL_CHAINING.search(extra):
                return ("allow", cap)
            return ("ask", cap)
        if name in _COMMAND_TOOLS and self._command_allowed(inp.get("command") or ""):
            return ("allow", cap)
        return ("ask", cap)

    def gate(self, name: str, inp: dict, tool_def: dict | None = None) -> str | None:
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
        if name in _COMMAND_TOOLS:
            cmd = (inp.get("command") or "").strip()
            argv = _argv(cmd)
            grant = shlex.join(argv) if argv else name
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
            (self.session_grants if name in _COMMAND_TOOLS else self.tool_grants).add(request.session_grant)
            return None
        if answer == "allow":
            return None
        return (
            f"Error: permission denied by user — tool '{name}' "
            f"({request.summary!r}). Do not retry the identical call; ask "
            "the user how to proceed or choose a different approach."
        )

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
        if self.session_grants or self.tool_grants:
            lines += ["", "Session grants (cleared on restart):"]
            lines += [f"  • tool: {g}" for g in sorted(self.tool_grants)]
            lines += [f"  • command prefix: {g}" for g in sorted(self.session_grants)]
        if self.allow_tools or self.allow_commands:
            lines += ["", f"Persistent allowlist ({self.policy_path}):"]
            lines += [f"  • tool: {t}" for t in sorted(self.allow_tools)]
            lines += [f"  • command prefix: {c}" for c in self.allow_commands]
        if self.mode == "yolo":
            lines += [
                "",
                "Note: yolo bypasses all gating — the historical default behavior, kept as a first-class mode.",
            ]
        return "\n".join(lines)
