"""Declarative slash-command registry — the single source of truth.

Before this module the slash surface was a 40-branch ``if/elif`` chain in
``core.py`` plus a hand-maintained ``_cmd_help`` string that had already
drifted out of sync with reality (``/free-refresh`` documented but never
routed, ``/session``/``/sessions`` special-cased in two places, ``/models
free`` and ``/free`` doing overlapping things).

Everything about a command now lives in one :class:`Command` record:
canonical name, aliases, group, one-line summary, usage, subcommands, and
the ``Ryu`` method that implements it.  From that single table we derive:

* dispatch (:func:`resolve`)
* help, grouped and per-topic (:func:`help_text`)
* tab-completion candidates for the TUI (:func:`completions`)
* "did you mean" repair for typos (:func:`suggest`)

Design rules enforced here:

1. **One namespace per concept.**  Anything about free models is ``/free``.
   Anything about the conversation window is ``/context``.  Plurals are
   aliases that expand to ``<singular> list`` — never separate handlers.
2. **Verb-first subcommands.**  ``/free refresh``, ``/session new``,
   ``/context evict`` — consistent across every namespace.
3. **Bare command = show state.**  ``/model``, ``/backend``, ``/think`` with
   no argument always report, never mutate.
4. **Aliases are cheap, handlers are not.**  Legacy spellings survive as
   alias expansions so no muscle memory breaks.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from difflib import SequenceMatcher


@dataclass(frozen=True)
class Sub:
    """A subcommand of a namespace command."""

    name: str
    summary: str
    usage: str = ""
    aliases: tuple[str, ...] = ()


@dataclass(frozen=True)
class Command:
    """One slash command namespace."""

    name: str
    group: str
    summary: str
    handler: str
    usage: str = ""
    aliases: tuple[str, ...] = ()
    subs: tuple[Sub, ...] = ()
    detail: str = ""
    wants_progress: bool = False
    frontier: bool = False
    #: True when the command needs a turn to run (it touches the session, the
    #: backend or the project). False for a pure render of facts ryu already
    #: holds — ``/help`` reads the registry table and nothing else. Those must
    #: stay answerable while a turn is in flight: queueing a static table behind
    #: (or cancelling) live work is never what the operator meant.
    needs_turn: bool = True

    @property
    def slash(self) -> str:
        return "/" + self.name


GROUPS: list[tuple[str, str]] = [
    ("session", "Sessions & conversation"),
    ("context", "Context window"),
    ("model", "Models & routing"),
    ("free", "Free & cheap access"),
    ("agent", "Agents & autonomy"),
    ("project", "Project & memory"),
    ("system", "System"),
]


COMMANDS: list[Command] = [
    Command(
        name="session",
        group="session",
        summary="Manage top-level interactive sessions",
        handler="_cmd_session",
        usage="[list | new [name] [path] | go <id> | close [id] | rename <id> <name> | root [id] <path>]",
        aliases=("s", "sessions"),
        subs=(
            Sub("list", "Show all sessions with token counts", aliases=("ls",)),
            Sub("new", "Spawn a session and switch to it, optionally rooted at a path", "new [name] [path]", ("spawn",)),
            Sub("go", "Switch focus to a session", "go <id>", ("switch", "sw")),
            Sub("close", "Close a session (main cannot be closed)", "close [id]", ("rm", "kill")),
            Sub("rename", "Rename a session", "rename <id> <name>", ("mv",)),
            Sub("root", "Point a session at another project directory", "root [id] <path>", ("cwd", "project")),
        ),
        detail=(
            "Sessions are independent conversations sharing one process and one\n"
            "config. Each owns its own message list, context manager, undo\n"
            "history and — since the project dimension was added — its own\n"
            "project root.\n\n"
            "  /session                        the sessions, one line each\n"
            "  /session new api ~/src/api      new session rooted elsewhere\n"
            "  /session root 1 ~/src/web       move session 1 to another project\n"
            "  /session root -                 back to this terminal's project\n\n"
            "A session's root decides where its tools act: bash, finish, tasks,\n"
            "project metadata, the sandbox write roots and the {{ cwd }}\n"
            "substitution all follow it. Memory, conversations, trace and audit\n"
            "do NOT follow it — .ryu/ stays shared, so what you learn in one\n"
            "project is available in the next.\n\n"
            "TUI shortcuts: Ctrl+N new session, Ctrl+Tab cycle focus."
        ),
    ),
    Command(
        name="conversations",
        group="session",
        summary="Browse and restore saved conversations",
        handler="_cmd_conversation",
        usage="[list | restore <id> | save [name] | rename <id> <name> | delete <id> | export <id> [path] | import <path> | share <id> [path]]",
        aliases=("conversation", "conv", "convo", "history"),
        subs=(
            Sub("list", "Show saved conversations with date + summary", aliases=("ls",)),
            Sub("restore", "Load a conversation by id", "restore <id>", ("load", "open", "go")),
            Sub("save", "Archive the current conversation", "save [name]", ("new",)),
            Sub("rename", "Name a conversation", "rename <id> <name>", ("mv",)),
            Sub("delete", "Delete a conversation", "delete <id>", ("rm", "del")),
            Sub("export", "Write a conversation to a portable JSON file", "export <id> [path]", ("dump",)),
            Sub("import", "Load a conversation from an exported JSON file", "import <path>", ("file",)),
            Sub("share", "Write a readable Markdown transcript", "share <id> [path]", ("md", "markdown")),
        ),
        detail=(
            "Ryu starts every run with a FRESH conversation — prior history is\n"
            "never replayed implicitly. Past conversations are archived under\n"
            ".ryu/conversations/ and addressed by a short id.\n\n"
            "  /conversations           list them (date, age, size, summary)\n"
            "  /conversations 3         restore id 3 (shorthand)\n"
            "  /conversations save api  archive the current one under a name\n\n"
            "Restoring brings back BOTH the model's message history and the\n"
            "visible transcript, and archives the current conversation first so\n"
            "nothing is lost. In the TUI, alt+c opens the conversation picker.\n\n"
            "Sharing and moving between machines:\n"
            "  /conversations export 3 backup.json   portable archive (JSON)\n"
            "  /conversations import backup.json     add it here under a new id\n"
            "  /conversations share 3 notes.md       readable Markdown transcript\n\n"
            "Omitting the path prints the content instead of writing a file.\n"
            "Importing never overwrites an existing conversation — the archive\n"
            "gets a fresh local id, so another machine's ids cannot clash with\n"
            "yours."
        ),
    ),
    Command(
        name="context",
        group="context",
        summary="Inspect and shape the context window",
        handler="_cmd_context",
        usage="[report | evict [auto|aggressive|ultra] | compact | clear | budget]",
        aliases=("ctx", "c"),
        subs=(
            Sub("report", "Per-turn token / priority breakdown", aliases=("show", "")),
            Sub("evict", "Drop low-priority turns", "evict [auto|aggressive|ultra]"),
            Sub("compact", "Summarise and collapse the conversation"),
            Sub("clear", "Wipe history, keep config", aliases=("wipe",)),
            Sub("budget", "Show token budget and cache posture"),
        ),
        detail=(
            "Eviction targets: auto ~40% of the window, aggressive ~30%,\n"
            "ultra ~20% (emergency). Eviction preserves a protected tail and\n"
            "any files pinned by an active task, so a mid-task evict will not\n"
            "strip the files you are actively editing."
        ),
    ),
    Command(
        name="model",
        group="model",
        summary="Show or set the active model",
        handler="_cmd_model",
        usage="[<alias|id> | list | search <q> | top <cat> | cheap | info <id>]",
        aliases=("m", "models"),
        subs=(
            Sub("list", "Aliases for the current backend", aliases=("ls", "")),
            Sub("search", "Fuzzy search the model catalogue", "search <query>", ("find", "grep")),
            Sub("refresh", "Re-fetch the catalogue from the provider"),
            Sub("top", "Rank by context|output|tools|cheap|new", "top <category>"),
            Sub("cheap", "Cheapest paid models by input price", aliases=("price",)),
            Sub("info", "Full card for one model", "info <id>", ("show",)),
            Sub(
                "rank",
                "Measured price/perf/speed ranking (paid included)",
                "rank [refresh|value|speed|price]",
                ("bench",),
            ),
        ),
        detail=(
            "Aliases resolve per credential mode, so `/model opus` means the\n"
            "right thing whether you are on a metered API key, a Pro/Max\n"
            "subscription token, or an OpenAI-dialect endpoint. Switching\n"
            "backend preserves the tier alias where the target has one.\n\n"
            "Tier aliases: fable > opus > sonnet > haiku.\n"
            "`fable` is Anthropic's Mythos-class Claude Fable 5 — 1M context,\n"
            "top-ranked on agentic coding arenas, priced above Opus."
        ),
    ),
    Command(
        name="backend",
        group="model",
        summary="Show or switch the API backend",
        handler="_cmd_backend",
        usage="[<name> | list]",
        aliases=("b", "backends"),
        subs=(Sub("list", "All available backends and their auth status", aliases=("ls", "")),),
        detail=(
            "Five backends, one endpoint each:\n"
            "  venice      Venice AI (default; ~124 tool-calling models)\n"
            "  openrouter  OpenRouter, incl. the free tier and model catalogue\n"
            "  openai      OpenAI\n"
            "  google      Google Gemini (OpenAI-compatible endpoint)\n"
            "  anthropic   Anthropic Messages API\n\n"
            "`anthropic` carries two credential modes; switch with /auth.\n"
            "Legacy endpoint names (moonshot, groq, ollama, vllm, ...) still\n"
            "resolve so older configs keep working."
        ),
    ),
    Command(
        name="auth",
        group="model",
        summary="Show or switch Anthropic credential mode",
        handler="_cmd_auth",
        usage="[api_key | subscription]",
        subs=(
            Sub("api_key", "Metered per-token Anthropic API key"),
            Sub("subscription", "Claude Pro/Max OAuth usage window"),
        ),
        detail=(
            "Switch credential mode for the anthropic backend:\n"
            "  api_key        metered, per-token\n"
            "  subscription   Claude Pro/Max usage window"
        ),
    ),
    Command(
        name="provider",
        group="model",
        summary="Deprecated — providers are backends now",
        handler="_cmd_provider",
        usage="[<name> | list]",
        aliases=("p",),
        subs=(Sub("list", "Same as /backend list", aliases=("ls", "")),),
        detail=(
            "`provider` used to mean three unrelated things: a Bedrock model-ID\n"
            "vendor prefix, a compat endpoint selector, and an Anthropic\n"
            "credential mode. They are now `backend`, `backend`, and `auth`.\n\n"
            "This command forwards to /backend and will be removed."
        ),
    ),
    Command(
        name="route",
        group="model",
        summary="Deprecated — geo/region routing went with Bedrock",
        handler="_cmd_route",
        usage="[<name>]",
        aliases=("geo", "region"),
        detail=(
            "Geo and region rotation existed to spread Bedrock quota across AWS\n"
            "regions. Bedrock is gone, so there is no region axis.\n\n"
            "OpenRouter's per-request upstream preference is a different\n"
            "feature: set a `routing:` block in ~/.ryu/config.yml."
        ),
    ),
    Command(
        name="package",
        group="model",
        summary="Activate a named backend+model+routing bundle",
        handler="_cmd_package",
        usage="[<name> | list]",
        aliases=("pkg", "packages"),
        subs=(
            Sub("list", "All defined packages", aliases=("ls", "")),
            Sub("show", "Full definition of one package", "show <name>"),
        ),
        detail=(
            "Packages are the sane way to switch everything at once. Built-ins:\n"
            "  fable       Claude Fable 5, Mythos-class, 1M ctx (premium)\n"
            "  opus        Claude Opus, the default workhorse\n"
            "  claude-code Pro/Max subscription OAuth instead of metered API\n"
            "  kimi        Moonshot Kimi — cheap 1M-context agentic coding\n"
            "  glm         Z.ai GLM — cheapest competent tool-caller\n"
            "  deepseek    DeepSeek V-series — cheap long context\n"
            "  local       Ollama at 127.0.0.1:11434, zero cost\n"
            "Define your own under `packages:` in ~/.ryu/config.yml."
        ),
    ),
    Command(
        name="think",
        group="model",
        summary="Set reasoning effort / thinking budget",
        handler="_cmd_think",
        usage="[off | low | medium | high | max | <token budget>]",
        frontier=True,
        detail=(
            "Maps onto whichever knob the active backend exposes:\n"
            "  anthropic-aws / claude-code → extended thinking budget_tokens\n"
            "  openrouter / compat        → reasoning.effort (or max_tokens)\n"
            "  google                     → thinking budget\n"
            "A numeric argument is treated as an explicit token budget and\n"
            "coerced to the nearest effort level for providers that only\n"
            "accept enum levels. `off` disables thinking entirely."
        ),
    ),
    Command(
        name="free",
        group="free",
        summary="Ranked free models: list, benchmark, select, fail over",
        handler="_cmd_free",
        usage="[list [N] | refresh [force] | status | reset | use <n|id> | cheap [N] | auto [on|off]]",
        aliases=("freebie", "f"),
        wants_progress=True,
        subs=(
            Sub("list", "Ranked free-model table", "list [N]", ("ls", "table", "")),
            Sub("refresh", "Fetch + benchmark + rank all free models", "refresh [force]", ("bench", "probe")),
            Sub("status", "Session availability + blacklist state", aliases=("stat",)),
            Sub("reset", "Clear the session blacklist", aliases=("unblock",)),
            Sub("use", "Switch to a ranked free model by rank or id", "use <n|id>", ("pick", "set")),
            Sub("cheap", "Near-free paid models by $/Mtok", "cheap [N]", ("budget",)),
            Sub("auto", "Auto-failover across ranked free models", "auto [on|off]"),
        ),
        detail=(
            "One namespace for every zero/near-zero-cost access path. This\n"
            "absorbs what used to be split across `/free`, `/freebie` and\n"
            "`/models free|cheap`.\n\n"
            "`refresh` probes every free OpenRouter model with a graded\n"
            "reasoning battery and ranks by composite = quality × throughput ×\n"
            "availability; dead models are blacklisted so the next refresh\n"
            "skips them (`refresh force` re-probes everything).\n\n"
            "`auto on` installs FreebieClient in front of the backend: on a\n"
            "429/5xx/empty-completion it walks down the ranking rather than\n"
            "failing the turn. This is the mode you want for long unattended\n"
            "runs on free tiers."
        ),
    ),
    Command(
        name="drive",
        group="agent",
        summary="Auto-driver: a Driver agent steers a Worker to a goal",
        handler="_cmd_drive",
        usage="[--rounds N] <goal>",
        wants_progress=True,
        detail=(
            "Blocking foreground drive. The Driver never touches tools; it\n"
            "reads the Worker's reports and issues the next instruction, and\n"
            "terminates on goal-achieved / unreachable / round cap. A full\n"
            "transcript is written to .ryu/autodrive/<timestamp>.md.\n\n"
            "For background, non-blocking units use the drive_start /\n"
            "drive_status / drive_close tools instead — those return a handle\n"
            "immediately and let several goals run concurrently."
        ),
    ),
    Command(
        name="agents",
        group="agent",
        summary="List subagents and drive units with status",
        handler="_cmd_agents",
        usage="[list | show <id> | drives]",
        aliases=("agent",),
        frontier=True,
        subs=(
            Sub("list", "All subagents: id, tier, status, parent", aliases=("ls", "")),
            Sub("show", "Full transcript of one agent", "show <id>", ("get", "cat")),
            Sub("drives", "Live background drive units", aliases=("units",)),
        ),
    ),
    Command(
        name="projects",
        group="agent",
        summary="Every project you can reach: open here, running elsewhere, or known",
        handler="_cmd_projects",
        usage="[list | local | open <path> | go <name> | task <name> <title> | show <name> | transcript <name> [n] | dispatch <name[,name]> <prompt> | forward <name> <host> | queue <name> <prompt> | pending | deliver | history | mark [index]]",
        aliases=("fleet",),
        frontier=True,
        subs=(
            Sub("list", "Every project terminal: live state, model, task progress", aliases=("ls", "")),
            Sub("local", "Projects open in this process, and which one is active", aliases=("here",)),
            Sub("open", "Open another project here, without leaving this terminal", "open <path|name>"),
            Sub("go", "Switch this terminal to another project", "go <name|path>", ("switch", "use")),
            Sub("task", "Add a task to another project without switching to it", "task <name> <title>", ("give",)),
            Sub("show", "Full status of one project", "show <name>"),
            Sub("transcript", "Recent turns of one project", "transcript <name> [n]"),
            Sub("dispatch", "Hand a prompt to one or more projects", "dispatch <name[,name]> <prompt>"),
            Sub("forward", "Print the ssh tunnel that lets another machine reach this project", "forward <name> <host> [user]", aliases=("tunnel", "remote")),
            Sub("queue", "Park a prompt for a project that is not running yet", "queue <name> <prompt>"),
            Sub("pending", "Work still waiting for a project to come up", "pending [name]", aliases=("queued",)),
            Sub("deliver", "Send every queued item whose project is reachable now", "deliver", aliases=("flush",)),
            Sub("history", "What this project dispatched, and what actually landed", "history [n]", aliases=("log",)),
            Sub("mark", "Close an open dispatch once the work is done", "mark [index]", aliases=("done",)),
            Sub("drop", "Forget queued work for one project", "drop <name>", aliases=("unqueue",)),
        ),
        detail=(
            "A project is a folder you work in. One ryu terminal can hold\n"
            "several at once: each gets a session with its own conversation,\n"
            "config, task store and .ryu directory, and switching moves the\n"
            "whole bundle. Sibling terminals started elsewhere are still\n"
            "visible and addressable too — see ``dispatch`` and ``forward``.\n\n"
            "  /projects local                    what is open here, and which is active\n"
            "  /projects open ~/src/api           open a folder here, stay where you are\n"
            "  /projects go api                   switch this terminal to it\n"
            "  /projects task api add retries     queue a task for another project\n\n"
            "  /projects                          the whole fleet, one line each\n"
            "  /projects show api                 full status of one\n"
            "  /projects transcript api 60        its last 60 messages\n"
            "  /projects dispatch api,web fix tests\n"
            "                                     fan one instruction out\n"
            "  /projects forward api laptop.lan   ssh tunnel for another machine\n\n"
            "Dispatch is a hand-off, not a remote control: the peer runs the\n"
            "prompt as its own turn and keeps its own context. If it is\n"
            "mid-turn the prompt is folded in as steering, so nothing is\n"
            "silently dropped. A project name that matches two checkouts is\n"
            "refused rather than guessed. Dispatch to a stopped terminal is\n"
            "refused with the reason — start ryu there first.\n\n"
            "Across machines, use ``forward``: it prints the ssh command that\n"
            "exposes this terminal's socket on the other host, so SSH does the\n"
            "authenticating and no port is opened here. Do not bridge the socket\n"
            "with socat — that forwards as *your* user and voids the owner check."
        ),
    ),
    Command(
        name="orchestrate",
        group="agent",
        summary="Switch to the orchestrator and talk to it",
        handler="_cmd_orchestrate",
        usage="[message]",
        aliases=("orch",),
        frontier=True,
        detail=(
            "Switches this terminal to the orchestrator's own project\n"
            "(~/.ryu/orchestration, created on first use): its conversation,\n"
            "tasks, agents and memory, separate from every checkout. Anything\n"
            "after the command is sent to the orchestrator as a message.\n"
            "\n"
            "  /orchestrate                     go to the orchestrator\n"
            "  /orchestrate ship the release    go there and ask it\n"
            "\n"
            "Workflows (dependency-ordered commands and project hand-offs) are\n"
            "the orchestrator's `orchestrate` tool; ask it to list, check or run one."
        ),
    ),
    Command(
        name="templates",
        group="agent",
        summary="List templated agents (built-in + user + project)",
        handler="_cmd_templates",
        aliases=("tpl",),
        detail=(
            "Templated agents are named, reusable specialist definitions\n"
            "(code-reviewer, test-writer, bug-hunter, coordinator, …).\n"
            "Add your own as ~/.ryu/agent_templates/<name>.yml or\n"
            ".ryu/agent_templates/<name>.yml (description, leader,\n"
            "system_prompt). Run one with /dispatch <name> <task>."
        ),
    ),
    Command(
        name="dispatch",
        group="agent",
        summary="Run a templated agent on a task and print its report",
        handler="_cmd_dispatch",
        usage="<template> <task>",
        wants_progress=True,
        detail=(
            "One-shot templated dispatch from the prompt line: instantiates\n"
            "the named template (see /templates) and runs the task on it,\n"
            "blocking until the agent reports. The agent persists afterwards\n"
            "— inspect with /agents show <id>, continue via the model's\n"
            "agent_send tool."
        ),
    ),
    Command(
        name="advisory",
        group="agent",
        summary="Post a steering advisory visible to every active agent",
        handler="_cmd_advisory",
        usage="[<text> | clear]",
        aliases=("adv",),
        detail=(
            "A token-bounded shared blackboard. Post before churny work —\n"
            "rebuilds, cache wipes, mass edits — so peer agents do not read\n"
            "the resulting weirdness as breakage."
        ),
    ),
    Command(
        name="ensemble",
        group="agent",
        summary="Fan one prompt out to N models and diff the answers",
        handler="_cmd_ensemble",
        usage="[--models a,b,c] <prompt>",
        frontier=True,
        wants_progress=True,
        detail=(
            "Parallel single-turn sampling across models for cheap consensus\n"
            "checks: three cheap models agreeing is often worth more than one\n"
            "expensive model asserting. Runs tool-free, so it is safe and\n"
            "side-effect free. Defaults to the models in the `ensemble`\n"
            "config key, else the top-3 free ranked models."
        ),
    ),
    Command(
        name="open",
        group="project",
        summary="Open a project in this terminal, without leaving the current one",
        handler="_cmd_open",
        usage="<path|name>",
        aliases=("o",),
        detail=(
            "Opens a project alongside the one you are on: it gets its own\n"
            "session, config, task store and .ryu, and the terminal stays put.\n"
            "Re-opening a folder that is already open reuses its session.\n\n"
            "A name ryu does not know is created under the workspace directory\n"
            "(config `workspace_dir`, else $RYU_WORKSPACE, else ~/projects).\n"
            "A path is only created where its parent already exists — a typo in\n"
            "a path you believe is real should say so, not quietly build it.\n\n"
            "  /open api                 open ./api here, stay on this project\n"
            "  /open ~/src/web           open an absolute path\n"
            "  /open brand-new           create it in the workspace, then open\n\n"
            "To actually move the terminal there, use /goto."
        ),
    ),
    Command(
        name="goto",
        group="project",
        summary="Switch this terminal to a project, opening or creating it as needed",
        handler="_cmd_goto",
        usage="<path|name>",
        aliases=("go", "cd", "switch"),
        detail=(
            "The one-step version of \"work on that project instead\": if it is\n"
            "not open here it is opened, and if it does not exist it is created\n"
            "under the workspace directory — then the terminal is switched to\n"
            "it. Name resolution is exact, then unique prefix; a name matching\n"
            "two checkouts is refused rather than guessed.\n\n"
            "A path is created only where its parent exists. A bare name is\n"
            "created as a directory under the workspace root.\n\n"
            "  /goto api                 switch to the project called api\n"
            "  /goto ~/src/web           switch to a folder, opening it here\n"
            "  /goto brand-new           create, open, and switch in one step\n\n"
            "Everything moves with the switch: config, backend, .ryu, memory,\n"
            "tasks and the tool roots. /open is the same thing without leaving."
        ),
    ),
    Command(
        name="close",
        group="project",
        summary="Close a project and return to the orchestrator",
        handler="_cmd_close",
        usage="[project]",
        detail=(
            "Inside a project, /close closes it and puts you back on the\n"
            "orchestrator. From the orchestrator, /close <project> closes that\n"
            "one. Its conversation is archived to the project's own .ryu first.\n"
            "A project mid-turn is refused; the orchestrator cannot be closed."
        ),
    ),
    Command(
        name="start",
        group="project",
        summary="Go to a project, put it to work on a goal, and keep checking in on it",
        handler="_cmd_start",
        usage="<path|name> [goal]",
        detail=(
            "Moves the terminal to the project (creating it if it is unknown),\n"
            "records the goal as a task so progress is countable, then runs the\n"
            "turn. While it works, this terminal keeps tabs: it reports when\n"
            "tasks tick over, when the work finishes, and when a started\n"
            "project goes quiet with work still outstanding.\n\n"
            "  /start api                 go to api and begin on its next task\n"
            "  /start web add a /health route\n"
            "  /start brand-new build the scaffold\n\n"
            "Check-ins are transitions, not a status line — silence means it is\n"
            "working, not that it was forgotten."
        ),
    ),
    Command(
        name="project",
        group="project",
        summary="Project identity, subprojects, and effective build/run/test/lint commands",
        handler="_cmd_project",
        usage="[show | type <t> | set <key> <value>]",
        aliases=("proj",),
    ),
    Command(
        name="build",
        group="project",
        summary="Run the project's build command (optionally for a subproject target)",
        handler="_cmd_build",
        usage="[target | -t <target>] [args...]",
    ),
    Command(
        name="test",
        group="project",
        summary="Run the project's test command with summary output",
        handler="_cmd_test",
        usage="[target | -t <target>] [--raw] [args...]",
    ),
    Command(
        name="run",
        group="project",
        summary="Run the project's run command (optionally for a subproject target)",
        handler="_cmd_run",
        usage="[target | -t <target>] [args...]",
    ),
    Command(
        name="lint",
        group="project",
        summary="Run the project's linter with grouped summary output",
        handler="_cmd_lint",
        usage="[target | -t <target>] [--fix] [paths...]",
    ),
    Command(
        name="init",
        group="project",
        summary="Scan the repo; write a project system prompt, config, and evidenced tasks",
        handler="_cmd_init",
        usage="[--analyze] [--force] [--no-tasks] [focus text]",
        aliases=("initialize", "initialise"),
        wants_progress=True,
        detail=(
            "Deterministic scan (markers, layout, manifest, README, git) feeds one\n"
            "model call that returns a project-specific prompt plus tasks grounded in\n"
            "the scan. --analyze adds a structural inspection: source layout by dir,\n"
            "largest files, entry points, modules with no matching test, and AST\n"
            "overviews of central files (~14k chars, no extra model calls).\n"
            "Writes .ryu/system_prompt.txt and fills project_name/type in\n"
            ".ryu/config.yml only if absent. Tool-use rules are NOT baked in — they\n"
            "are generated from the active tool set every turn. Refuses to overwrite\n"
            "an existing prompt without --force."
        ),
    ),
    Command(
        name="reset",
        group="project",
        summary="Delete ryu project state: tasks, memory, prompt, context, logs, config",
        handler="_cmd_reset",
        usage="[confirm] [--no-logs] [--no-config] [--no-backup]",
        detail=(
            "Bare /reset is a dry run listing what would go. `/reset confirm`\n"
            "deletes tasks/, memory.json, system_prompt.txt, system_mode.txt,\n"
            "metadata.json, context/, conversations/, scrollback/, checkpoints/,\n"
            "agents/, trace/, audit.log, config.yml, permissions.yml — after\n"
            "writing a tar.gz to .ryu/backups/ (never deleted).\n"
            "--no-logs keeps trace/ + audit.log; --no-config keeps config.yml +\n"
            "permissions.yml. User config in ~/.ryu is never touched."
        ),
    ),
    Command(
        name="memory",
        group="project",
        summary="Persistent knowledge store",
        handler="_cmd_memory",
        usage="[list [query] | get <k> | set <k>=<data> | pin <k> | delete <k> | clear]",
        aliases=("mem",),
        subs=(
            Sub("list", "Key + summary index; optional relevance query", "list [query]", ("ls", "", "search", "find")),
            Sub("get", "Full data for one entry", "get <key>"),
            Sub("set", "Write an entry (summary derived from first line)", "set <key>=<data>"),
            Sub("pin", "List an entry first", "pin <key>"),
            Sub("unpin", "Remove the pin", "unpin <key>"),
            Sub("delete", "Remove an entry", "delete <key>", ("rm", "del")),
            Sub("clear", "Delete all memories (auto-backup written first)", "clear"),
        ),
        detail=(
            "Entries are typed (decision | pitfall | convention | glossary |\n"
            "preference | fact | summary | todo). Only the most salient and\n"
            "query-relevant subset is injected into the system prompt under a\n"
            "token budget; everything else stays on disk until `search`\n"
            "recalls it."
        ),
    ),
    Command(
        name="cost",
        group="project",
        summary="Spend breakdown for this session",
        handler="_cmd_cost",
        usage="[show | reset | rate]",
        frontier=True,
        detail=(
            "Per-model token and dollar accounting including cache-read and\n"
            "cache-write tiers, plus an effective $/turn burn rate and a\n"
            "projection to context exhaustion. `rate` shows the marginal cost\n"
            "of the current model versus the cheapest alternative that still\n"
            "supports tool use."
        ),
    ),
    Command(
        name="credits",
        group="project",
        summary="Remaining balance on endpoints you hold keys for",
        handler="_cmd_credits",
        usage="[venice | openrouter | all]",
        detail=(
            "Queries the live balance endpoints of Venice AI and OpenRouter.\n"
            "Bare /credits shows every endpoint with a key; pass a name to\n"
            "query just one. Keys resolve the way the backends resolve them\n"
            "(compat_api_keys in ~/.ryu/config.yml, then the endpoint env\n"
            "var) and travel only in the Authorization header, so output is\n"
            "safe to audit-log. Missing keys, auth failures and network\n"
            "errors are reported as text — safe to run offline.\n\n"
            "Other endpoints (Anthropic, OpenAI, Google) expose no public\n"
            "balance endpoint, so they do not appear here."
        ),
    ),
    Command(
        name="stats",
        group="project",
        summary="Session aggregates, or tool-selection telemetry",
        handler="_cmd_stats",
        usage="[tools [days N | all | live | test] | effectiveness [days N | all]]",
        subs=(
            Sub("tools", "Audit-log instrument: bypass, composition, regret", "tools [days N]"),
            Sub("effectiveness", "How well the harness is getting work out of the model", "effectiveness [days N]"),
        ),
        detail=(
            "Computed from the structured JSONL session trace\n"
            "(.ryu/trace/session_*.jsonl): API call count with p50/p95\n"
            "latency, token totals, prompt-cache hit-rate, tool call counts\n"
            "and error rate, time spent per tool, and lifecycle events.\n\n"
            "`/stats tools` switches to the audit-log instrument and answers a\n"
            "different question: when the model reached for the shell instead\n"
            "of a specialist tool, what did it actually do?\n\n"
            "`/stats effectiveness` scores the harness itself: cache reuse,\n"
            "tool-error rate, specialist adoption, context cost per action and\n"
            "window headroom, combined into one number you can diff against a\n"
            "saved baseline. It states its own weights, and an axis it cannot\n"
            "measure is reported as n/a rather than scored as zero.\n\n"
            "Every table states its WINDOW, and the default is NOT all-time.\n"
            "The audit log is a longitudinal record of a harness that changed\n"
            "underneath it: a lifetime cd-prefix rate of 38.1% once justified\n"
            "re-fixing a problem v286 had already solved, while the daily\n"
            "series showed 87.0% -> 63.1% -> 25.3%. Read the per-day series,\n"
            "not the aggregate.\n\n"
            "Bypass is classified per SEGMENT of a chained command (~72% of\n"
            "bash calls are chains). Regret requires an intent match, so\n"
            "legitimate edit-then-test pairs are not counted."
        ),
    ),
    Command(
        name="status",
        group="system",
        summary="One-screen health: backend, context, cost, tool error rate",
        handler="_cmd_status",
        usage="",
        aliases=("st",),
    ),
    Command(
        name="trace",
        group="system",
        summary="Inspect raw request/response envelopes",
        handler="_cmd_trace",
        usage="[on | off | last [n] | dump <path>]",
        frontier=True,
        detail=(
            "The debugging tool the harness was missing. `trace on` records\n"
            "every backend call — model, system-prompt hash, cache breakpoint\n"
            "positions, token usage, latency, and the exact tool schema sent —\n"
            "into a ring buffer. `trace last` prints the most recent, `trace\n"
            "dump` writes JSONL for offline diffing. Use it when the model\n"
            "starts behaving differently after a context edit and you need to\n"
            "prove what actually changed on the wire."
        ),
    ),
    Command(
        name="danger",
        group="system",
        summary="Dangerous-shell-command policy",
        handler="_cmd_danger",
        usage="[allow | warn | block]",
    ),
    Command(
        name="sandbox",
        group="system",
        summary="Execution sandbox mode (off | jail | docker)",
        handler="_cmd_sandbox",
        usage="[off | jail | docker]",
        detail=(
            "Execution confinement. Modes:\n"
            "  off    — no confinement (the classic fully permissive\n"
            "           harness; the default)\n"
            "  jail   — file-tool writes confined to project + .ryu, secret\n"
            "           reads (~/.ssh, ~/.aws, …) denied; bash wrapped via\n"
            "           bwrap (Linux) / sandbox-exec (macOS) when installed\n"
            "  docker — bash commands run in a container with the project\n"
            "           mounted; strongest isolation\n"
            "\n"
            "Human-only: there is no tool for this, so the agent cannot\n"
            "un-sandbox itself. Config: sandbox_mode, sandbox_write_roots,\n"
            "sandbox_network, sandbox_docker_image."
        ),
    ),
    Command(
        name="toolset",
        group="system",
        summary="Show or switch the active tool set",
        handler="_cmd_toolset",
        usage="[<name> | list | groups | show [name]]",
        aliases=("tools", "toolsets"),
        subs=(
            Sub("list", "Show every named set with size and description", aliases=("ls", "")),
            Sub("groups", "List composable tool groups and their members", aliases=("group",)),
            Sub("show", "List the members of a set, by group", usage="show [name]"),
        ),
        detail=(
            "A tool set is the slice of the tool space the model is shown.\n"
            "Built-ins, as a ladder (each adds to the one before):\n"
            "  base < min < kit < coding < standard < meta < complete < max\n"
            "plus readonly (inspection only) and orchestrator (plan/delegate).\n"
            "`coding` is the default single-agent surface; orchestration tools\n"
            "(subagents, drives, fleet, workflows) live in `orchestrator`,\n"
            "`complete`, and `max`. Sizes are measured live — /toolset list.\n"
            "\n"
            "Packages carry a tool set too: /package free also selects `min`,\n"
            "since picking a cheap uncached model is picking a surface.\n"
            "\n"
            "Sets are composed from TOOL GROUPS and individual tools. A\n"
            "group is a named bundle of related tools, written +name:\n"
            "  +shell +edit +inspect +project +vcs +tasks\n"
            "  +context +knowledge +agents +drives +projects +meta\n"
            "Groups are unpacked into individual tools when the set is\n"
            "resolved, so a set's capabilities are exactly the capabilities\n"
            "of its tools — a group carries no semantics of its own.\n"
            "\n"
            "Membership in `min` is chosen by session breadth, not call\n"
            "volume: a tool used twice in every session outranks one used\n"
            "200 times in a single atypical session.\n"
            "\n"
            "`bash` can never be filtered out of an actionable set, and\n"
            "plugin tools are always kept. Define your own under\n"
            "`tool_sets:` in config.yml — a list of groups/tools, or\n"
            "{extends, add, remove}, where add/remove also take groups."
        ),
    ),
    Command(
        name="permissions",
        group="system",
        summary="Tool permission mode and allowlists",
        handler="_cmd_permissions",
        usage="[mode yolo|gated|plan] [allow <tool-or-cmd>] [revoke <grant>] [persist]",
        aliases=("perms", "perm"),
        subs=(
            Sub("mode", "set the permission mode", usage="mode <yolo|gated|plan>"),
            Sub("allow", "grant a tool or command prefix for this session", usage="allow <tool-or-command>"),
            Sub("revoke", "remove a session grant", usage="revoke <grant>"),
            Sub("persist", "write mode + grants to .ryu/permissions.yml"),
        ),
        detail=(
            "Capability-gated tool approval. Modes:\n"
            "  yolo   — everything runs, no prompts (the classic fully\n"
            "           permissive harness; the default — kept first-class)\n"
            "  gated  — write/exec/spawn tools prompt for approval;\n"
            "           read/state tools always run\n"
            "  plan   — read-only: mutations and exec are denied outright\n"
            "\n"
            "Deliberately human-only: there is no tool for this, so the\n"
            "agent can never un-gate itself. Session grants clear on\n"
            "restart; `persist` writes them to .ryu/permissions.yml."
        ),
    ),
    Command(
        name="reload",
        group="system",
        summary="Reinstall ryu from source and restart in place",
        handler="_cmd_reload",
        usage="",
        detail=(
            "pip install -e . then os.execv. This is the self-hosting loop's\n"
            "commit point: the agent edits its own harness, /reload swaps the\n"
            "running process for the edited one, and the conversation resumes."
        ),
    ),
    Command(
        name="update",
        group="system",
        summary="Upgrade ryu to the latest release (or check for one)",
        handler="_cmd_update",
        usage="[check]",
        wants_progress=True,
        subs=(Sub("check", "Report whether a newer version exists; install nothing"),),
        detail=(
            "Detects how ryu was installed and upgrades the same way: pip, uv\n"
            "or pipx against PyPI, or for an editable git checkout a fast-forward\n"
            "pull plus pip install -e . (refused when the tree has uncommitted\n"
            "changes). Restart ryu afterwards to run the new code."
        ),
    ),
    Command(
        name="help",
        group="system",
        summary="Grouped command help; `/help <topic>` for detail",
        handler="_cmd_help",
        usage="[<command> | all | frontier]",
        aliases=("h", "?"),
        needs_turn=False,
    ),
]


ALIAS_EXPANSIONS: dict[str, str] = {
    "models": "model list",
    "backends": "backend list",
    "packages": "package list",
    "sessions": "session list",
    "freebie": "free status",
    "geo": "route geo",
    "region": "route region",
    "clear": "context clear",
    "compact": "context compact",
    "evict": "context evict",
    "new": "session new",
    "agent": "agents",
}

NORMALISERS: list[tuple[tuple[str, ...], str]] = [
    (("model", "list", "free"), "free list"),
    (("model", "free"), "free list"),
    (("model", "list", "cheap"), "free cheap"),
    (("model", "cheap"), "free cheap"),
    (("model", "list", "price"), "free cheap"),
]


def _build_index() -> dict[str, Command]:
    idx: dict[str, Command] = {}
    for cmd in COMMANDS:
        idx[cmd.name] = cmd
        for a in cmd.aliases:
            idx.setdefault(a, cmd)
    return idx


_INDEX: dict[str, Command] = _build_index()


def all_names() -> list[str]:
    """Every accepted token (canonical names + aliases), sorted."""
    return sorted(_INDEX)


def get(name: str) -> Command | None:
    return _INDEX.get(name.lstrip("/").lower())


def require(name: str) -> Command:
    """The registered command *name*; a missing one is a registry bug, not user input."""
    cmd = get(name)
    if cmd is None:
        raise KeyError(f"command /{name} is not registered")
    return cmd


def is_command(text: str) -> bool:
    return text.strip().startswith("/")


@dataclass
class Resolution:
    """The outcome of parsing a slash line."""

    command: Command | None = None
    arg: str = ""
    token: str = ""
    suggestions: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.command is not None


def resolve(text: str) -> Resolution:
    """Parse a raw ``/…`` line into a command plus its argument string.

    Applies alias expansion and cross-namespace normalisation, so the caller
    only ever sees canonical commands.
    """
    raw = text.strip()
    if not raw.startswith("/"):
        return Resolution(token=raw)
    parts = raw[1:].split()
    if not parts:
        return Resolution(token="")
    token = parts[0].lower()
    rest = parts[1:]

    head = token
    if head in ALIAS_EXPANSIONS:
        expanded = ALIAS_EXPANSIONS[head].split()
        words = expanded + rest
    else:
        words = [head] + rest

    for prefix, replacement in NORMALISERS:
        if tuple(w.lower() for w in words[: len(prefix)]) == prefix:
            words = replacement.split() + words[len(prefix) :]
            break

    cmd = _INDEX.get(words[0].lower())
    if cmd is None:
        return Resolution(token=token, suggestions=suggest(token))
    return Resolution(command=cmd, arg=" ".join(words[1:]).strip(), token=token)


def resolve_sub(cmd: Command, arg: str) -> tuple[str, str]:
    """Split ``arg`` into a canonical subcommand name and its remainder.

    Subcommand aliases are folded to their canonical name. When the first
    word matches no subcommand, the empty-name default sub is returned (if
    the command declares one) and the whole argument is passed through — so
    ``/model opus`` still means "set model to opus".
    """
    words = arg.split(None, 1)
    if not words:
        return "", ""
    first = words[0].lower()
    remainder = words[1].strip() if len(words) > 1 else ""
    for sub in cmd.subs:
        if first == sub.name or first in sub.aliases:
            return sub.name, remainder
    return "", arg


def suggest(token: str, limit: int = 3, cutoff: float = 0.5) -> list[str]:
    """Fuzzy "did you mean" over command names and aliases."""
    token = token.lower().lstrip("/")
    if not token:
        return []
    scored: list[tuple[float, str]] = []
    for name, cmd in _INDEX.items():
        canonical = cmd.name
        ratio = SequenceMatcher(None, token, name).ratio()
        if name.startswith(token):
            ratio = max(ratio, 0.9)
        if token in name:
            ratio = max(ratio, 0.75)
        if ratio >= cutoff:
            scored.append((ratio, canonical))
    for name in ALIAS_EXPANSIONS:
        if name in _INDEX:
            continue
        ratio = SequenceMatcher(None, token, name).ratio()
        if name.startswith(token):
            ratio = max(ratio, 0.9)
        if ratio >= cutoff:
            scored.append((ratio, name))
    best: dict[str, float] = {}
    for ratio, canonical in scored:
        best[canonical] = max(best.get(canonical, 0.0), ratio)
    ranked = sorted(best.items(), key=lambda kv: (-kv[1], kv[0]))
    return ["/" + n for n, _ in ranked[:limit]]


def completions(prefix: str, limit: int = 12) -> list[tuple[str, str]]:
    """Completion candidates for a partial slash line.

    Returns ``(insertion, summary)`` pairs. Completes the command token when
    the line has no space yet, otherwise completes subcommands of the
    already-typed command.
    """
    raw = prefix.strip()
    if not raw.startswith("/"):
        return []
    body = raw[1:]
    if " " not in body:
        token = body.lower()
        out: list[tuple[str, str]] = []
        seen: set[str] = set()
        for name in sorted(_INDEX):
            cmd = _INDEX[name]
            if cmd.name in seen:
                continue
            if name.startswith(token) or cmd.name.startswith(token):
                seen.add(cmd.name)
                mark = "✦ " if cmd.frontier else ""
                out.append((cmd.slash + " ", mark + cmd.summary))
        for name, expansion in sorted(ALIAS_EXPANSIONS.items()):
            if name not in _INDEX and name.startswith(token):
                out.append((f"/{name} ", f"= /{expansion}"))
        return out[:limit]

    head, _, tail = body.partition(" ")
    parent = _INDEX.get(head.lower())
    if parent is None:
        return []
    sub_prefix = tail.strip().lower()
    if " " in tail.strip():
        return []
    out = []
    for sub in parent.subs:
        if not sub.name:
            continue
        if sub.name.startswith(sub_prefix):
            out.append((f"/{parent.name} {sub.name} ", sub.summary))
    return out[:limit]


_GROUP_TITLES = dict(GROUPS)


def _group_order(group: str) -> int:
    for i, (name, _) in enumerate(GROUPS):
        if name == group:
            return i
    return len(GROUPS)


def help_text(topic: str = "") -> str:
    """Grouped overview, or full detail for one command."""
    topic = topic.strip().lstrip("/").lower()

    if topic and topic not in ("all", "frontier"):
        cmd = _INDEX.get(topic)
        if cmd is None:
            hints = suggest(topic)
            hint = f"  Did you mean: {', '.join(hints)}" if hints else ""
            return f"No command '/{topic}'.\n{hint}".rstrip()
        return _command_detail(cmd)

    show_all = topic == "all"
    frontier_only = topic == "frontier"

    lines: list[str] = []
    if frontier_only:
        lines.append("Frontier commands (newer, experimental):")
    else:
        lines.append("Ryu slash commands — `/help <command>` for detail.")
    lines.append("")

    by_group: dict[str, list[Command]] = {}
    for cmd in COMMANDS:
        if frontier_only and not cmd.frontier:
            continue
        by_group.setdefault(cmd.group, []).append(cmd)

    for group in sorted(by_group, key=_group_order):
        cmds = by_group[group]
        lines.append(f"{_GROUP_TITLES.get(group, group).upper()}")
        for cmd in cmds:
            mark = "✦" if cmd.frontier else " "
            lines.append(f" {mark} {cmd.slash:<12} {cmd.summary}")
            if show_all and cmd.subs:
                for sub in cmd.subs:
                    if not sub.name:
                        continue
                    lines.append(f"      {sub.name:<10} {sub.summary}")
        lines.append("")

    lines.append("Conventions: bare command shows state; plurals are aliases")
    lines.append("(`/models` → `/model list`); every namespace takes verb")
    lines.append("subcommands (`/free refresh`, `/session new`, `/context evict`).")
    lines.append("Tab completes commands and subcommands; Ctrl+K opens the palette.")
    return "\n".join(lines).rstrip()


def _command_detail(cmd: Command) -> str:
    lines = [f"{cmd.slash}  —  {cmd.summary}"]
    if cmd.usage:
        lines.append(f"Usage:   {cmd.slash} {cmd.usage}")
    if cmd.aliases:
        lines.append("Aliases: " + ", ".join("/" + a for a in cmd.aliases))
    lines.append(f"Group:   {_GROUP_TITLES.get(cmd.group, cmd.group)}")
    if cmd.subs:
        lines.append("")
        lines.append("Subcommands:")
        for sub in cmd.subs:
            if not sub.name:
                continue
            usage = sub.usage or sub.name
            alias = f"  (alias: {', '.join(a for a in sub.aliases if a)})" if any(sub.aliases) else ""
            lines.append(f"  {usage:<28} {sub.summary}{alias}")
    if cmd.detail:
        lines.append("")
        lines.append(cmd.detail)
    return "\n".join(lines)
