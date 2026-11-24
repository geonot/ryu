# ryu

A minimal, terminal-based LLM coding agent. `ryu` runs an interactive
agentic loop that lets a large language model read and edit files, run shell
commands, search a codebase, manage tasks, and orchestrate sub-agents — all
from your terminal, either through a Textual TUI or a plain CLI.

> Package name: `ryu-ai` · Version: 265 · Python ≥ 3.10

## What it is

`ryu` is a tool-using agent: the model is given a set of tools (file editing,
shell, search, task management, etc.) and drives a read–act–observe loop until
the work is done. It supports multiple LLM providers, a persistent task and
memory system, templated multi-agent orchestration, structured session
tracing, and an autonomous "auto-driver" mode in which one model directs
another toward a goal.

## Features

- **Tool-use agent loop** — the model calls structured tools and observes their
  results. 54 built-in tools:

  | Group | Tools |
  | --- | --- |
  | Files & editing | `multi_file_read`, `multi_file_edit`, `str_replace_based_edit_tool`, `apply_patch`, `file_overview` |
  | Search | `search_files` |
  | Shell & project | `bash`, `build`, `run`, `test` |
  | Tasks | `task_create`, `task_list`, `task_get`, `task_update`, `task_delete`, `task_complete`, `task_next`, `task_expand`, `focus_task`, `task_notes` |
  | Memory & checkpoints | `memory`, `memory_list`, `memory_get`, `checkpoint` |
  | Images | `image_generate` |
  | Context management | `context_status`, `context_evict`, `evict_file`, `compact`, `clear_context`, `effort` |
  | Multi-agent orchestration | `agent_create`, `agent_templates`, `agent_run_template`, `agent_dispatch`, `agent_collect`, `agent_send`, `agent_list`, `agent_get`, `advisory` |
  | Background drive units | `drive_start`, `drive_status`, `drive_close` |
  | Self-modification | `save`, `upgrade`, `finish` |
  | Harness | `sequence`, `set_system`, `get_user_input`, `tool_help` |

- **Multiple LLM backends** — five endpoints: `openai`, `google`, `openrouter`,
  `venice`, and `anthropic` (metered API key *or* a Claude Pro/Max
  subscription). Two wire formats total: OpenAI chat-completions and Anthropic
  Messages. Legacy OpenAI-compatible vendors (`moonshot`, `groq`, `ollama`, …)
  still resolve by name.
- **Streaming responses** — on the Anthropic backend (`api_key` or
  `subscription`) the TUI renders assistant text token-by-token as it arrives.
  Tool blocks are always taken from the final message, so `tool_use`/
  `tool_result` pairing is preserved across a streamed turn. Backends without
  streaming support fall back to a single render with no behaviour change.
- **Two front-ends** — a Textual TUI (`ryu` / `ryu-ai`) and a CLI (`ryu-cli`).
- **Built-in editor** — tabbed, syntax-highlighted file editing inside the TUI:
  undo/redo, find, go-to-line, atomic saves that preserve CRLF, unsaved-changes
  prompts on close/quit, and automatic reload when the agent edits an open file.
- **Task system** — hierarchical tasks stored as YAML files under `.ryu/tasks/`.
- **Templated multi-agent orchestration** — a leader agent can create and
  dispatch sub-agents (in parallel) from named specialist templates, and they
  can recursively delegate further.
- **Auto-driver mode** — treat your prompt as a *goal*; a Driver agent directs a
  Worker agent across multiple rounds until the goal is met. Foreground via
  `/drive` or `ryu-cli --auto`, or as concurrent background units via the
  `drive_start` / `drive_status` / `drive_close` tools.
- **Observability** — structured JSONL session traces, `/stats` aggregates,
  `/trace` wire-level envelope debugging, and a per-project tool audit log.

## Install

### One command (macOS + Linux)

```bash
./install.sh          # creates ./.venv, installs ryu, links the CLIs
./install.sh --dev    # also installs pytest / ruff / mypy
```

The script is idempotent — re-run it to upgrade an existing `.venv` in place.
It finds a Python ≥ 3.10 (preferring 3.12/3.13, since `tiktoken` has no
prebuilt wheels for 3.14 yet), builds an isolated virtualenv, and symlinks the
console commands into `~/.local/bin` (override with `RYU_BIN_DIR`, or use
`--global` for `/usr/local/bin`). If `~/.local/bin` is not on your `PATH` the
script prints the exact line to add to `~/.zshrc`.

Other helpers in the repo root:

| Script | Purpose |
|--------|---------|
| `install.sh` | Create/upgrade the venv and link the CLIs |
| `run.sh` | Launch ryu from its own venv, regardless of `PATH` |
| `uninstall.sh` | Remove the venv and symlinks (`--purge` also deletes `~/.ryu`) |
| `make_dist.sh` | Build a clean, distributable `.tar.gz` under `dist/` (`--platform macos` labels the target; the payload is pure Python and runs on both) |

### Manual install

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e .            # runtime
pip install -e ".[dev]"     # + pytest / ruff / mypy
```

Runtime dependencies: `httpx`, `openai`, `PyYAML`, `textual[syntax]`,
`pyperclip`, `tiktoken`, `anthropic`.

> **macOS note — `anthropic` is capped at `<1.0`.** The SDK is a core
> dependency because `claude-code` is the default backend in `ryu-setup`.
> anthropic 1.x re-platformed its HTTP layer onto `httpx2`, but ryu passes
> `httpx.Timeout` objects into the client, which 1.x rejects with a
> `TypeError`. `pyproject.toml` pins `anthropic>=0.40.0,<1.0`; do not relax it
> without porting `ryu_ai/backends.py` to `httpx2`.

**`tokenizers` extra.** tiktoken is now a *core* dependency (accurate token
counting is the safe default — the ~4-chars/token heuristic *under*-counts
source code by ~18% and CJK by ~47%, which causes real context overflow rather
than merely early eviction). The extra remains for compatibility with
`pip install ryu-ai[tokenizers]`.

This installs five console entry points:

| Command     | Launches                                      |
|-------------|-----------------------------------------------|
| `ryu`       | Textual TUI (`tui:main`)                      |
| `ryu-ai`    | Textual TUI (`tui:main`)                      |
| `ryu-cli`   | CLI agent (`ryu_ai.core:main`)                |
| `ryu-setup` | Interactive first-run config wizard           |
| `ryu-eval`  | Regression eval suite for the tool loop       |

## Quickstart

First run — create `~/.ryu/config.yml` and verify your credentials:

```bash
ryu-setup
```

The wizard picks a backend, prompts only for the credentials that backend
needs, and confirms them with a one-token test call. On the default
`claude-code` backend there is nothing to enter: it reuses the login the
Claude Code CLI already holds.

Then launch the TUI:

```bash
ryu
```

## Non-interactive use (pipes, hooks, CI)

Ryu is a normal UNIX citizen: it reads stdin, writes stdout, and exits with a
meaningful code.

```bash
# One-shot prompt
ryu-cli -p "explain this repo's layout"

# Read piped context — stdin is folded into the prompt
git diff | ryu-cli -p "review these changes" -q
cat error.log | ryu-cli -p "what is failing here?" -q

# Take the whole prompt from stdin
echo "summarize this" | ryu-cli -p -

# Machine-readable envelope
ryu-cli -p "fix the failing test" --format json

# Bound the work; exits 3 if the cap is hit
ryu-cli -p "refactor the parser" --max-turns 20 --max-tool-calls 50
```

### Flags

| Flag | Effect |
|---|---|
| `-p`, `--print` | Non-interactive prompt (`-` reads it from stdin) |
| `-x`, `--exec` | Same, taking the rest of argv as the prompt |
| `--format text\|json` | `json` emits a parseable result envelope |
| `--max-turns N` | Cap model round-trips |
| `--max-tool-calls N` | Cap tool executions (checked *before* running a batch) |
| `-m`, `--model` | Override the model for this run |
| `--backend` | Override the backend for this run |
| `-q`, `--quiet` | Print only the final text — pipeline-friendly |
| `--no-tools` | Pure generation, no tool access |
| `--plan` / `--gated` / `--yolo` | Permission mode |
| `--sandbox off\|jail\|docker` | Execution sandbox |

### Exit codes

| Code | Meaning |
|---:|---|
| `0` | Model finished on its own |
| `2` | Usage error (empty prompt) |
| `3` | **Step cap reached — work may be incomplete** |
| `4` | API error |
| `130` | Interrupted |

Code `3` is the one that matters for scripting: it distinguishes *finished*
from *truncated*, so a pipeline never mistakes partial work for a completed
task.

### JSON envelope

```json
{
  "stop_reason": "end_turn",
  "exit_code": 0,
  "ok": true,
  "truncated": false,
  "turns": 4,
  "tool_calls": 6,
  "tool_errors": 0,
  "cost_usd": 0.0,
  "duration_s": 18.4,
  "text": "...",
  "error": "",
  "model": "claude-opus-5",
  "backend": "claude-code"
}
```

**Non-interactive runs on the `claude-code` backend default to
`claude-opus-5`.** Unattended one-shot work — benchmarks, hooks, pipelines — is
where a wrong answer costs more than a slow one, so the default is the strongest
model rather than the cheapest. Interactive sessions keep whatever
`~/.ryu/config.yml` says. Override per run with `-m`. Note that on a fresh config
the `venice` default package makes the backend `compat`, so this per-backend
default does not fire — set `default_package: ""` or pass `-m` to reach it.

The TUI defaults to **Opus** rather than the library default (Fable): it is the
interactive, human-supervised surface, where reasoning quality dominates and
per-token cost is amortised over human think-time. Precedence is explicit — a
`model:` in `~/.ryu/config.yml` always beats the TUI default, and a model picked
in Settings (`ctrl+,`) beats both. Headless and library callers are unchanged.

### TUI keys

Press <kbd>F1</kbd> in the app for this list at any time.

| Key | Action |
| --- | --- |
| `ctrl+q` | Quit (prompts to save open edits) |
| `ctrl+p` | Go to file (fuzzy finder) |
| `ctrl+b` | Toggle the file tree |
| `ctrl+e` | Toggle editor / conversation |
| `ctrl+n` / `ctrl+tab` | New session / next session |
| `ctrl+,` | Settings (model, tool set, font, layout) |
| `alt+h` / `alt+l` | Narrower / wider right panel (aliases `f5` / `f6`) |
| `alt+j` / `alt+k` | Previous / next open file (aliases `f7` / `f8`) |
| `alt+r` | Minimise / restore the right column (alias `f9`) |

In the editor:

| Key | Action |
| --- | --- |
| `ctrl+s` | Save |
| `ctrl+w` | Close tab (prompts if unsaved) |
| `ctrl+f` / `f3` / `shift+f3` | Find / find next / find previous |
| `ctrl+g` | Go to line |
| `ctrl+r` | Reload from disk |
| `ctrl+z` / `ctrl+y` | Undo / redo (`ctrl+shift+z` also redoes) |
| `esc` | Back to the conversation (the file stays open) |

Use the CLI:

```bash
# Interactive CLI session
ryu-cli

# Execute a single instruction non-interactively and exit
ryu-cli --exec "summarize the project structure"

# Auto-driver mode: treat the prompt as a GOAL; a Driver agent directs
# a Worker agent until the goal is met
ryu-cli --auto "add a CONTRIBUTING.md describing the dev workflow"

# Cap the number of Driver<->Worker rounds (default 20)
ryu-cli --auto "refactor the config loader" --rounds 10
```

`--exec` has the short form `-x`, and `--drive` is an alias for `--auto`.
Run `ryu-cli --help` for the full surface.

## Configuration

`ryu` reads a **user config** from `~/.ryu/config.yml` (required) and an
optional **per-project config** from `./.ryu/config.yml`. Keys present in the
project config override the user config; everything else (backend, model,
credentials) is inherited from the user config.

Common config keys (defaults from the `Config` dataclass in `ryu_ai/config.py`):

| Key                       | Default         | Meaning                                                   |
|---------------------------|-----------------|-----------------------------------------------------------|
| `backend`                 | `claude-code`   | Which LLM backend to use (overridden by `default_package`) |
| `model`                   | `claude-fable-5`| Model name/alias (overridden by `default_package`)       |
| `default_package`         | `venice`        | Package applied on load — backend+provider+model+tool_set; `""` disables |
| `max_tokens`              | `16000`         | Max output tokens per request; clamped down to the model's own output ceiling |
| `max_context_token_count` | `180000`        | Fallback context window, used only when the active model's limit is unknown — otherwise the model's advertised window is the budget |
| `max_response_token_count`| `16000`         | Output tokens reserved out of the context window; clamped down to the model's output ceiling |
| `agent_dispatch_timeout`  | `60.0`          | Dispatch ceiling (s); stragglers go async, collect later  |
| `prompt_cache`            | `true`          | Use provider prompt caching where supported               |
| `dangerous_commands`      | `warn`          | Dangerous-shell-command policy: `warn` \| `block` \| `allow` |
| `tool_set`                | `max`           | Which tool set the model sees: `min` \| `coding` \| `standard` \| `orchestrator` \| `meta` \| `complete` \| `readonly` \| `max` |
| `tool_sets`               | `{}`            | User-defined tool sets from groups/tools (list, or `{extends, add, remove}`) |
| `permission_mode`         | `yolo`          | Tool approval gating: `yolo` (fully permissive, no prompts) \| `gated` (approve write/exec/spawn) \| `plan` (read-only) |
| `sandbox_mode`            | `off`           | Execution confinement: `off` (none) \| `jail` (fs jail + bwrap/seatbelt) \| `docker` (container exec) |
| `sandbox_write_roots`     | `[]`            | Extra directories writable in jail mode                   |
| `sandbox_network`         | `true`          | Allow network in jail/docker sandbox                      |
| `sandbox_docker_image`    | `python:3.12-slim` | Image used by `sandbox_mode: docker`                   |
| `image_provider`          | —               | Default vendor for `image_generate`: `venice` \| `google` \| `openrouter`. Empty = infer (model id → session backend → whichever key exists) |
| `image_model`             | —               | Default image model per provider; empty uses `venice-sd35` / `gemini-2.5-flash-image` |
| `project_name`            | —               | Name of the current project                               |
| `project_type`            | —               | Project type preset, e.g. `python`, `rust`, `node`, `go`, … |
| `build_command` / `run_command` / `test_command` | — | Commands used by the `build` / `run` / `test` tools |

Per-project agent state (tasks, context, memory, traces, audit log) is stored
under the project's `.ryu/` directory.

Example `~/.ryu/config.yml`:

```yaml
backend: claude-code
model: claude-fable-5
max_tokens: 16000
```

### API keys / environment variables

Credentials may be set in `~/.ryu/config.yml` or via environment variables.
The environment variables read per backend are:

- **OpenRouter:** `OPENROUTER_API_KEY` (or `openrouter_api_key` in config)
- **Google (Gemini):** `GOOGLE_API_KEY` (or `google_api_key` in config)
- **Anthropic:** `ANTHROPIC_API_KEY`, `ANTHROPIC_WORKSPACE_ID`
  (or `anthropic_api_key` / `anthropic_workspace_id` in config)
- **Legacy endpoints:** each endpoint's own env var (e.g. `MOONSHOT_API_KEY`,
  `DEEPSEEK_API_KEY`, `GROQ_API_KEY`, …) — `/backend list` shows live key status
- **Claude Code:** nothing to set — see below

### Claude Code (Pro/Max subscription)

The `claude-code` backend runs `ryu` on a Claude Pro/Max subscription instead of
metered API credit, reusing the OAuth token the Claude Code CLI already holds.
It was the historical default; the shipped default is now the `venice` package
(backend `compat`), so this section applies once you opt in with
`backend: claude-code` (plus `default_package: ""`) or `/backend claude-code`.
Its default model is `claude-fable-5`:

```yaml
backend: claude-code
model: fable         # fable → claude-fable-5, opus → claude-opus-5,
                     # sonnet → claude-sonnet-5, haiku → claude-haiku-4-5
max_tokens: 16000
```

Credentials are discovered automatically, in this order:

1. `CLAUDE_CODE_OAUTH_TOKEN` — a long-lived token from `claude setup-token`
2. `~/.claude/.credentials.json` — written by `claude` after `/login`
3. the macOS Keychain (`Claude Code-credentials` service)

Expiring tokens are refreshed transparently and written back to the credential
store, so the CLI and `ryu` stay in sync. When the plan's usage window is spent,
the backend reports the reset time rather than retrying — switch with
`/package fable-api` (or `/backend anthropic-aws`) to carry on against metered
credit.

| Config key                      | Default | Meaning                                       |
|---------------------------------|---------|-----------------------------------------------|
| `claude_code_oauth_token`       | `""`    | Explicit token; overrides discovery           |
| `claude_code_credentials_path`  | `""`    | Non-standard credential file location         |
| `claude_code_write_credentials` | `true`  | Persist refreshed tokens back to the store    |

> Subscription credentials are issued for Anthropic's own clients, so driving
> them from a third-party agent sits in a grey area under the Claude consumer
> terms and is done at the account owner's risk. The `anthropic-aws` and
> `bedrock` backends remain the metered alternative.

### Packages

Packages are named backend+model+routing bundles — the sane way to switch
everything at once with `/package <name>`. Built-ins:

| Package | Backend | Model | Why |
| --- | --- | --- | --- |
| `venice` | `compat` | `deepseek-v4-1-flash-1017` | **The default** (`default_package: venice`): one Venice key, no content filter, 1M-ctx DeepSeek V4.1 Flash on the `coding` surface |
| `fable` | `claude-code` | `claude-fable-5` | Mythos-class Fable on Pro/Max subscription OAuth |
| `fable-api` | `anthropic-aws` | `claude-fable-5` | Fable on metered API credit (workspace key) |
| `opus` | `anthropic-aws` | `claude-opus-4-8` | The metered workhorse |
| `claude-code` | `claude-code` | `claude-opus-5` | Subscription access on the cheaper Opus tier |
| `kimi` | `compat` | `kimi-k2-thinking` | Cheap 256K-context agentic coding (Moonshot) |
| `glm` | `compat` | `glm-4.6` | Cheapest competent tool-caller (Z.ai) |
| `deepseek` | `compat` | `deepseek-chat` | Cheap long context, off-peak discounts |
| `fast` | `compat` | `llama-3.3-70b-versatile` | Groq: sub-second first token for cheap inner calls |
| `local` | `compat` | `qwen2.5-coder:14b` | Ollama at 127.0.0.1:11434, zero cost |
| `free` | `openrouter` | ranked free model | OpenRouter free tier with `/free` failover (wired into the send path) |
| `sonnet` | `claude-code` | `claude-sonnet-4-6` | Shell + file/multifile reads + writes (`base`) |
| `deepseek-flash` | `openrouter` | `deepseek/deepseek-v4-flash-0731` | Lean coder: `base` + search, memory, tasks, sequence (`kit`) |

Define your own under `packages:` in `~/.ryu/config.yml` (same-name entries
override the built-ins). `default_package` names the package applied on load —
`venice` by default. Because it is applied unconditionally in `Ryu.__init__`, it
overrides an explicit `backend:`/`model:` in the config; set
`default_package: ""` to start on the raw config values instead.

### Tool plugins

Add your own tools without touching `tools.json` or `tools.py`. A plugin is any
importable module exposing two module-level callables:

```python
# my_tools/web_search.py


def tool_definition() -> dict:
    return {
        "name": "web_search",
        "description": "Search the web and return the top results.",
        "input_schema": {
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        },
    }


def handle(inp: dict) -> str:
    return do_search(inp["query"])
```

Register it in `~/.ryu/config.yml` or a project `.ryu/config.yml`:

```yaml
plugins:
  - my_tools.web_search
```

The module must be importable (on `PYTHONPATH` or pip-installed). On startup
Ryu imports each entry, appends its `tool_definition()` to the tool list, and
registers `handle` in the dispatch registry, so the model can call it like any
built-in — including the same pre-dispatch argument validation.

Guarantees worth knowing:

- **Plugins cannot shadow built-in tools.** A plugin named `bash` or `save` is
  rejected rather than silently overriding core behaviour.
- **A broken plugin degrades, it does not crash the agent.** Import failures,
  malformed schemas, and handler exceptions become diagnostics reported by
  `validate_tool_registry()` at startup; a handler that raises returns a normal
  `Error: ...` tool result the model can read and react to.
- **Duplicate tool names are rejected**, with the first registration winning.

### Tool sets

Ryu ships 57 tools. All of them ride in the system prompt on every turn —
**11,744 tokens** of JSON schema (measured with `tiktoken`, not `chars/4`) — and
each is a branch the model can take. That is right for a frontier model driving
a self-modifying harness and wrong for a small local model that starts
inventing tool names once the menu passes ~20 entries.

A **tool set** is a named subset, chosen with `tool_set:` in config, `/toolset
<name>` at runtime, or the Settings pane (`ctrl+,`):

| Set            | Tools | Schema | For                                                    |
|----------------|------:|-------:|--------------------------------------------------------|
| `base`         |     8 |  −85% | Shell + file/multifile reads + writes — the minimum     |
| `min`          |    10 |  −81% | Small/local/free models; edit, read, search, shell, save |
| `kit`          |    19 |  −65% | `min` + memory + task tracking + `sequence` — lean but finishes real work |
| `coding`       |    32 |  −38% | `min` + build/run/test/lint, tasks, memory, context ctl, images |
| `standard`     |    38 |  −31% | **Recommended.** `coding` + full tasks, checkpoints      |
| `orchestrator` |    42 |  −31% | Read, plan, delegate, verify — no direct editing        |
| `meta`         |    44 |  −17% | Ryu working on Ryu: adds `upgrade`/`finish`, subagents   |
| `complete`     |    54 |   −5% | Everything genuinely usable — curated, unlike `max`     |
| `readonly`     |    19 |  −74% | Inspection only; derived from permission capabilities   |
| `max`          |    57 |     — | The raw registry, including plugins (**the default**)    |

`base ⊂ min ⊂ kit ⊂ coding ⊂ standard ⊂ meta ⊂ complete ⊂ max` is a strict ladder
(enforced by test), so moving up a rung only ever adds tools.

Two boundaries are load-bearing:

- **`upgrade` and `finish` appear only from `meta` up.** Their own descriptions
  read *"after making changes to ryu itself"* — they reinstall the package. On
  any project that is not Ryu they are inert at best and destructive to invoke
  by accident, so they are not in the general coding surface.
- **`complete` is not `max`.** `max` is the raw registry; `complete` is the
  largest set you would choose on purpose, dropping `set_system` (rewrites the
  system prompt), `get_user_input` (absent non-interactively; never called by
  the model). `update_metadata` was DELETED outright at v302 on the same
  evidence: 0 calls in 5,412 audited records, an empty store, and a sibling
  (`memory`) that had absorbed the job with 142 calls.

Sizes and savings are **measured at display time** (`/toolset list`), not
hardcoded — an earlier revision documented `readonly` as 16 tools while the code
said 15, so the numbers now come from the live registry. Counts above are
against the full 57-tool registry; a running session may show one fewer, since
non-interactive runs strip `get_user_input`.

Membership in `min` is selected by **session breadth** — the share of sessions
that touch a tool at least once — not call volume. Measured over 4,335 real
calls the two rankings disagree sharply: `save` is 15th by calls but 7th by
breadth, `search_files` 5th by calls but 13th by breadth. A core set picked by
call count would include `search_files` and omit `save`, i.e. it could not
commit its own work. (`build`/`run`/`test` have zero recorded calls here only
because this repo is pure Python; they stay in `coding` because on a Rust or
npm project they are top-10.)

#### Packages select a tool set

A package already encodes *which model you are talking to*, and the right tool
surface is a function of exactly that — so packages carry a `tool_set`:

```
/package sonnet   →  model + backend + tool_set: base      (8 tools, −86%)
/package free     →  model + backend + tool_set: min       (10 tools, −82%)
/package venice   →  ...                       coding      (32 tools, −44%)
/package deepseek-flash → ...                  kit         (19 tools, −67%)
```

The frontier packages (`fable`, `opus`, `claude-code`) pin nothing and keep the
full surface. The reasoning is cost asymmetry: on a cached backend the 57-tool
block sits in the cached prefix and is nearly free, so breadth is worth it. The
free/local/cheap providers mostly ignore `cache_control`, so the same block is
billed *every turn* — and a 57-way choice measurably degrades a smaller model's
tool selection. Pairing the two makes that automatic instead of expert
knowledge. Override any time with `/toolset <name>`.

#### Tool groups

Sets are composed from **tool groups** and individual tools. A group is a named
bundle of related tool functions, referenced as `+name`:

| Group | Tools | Contents |
|-------|------:|----------|
| `+shell`     |  2 | `bash`, `job` |
| `+edit`      |  3 | `multi_file_edit`, `str_replace_based_edit_tool`, `apply_patch` |
| `+inspect`   |  5 | `multi_file_read`, `file_overview`, `search_files`, `git`, `fetch_result` |
| `+project`   |  4 | `build`, `run`, `test`, `lint` |
| `+vcs`       |  3 | `save`, `upgrade`, `finish` |
| `+tasks`     | 10 | Task tracking and planning |
| `+context`   |  6 | `clear_context`, `compact`, `context_evict`, … |
| `+knowledge` |  5 | `memory`, `memory_list`, `memory_get`, `update_metadata`, `checkpoint` |
| `+media`     |  1 | `image_generate` — paid outbound requests, saved to disk |
| `+agents`    |  9 | Subagent creation, dispatch, collection, messaging, advisories |
| `+drives`    |  3 | Supervised background auto-drive units |
| `+projects`  |  1 | Projects reachable from here: open, switch, read, dispatch, hand out tasks |
| `+workflows` |  1 | `orchestrate` — dependency-ordered workflows across commands and peers |
| `+meta`      |  4 | `sequence`, `tool_help`, `set_system`, `get_user_input` |

The groups form a **complete, disjoint cover** of the tool space (enforced by
test), so every tool has exactly one home and a newly added tool cannot be
quietly left un-grouped. Run `/toolset groups` to list them live.

**Groups are unpacked into individual tools when a set is resolved.** Nothing
downstream — the schema sent to the model, the permission gate, the capability
profile — ever sees a group. A set's capabilities are therefore exactly the
capabilities of its individual tools; a group carries no semantics of its own
beyond the members it expands to.

Define your own set from groups, tool names, or both:

```yaml
tool_set: careful
tool_sets:
  # groups and individual tools mix freely
  solo: [+shell, +edit, +inspect, memory]

  # derive from another set; add/remove also take groups
  careful:
    extends: coding
    remove: [+vcs]          # coding, but it cannot commit
    add: [+drives]
```

The prefix is `+`, not `@`, for a YAML reason worth stating: `@` is a reserved
indicator, so `[@edit]` raises a `ScannerError` and would force everyone to
quote it. `&edit` is worse — YAML reads it as an anchor and silently yields
`None`, so a typo'd group would vanish instead of failing. `+edit` parses as a
plain string unquoted in both flow and block style. An unknown group is
reported with a did-you-mean and is never treated as a tool name (which would
misattribute the error to `tools.json`). `group:edit` works as an explicit
alternative spelling.

Guarantees:

- **`bash` is never filtered out** of an actionable set, so the agent always has
  an escape hatch. `readonly` is the deliberate exception — `bash` is `exec`
  capability, and injecting it would make the set a lie.
- **Plugin tools are always kept**, whatever the set: listing a module under
  `plugins:` is more explicit intent than a preset.
- **An unknown, empty, or fully-typo'd set falls back to `max` with a warning**
  rather than silently handing the model zero tools.
- **A tool set is not a security boundary.** It changes what the model is
  *shown*, not what the dispatcher will run; a filtered tool still executes if
  something calls it anyway. For enforcement use `permission_mode` or
  `sandbox_mode`, which gate inside `exec_tool`.

## Permissions

Every tool call passes through a single capability gate in
`ToolExecutor.exec_tool` (`ryu_ai/permissions.py`). Tools are classified as
`read` / `state` / `write` / `exec` / `spawn`, and three modes decide what
runs:

| Mode | Behavior |
|---|---|
| `yolo` | Everything runs, no prompts. **The default** — the classic fully-permissive harness, kept as a first-class mode. |
| `gated` | `write`/`exec`/`spawn` tools prompt for approval (modal in the TUI, stdin in the CLI). `read`/`state` tools always run. Approve once, or grant for the session ("allow `pytest` this session"). |
| `plan` | Read-only: mutations and execution are denied outright — the agent can inspect and plan but not touch. |

Select at launch (`ryu --gated`, `ryu --plan`, `ryu --yolo`), in config
(`permission_mode:`), or live via `/permissions mode <m>`. Session grants
persist to `.ryu/permissions.yml` with `/permissions persist`; the file also
supports `allow_tools:` and `allow_commands:` (command-prefix) allowlists
that never prompt in gated mode.

Two deliberate properties: there is **no tool** for changing permission
mode — only the human-facing slash command and flags — so the agent can
never un-gate itself; and in non-interactive contexts a gated call **fails
closed** with a readable error instead of hanging. `sequence` steps and
subagent tool calls route through the same gate, so nothing bypasses it.

### Sandboxing

Orthogonal to permissions: `sandbox_mode` confines *where* approved
actions can reach (`ryu_ai/sandbox.py`, enforced at the same `exec_tool`
choke point).

| Mode | Behavior |
|---|---|
| `off` | No confinement. **The default** — zero behavior change. |
| `jail` | File-tool writes confined to project root + `.ryu` (+`sandbox_write_roots`); reads of secret material (`~/.ssh`, `~/.aws`, `~/.kube`, credential files) denied. Shell commands are kernel-confined via `bwrap` (Linux) or `sandbox-exec` (macOS) when installed — otherwise a loud notice marks the degraded path. |
| `docker` | Shell commands run in a container (`sandbox_docker_image`) with the project mounted read-write at the same path; `sandbox_network: false` cuts egress. |

Select with `--sandbox jail|docker` at launch or `/sandbox <mode>` live.
Like permissions, sandbox mode is human-only — no tool can change it.
Symlink escapes are resolved before the jail check; `apply_patch` targets
are extracted from the diff headers and jailed too.

## Slash commands

Every command is declared once in `ryu_ai/commands.py`; dispatch, help, and
tab-completion are all derived from that table, so help cannot drift from
what actually routes. Run `/help` for the grouped list, `/help <command>`
for detail, and press <kbd>Tab</kbd> to complete commands and subcommands.

Three conventions hold everywhere:

1. **Bare command shows state, argument sets it.** `/model` reports;
   `/model opus` switches.
2. **Plurals are aliases, not separate commands.** `/models` → `/model list`,
   `/backends` → `/backend list`.
3. **Verb subcommands within one namespace.** `/free refresh`,
   `/session new`, `/context evict`.

| Command | Group | Purpose |
| --- | --- | --- |
| `/session` | session | Interactive sessions — `new`, `go`, `close`, `rename` (aliases `/s`, `/sessions`) |
| `/context` | context | Window inspection and shaping — `report`, `evict`, `compact`, `clear`, `budget` |
| `/model` | model | Show/set model, plus `search`, `top`, `cheap`, `info` (aliases `/m`, `/models`) |
| `/backend` | model | Switch backend; lists auth status per backend |
| `/provider` | model | Upstream endpoint for `compat`, or vendor prefix for Bedrock |
| `/route` | model | Geo/region routing and rotation (aliases `/geo`, `/region`) |
| `/package` | model | Activate a named backend+model+routing bundle |
| `/think` | model | Reasoning effort — `off`/`low`/`medium`/`high`/`max` or a token budget |
| `/free` | free | **All** zero/near-zero-cost access: `list`, `refresh`, `use`, `cheap`, `auto`, `status`, `reset` |
| `/model rank` | model | Measured price/perf/speed ranking incl. **paid** models: `refresh`, `value`, `speed`, `price` |
| `/drive` | agent | Foreground auto-driver toward a goal |
| `/agents` | agent | Subagent and drive-unit status; `/agents show <id>` for transcripts |
| `/templates` | agent | List templated agents (built-in + user + project) (alias `/tpl`) |
| `/dispatch` | agent | Run a templated agent on a task and print its report |
| `/advisory` | agent | Cross-agent steering blackboard (alias `/adv`) |
| `/ensemble` | agent | Fan one prompt across N models and compare |
| `/project` | project | Project identity and build/run/test commands |
| `/memory` | project | Persistent memory — `list [query]` (key + summary), `get` (full data), `set`, `pin`, `clear` (deletes all, writes a backup first) |
| `/cost` | project | Spend breakdown, burn rate, cheaper-alternative comparison |
| `/credits` | project | Remaining balance on providers you hold keys for (Venice, OpenRouter) |
| `/stats` | project | Session aggregates: API latency, tokens, cache hit-rate, tool mix. `/stats tools [days N \| all \| live \| test]` for the audit-log instrument (bypass, composition, regret) |
| `/status` | system | One-screen health: backend, context, cost, tool error rate |
| `/trace` | system | Record and inspect raw request/response envelopes |
| `/danger` | system | Dangerous-shell-command policy (`allow` \| `warn` \| `block`) |
| `/toolset` | system | Show or switch the tool set; `groups` lists composable groups (aliases `/tools`, `/toolsets`) |
| `/orchestrate` | agent | Dependency-ordered workflows across projects: `run`, `check`, `list`, `show`, `history` (aliases `/orch`, `/workflow`, `/wf`) |
| `/reload` | system | Reinstall from source and restart in place |
| `/help` | system | Grouped command help; `/help <topic>` for detail |

## Templated agents

Templated agents are named, reusable specialist definitions that the model
(or you) can instantiate on demand. Eleven ship built-in
(`ryu_ai/agent_templates.py`):

| Template | Tier | Role |
| --- | --- | --- |
| `code-reviewer` | worker | Rigorous diff/code review: correctness, edge cases, style |
| `test-writer` | worker | Writes focused, deterministic tests for existing code |
| `bug-hunter` | worker | Reproduce, isolate, and fix a reported bug |
| `refactorer` | worker | Behavior-preserving restructuring with test verification |
| `doc-writer` | worker | Accurate developer docs/README synced to real code |
| `security-auditor` | worker | Audit for injection, secrets, unsafe deserialization, path traversal |
| `perf-optimizer` | worker | Measure-first performance work: profile, fix, re-measure |
| `researcher` | worker | Codebase reconnaissance: map structure, trace flows, answer questions |
| `migrator` | worker | Dependency/API migrations applied mechanically and verified |
| `fleet-orchestrator` | worker | Coordinates sibling ryu terminals: workflows, dispatch, ledger |
| `coordinator` | leader | Plans, delegates to workers, synthesizes results |

Add your own as `~/.ryu/agent_templates/<name>.yml` (user overlay) or
`.ryu/agent_templates/<name>.yml` (project overlay) with `description`,
`leader`, and `system_prompt` keys; same-name templates override built-ins.

Four entry points:

- `/templates` — list everything available
- `/dispatch <template> <task>` — one-shot run from the prompt line
- `agent_create` with a `template` argument — the model instantiates a template
- `agent_create` with a `task` argument — spawn and run in one call, returning
  the report; this is the one-call form of create-then-dispatch
- `agent_run_template` — instantiate + dispatch in one tool call; the agent
  persists afterwards for follow-ups via `agent_send`

## Many projects, one terminal

A project is a folder plus a bundle: its own `.ryu` (config, tasks, memory,
workflows, trace), its own backend and model, and its own conversation. One ryu
terminal can hold several at once, so managing ten project folders does not mean
ten terminals.

```
/open api                         # open a folder here; stay where you are
/goto api                         # switch this terminal to it, opening if needed
/start api add a /health route    # go there, write the goal as a task, run it

/projects local                   # what is open here, and which is active
/projects task api add retries    # queue a task for it without switching
```

`/goto` is the one-step verb: it resolves a known name, opens a folder ryu has
never seen, and *creates* a name that does not exist yet, then switches there.
`/open` is the same resolution without leaving the current project. `go`, `cd`
and `switch` are aliases of `/goto`.

New projects are created under one workspace directory — `workspace_dir` in
`.ryu/config.yml`, else `$RYU_WORKSPACE`, else `~/projects`:

```
/goto brand-new                   # creates $RYU_WORKSPACE/brand-new, opens it, switches
/goto ~/src/thing                 # creates it only if ~/src exists — a typo in a path
                                  # you believe is real says so rather than building it
```

A new project is scaffolded with a `.ryu/config.yml` carrying only its name;
project *type* is a guess, and a wrong guess writes a Python test command into a
Rust repo. Run `/init` there to fill the rest in from what is on disk.

`/start` keeps tabs on what it started. It reports when tasks tick over, when
the work finishes, and when a started project goes quiet with work still
outstanding. Check-ins are **transitions, not status lines** — silence means it
is working, not that it was forgotten. A project with no tasks and no goal arms
no watch at all, because a stall notice about nothing is noise.

Switching moves the whole bundle — conversation, config, model, task store,
sandbox roots and the `{{ cwd }}` substitution all follow. Sessions that share a
folder collapse into one row: switching is a project act, not a session act.

In the TUI, **alt+p** opens the projects pane, which is one roster of everything
reachable:

| Glyph | What it is | Enter |
| --- | --- | --- |
| `▸` / `·` | Open in this process, active or not | Switch this terminal to it |
| `●` | A sibling ryu terminal that answered on its control socket | Read its transcript; the prompt box dispatches to it |
| `○` | A project ryu knows whose terminal has exited | Open it here — no new process |

**alt+o** opens another project folder; **alt+t** writes a task into the selected
project without switching to it. A sibling terminal is still fully addressable,
and is still the right answer when you want work happening concurrently or on
another machine — see `dispatch` and `forward` below.

## Orchestration: workflows across projects

Work that spans projects needs a way to say "do this, then that, and only if the
first actually landed". That is what a workflow is: a dependency graph whose steps
are **either** a local command **or** a prompt handed to another project.

```yaml
# .ryu/workflows/release.yaml
steps:
  - name: plan
    project: api
    prompt: "Draft the migration plan; stop before editing."

  - name: apply
    project: web
    prompt: "Apply the migration exactly as recorded in api's plan."
    depends_on: [plan]

  - name: verify
    command: ["python3", "-m", "pytest", "-q"]
    depends_on: [apply]
    retries: 1
```

```
/orchestrate check release    # validate + print the plan, run nothing
/orchestrate run release      # execute it
/orchestrate list             # workflow files under .ryu/workflows
/orchestrate show release     # the plan, in execution order
/orchestrate history          # what was dispatched and whether it landed
```

A step is **exactly one** of `command` (an argv list, run without a shell — no
quoting rules, no injection surface) or `project` + `prompt`. Optional keys:
`depends_on`, `retries` (extra attempts), and `timeout` (seconds, command steps
only).

**Failure skips, it does not abort.** A step whose dependency did not succeed is
marked `skipped` and never runs, so a refused hand-off cannot be followed by
downstream work that confidently builds on instructions the peer never received.
Independent branches still run, so one failure does not discard work that was
not downstream of it.

**Ordering is a pure function of the graph.** Ready steps are taken
alphabetically (Kahn's algorithm over a heap), so `check` and `run` agree and a
plan is diffable across runs.

`run` from the prompt line opens the orchestration pane (files, plan, last run,
ledger) and executes command steps off the UI thread. Every dispatch step's
receipt is written to the fleet ledger, so `history` still answers "did that
land?" after the peer terminal has exited. The model reaches the same engine
through the `orchestrate` tool (`list`/`check`/`show`/`run`/`history`);
`check` and friends are classified `read`, `run` is `spawn` and is gated like any
other work that starts a turn elsewhere.

## Observability

| Surface | Where | What |
| --- | --- | --- |
| Session traces | `.ryu/trace/session_*.jsonl` | Append-only structured JSONL: `session_start`, `api_call` (duration, tokens, cost, stop reason), `tool_call` (name, duration, result size, error), and lifecycle events (`compaction`, `crashover`, `context_evict`) |
| `/stats` | in-app | Aggregates computed from the trace: API call count with p50/p95 latency, token totals, prompt-cache hit-rate, tool call counts and error rate, time per tool. `/stats tools` reads the audit log instead: bypass rate per capability, composition (segments/call, cd-prefix daily series), and intent-matched regret. `/stats effectiveness` scores the harness itself — see below |
| Effectiveness | `ryu-effectiveness`, `/stats effectiveness` | One number for "is the harness getting good work out of the model it has": cache reuse, tool-error rate, specialist adoption, context cost per action, and window headroom, combined with published weights. Joins the audit log to the trace by session id. `--save-baseline` / `--baseline` diff two harness versions; an axis it cannot measure reads `n/a` and drops out of the composite rather than scoring as zero |
| `/trace` | in-app | Wire-level envelope debugging: `trace on` records every backend call (model, system-prompt hash, cache breakpoints, exact tool schema); `trace last` / `trace dump <path>` to inspect |
| Audit log | `.ryu/audit.log` | Every tool execution with its (redacted) input and result, tagged with `session` and `origin=live\|test` |

### Audit log safety

The audit log is a complete transcript of everything the agent did, so it is
also the most likely place for a credential to land — a `git push
https://<PAT>@…` command line is enough.

- **Secrets are redacted at write time**, not read time, so the plaintext is
  never persisted. `ryu_ai/redact.py` covers GitHub/GitLab tokens, Anthropic /
  OpenAI / OpenRouter / Google / HuggingFace keys, AWS access keys, Slack and
  Stripe tokens, npm tokens, JWTs, PEM private-key blocks, `Authorization`
  headers, and `*SECRET*`/`*TOKEN*`/`*PASSWORD*`-style assignments. Each match
  becomes `<redacted:kind>`, keeping the trail legible without the value.
  Detection is pattern-based rather than entropy-based on purpose: entropy
  heuristics fire on git SHAs, UUIDs and base64 blobs, which appear constantly
  in this log.
- **The file is `0600`** and **rotates at 8 MB** to `audit.log.1`.
- **`origin=test` marks entries written under pytest**, so usage analytics
  never train on ryu's own test suite.

Logs written before this shipped still contain plaintext. Clean them once:

```bash
python scripts/redact_audit_log.py --dry-run   # report
python scripts/redact_audit_log.py             # rewrite in place, atomically
```

**Redaction is not rotation.** Any credential that appeared in a log should be
treated as disclosed and rotated at the provider.

### Measuring the harness, not the model

The benchmark question ("is this model good?") and the harness question ("is
this harness getting good work out of the model it has?") have different
answers, and only the second one is actionable here. `ryu-effectiveness`
answers the second from artifacts that already exist — no extra
instrumentation, no network, no fixtures.

```bash
ryu-effectiveness --days 7                           # current window
ryu-effectiveness --save-baseline bench/base.json    # record a version
ryu-effectiveness --baseline bench/base.json         # diff after a change
```

Five ratios, each with a published weight (`effectiveness.WEIGHTS`):

| Component | What it means | Reads well when |
| --- | --- | --- |
| `cache_hit_rate` | cached share of prompt tokens | high — the prefix is stable across turns |
| `success_rate` | `1 − tool_error_rate` | high — arguments and tool names resolve |
| `specialist_rate` | `1 − bypass_rate` | high — the offered tool is the one used |
| `convergence` | `exp(−prompt_tokens_per_tool_call / 50k)` | high — each action is cheap in context |
| `headroom` | `1 − median peak context pressure` | high — work fits in the window |

Three deliberate choices in that design:

- **A missing axis is `n/a`, not zero.** Some backends never report cache
tokens; scoring those as a 0% hit rate would look like a catastrophe no code
change could fix. Unmeasurable components drop out and the remaining weights
renormalise.
- **Windows are aligned.** Trace files accumulate for months while the audit log
is windowed in days; loading all of them measured two different periods and
produced impossible figures (88k tokens per tool call, context pressure 1.97).
Sessions are matched by session id, and only the intersection supports a ratio
that mixes tokens with tool calls.
- **Robust aggregates.** Medians across sessions, not maxima: one pathological
session pinned at a 1.0 pressure ratio made that component read `0.000` in
every configuration ever measured — a constant, not a metric.

The report ends with a `## next` block: each line names the number that
triggered it and a concrete change to try. Re-measure, diff against the
baseline, keep the change only if the score improved. Measure, act, re-measure,
diff — a metric nobody acts on is just a dashboard.

## Supported providers

`ryu` ships five backends (`ryu_ai/profiles.py`, one row each):

| Backend | Endpoint | Credential |
| --- | --- | --- |
| `venice` | Venice AI | `VENICE_API_KEY` |
| `openrouter` | OpenRouter (incl. free tier) | `OPENROUTER_API_KEY` |
| `openai` | OpenAI | `OPENAI_API_KEY` |
| `google` | Google Gemini | `GOOGLE_API_KEY` |
| `anthropic` | Anthropic Messages API | `ANTHROPIC_API_KEY` or Claude Pro/Max OAuth |

There are two implementation classes (`OpenAIBackend`, `AnthropicBackend`) and
two wire dialects. Everything that differs between OpenAI-dialect endpoints is
data: a base URL, an env var, a default model, and optional features.

Legacy endpoint names from the old `provider:` table still resolve for existing
configs — `moonshot`, `moonshot-cn`, `deepseek`, `zai`, `groq`, `cerebras`,
`nvidia`, `chutes`, `together`, `xai`, `mistral`, `ollama`, `lmstudio`, `vllm`
(`ryu_ai/profiles.py:LEGACY_ENDPOINTS`). Run `/backend list` for live key status.

### Model tiers

Anthropic tier aliases resolve per credential mode, so `/model fable` works the
same whether you are on a metered API key or a subscription:

| Alias | Model | Notes |
| --- | --- | --- |
| `fable` | Claude Fable 5 | Mythos-class, 1M context. Top-ranked on agentic coding arenas. **The default** on the subscription-backed `claude-code` backend; on metered API credit, prefer `opus` and opt into Fable per task via `/package fable-api`. |
| `opus` | Claude Opus | The metered workhorse |
| `sonnet` | Claude Sonnet | Cheaper, still tool-reliable |
| `haiku` | Claude Haiku | Cheap inner calls |

### Free and cheap access patterns

Legacy OpenAI-compatible vendors are rows, not classes: the only real
differences are base URL, key env var, and alias table — all declared in
`ryu_ai/profiles.py`. Prices are *not* maintained by hand there; `/model rank`
measures them from real API responses.

| Provider | `/package` | Why it's here |
| --- | --- | --- |
| `moonshot` (Kimi) | `kimi` | 256K context agentic coding at ~1/25 of Opus; context caching cuts repeat-prefix cost ~10×, which matters when every turn resends a large system prompt |
| `zai` (GLM) | `glm` | Cheapest competent tool-caller; the GLM Coding Plan is effectively flat-rate for a single-developer harness |
| `deepseek` | `deepseek` | Off-peak discount window (UTC 16:30–00:30) makes overnight drives very cheap |
| `groq` | `fast` | Free tier, sub-second first token — right for ryu's cheap inner calls (`task_expand`, memory consolidation) |
| `cerebras` | — | Free daily allowance, ~2000 tok/s output |
| `nvidia` (NIM) | — | Free signup credits; Nemotron variants also appear on OpenRouter's free tier at up to 1M context |
| `venice` (Venice AI) | `venice` | One key, ~124 tool-calling models with **no content filter**; privacy tiers anonymized → private → TEE → E2EE. Default `deepseek-v4-1-flash-1017` (1M ctx, $0.30/$1.20) is cheap and tool-reliable. Route via Venice *traits* (`default`, `default_code`, `most_uncensored`) to track the current best model per role |
| `ollama` / `lmstudio` / `vllm` | `local` | Zero marginal cost, zero egress. Realistic floor for ryu's full tool loop is a 14–32B coder model; below ~14B multi-tool turns degrade into malformed tool JSON |
| OpenRouter free tier | `free` | `/free refresh` benchmarks and ranks every free model; `/free auto on` fails over down the ranking on 429/5xx/empty — wired into the send path, not just a flag |
| `ollama` (terminal fallback) | `free_fallback_local` | When every cloud free model has throttled, `free_fallback_local: true` serves the turn from a local server: no rate limit, no cost, the always-available floor |

> `/free auto` is off by default. Silent model substitution is a correctness
> hazard, so it is something you opt into for unattended runs rather than
> something that happens to you. When it is on, `/free auto` and `/free status`
> distinguish **ON** from **ACTIVE** and list the blockers if it cannot run
> (wrong backend, no key, no rankings) — a failover that is silently inactive
> is the failure mode this reporting exists to prevent.
>
> Failover covers the interactive loop, subagent loops, auto-drive Driver
> turns, and the TUI streaming path. Hard errors (a 401) never fail over:
> rotating models cannot fix an invalid key. On exhaustion the ORIGINAL error
> is re-raised, not the waterfall's, because it is the more actionable one.

## Development

Install the dev extras, then run the quality gates:

```bash
pip install -e ".[dev]"

# Tests
pytest

# Lint
ruff check ryu_ai tests

# Type-check
mypy ryu_ai
```

Continuous integration (GitHub Actions) runs all three — **ruff**, **mypy**,
and **pytest** (with coverage) — on Python 3.10 and 3.12. Keep them green.

### The self-modification guardrail

`ryu` can edit and reinstall its own harness through the `save`, `upgrade`,
and `finish` tools, so the agent loop needs a way to prove it did not break
itself. That is `ryu-eval`:

```bash
ryu-eval
```

It replays scripted tool calls through the real `Ryu.send_user_message` loop
against a fake backend, asserting the `send → tool_use → tool_result → send`
protocol still holds. The suite is hermetic and offline, and runs in under a
second. `upgrade` and `finish` run it automatically — after lint and the smoke
test, before the git commit — so a change that breaks the loop cannot be
committed. Outside a repo checkout it reports a skip rather than failing, so
the guardrail only binds where the eval suite exists.

Add a scenario in `tests/eval/test_loop_evals.py` whenever you change
`core.py`, `tools.py`, or `agents.py` in a way the existing scenarios would
not catch.
