# ryu

A minimal, terminal-based LLM coding agent. `ryu` runs an interactive
agentic loop that lets a large language model read and edit files, run shell
commands, search a codebase, manage tasks, and orchestrate sub-agents — all
from your terminal, either through a Textual TUI or a plain CLI.

> Package name: `ryu-ai` · Version: 177 · Python ≥ 3.10

## What it is

`ryu` is a tool-using agent: the model is given a set of tools (file editing,
shell, search, task management, etc.) and drives a read–act–observe loop until
the work is done. It supports multiple LLM providers, a persistent task and
memory system, multi-agent orchestration, and an autonomous "auto-driver" mode
in which one model directs another toward a goal.

## Features

- **Tool-use agent loop** — the model calls structured tools and observes their
  results. 39 built-in tools, including:
  - File editing: `multi_file_read`, `multi_file_edit`, `str_replace_based_edit_tool`, `file_overview`, `diff_files`
  - Shell & project commands: `bash`, `build`, `run`, `test`
  - Code search: `search_files`
  - Task management: `task_create`, `task_list`, `task_get`, `task_update`,
    `task_delete`, `task_complete`, `task_next`, `task_expand`, `focus_task`, `task_notes`
  - Context & memory: `context_status`, `context_evict`, `evict_file`, `compact`,
    `clear_context`, `memory`, `checkpoint`, `save`
  - Multi-agent orchestration: `agent_create`, `agent_dispatch`, `agent_send`,
    `agent_list`, `agent_get`
  - Misc: `sequence`, `update_metadata`, `set_system`, `get_user_input`, `finish`, `upgrade`
- **Multiple LLM backends** — OpenRouter, Google (Gemini), AWS Bedrock,
  Anthropic-on-AWS, and Claude Code (Claude Pro/Max subscription).
- **Two front-ends** — a Textual TUI (`ryu` / `ryu-ai`) and a CLI (`ryu-cli`).
- **Built-in editor** — tabbed, syntax-highlighted file editing inside the TUI:
  undo/redo, find, go-to-line, atomic saves that preserve CRLF, unsaved-changes
  prompts on close/quit, and automatic reload when the agent edits an open file.
- **Task system** — hierarchical tasks stored as YAML files under `.ryu/tasks/`.
- **Multi-agent orchestration** — a leader agent can create and dispatch
  sub-agents (in parallel) and they can recursively delegate further.
- **Auto-driver mode** — treat your prompt as a *goal*; a Driver agent directs a
  Worker agent across multiple rounds until the goal is met.

## Install

```bash
# Runtime install (editable)
pip install -e .

# With development tooling (pytest, ruff, mypy)
pip install -e ".[dev]"
```

Runtime dependencies: `httpx`, `openai`, `PyYAML`, `textual`, `pyperclip`.

This installs three console entry points:

| Command   | Launches                       |
|-----------|--------------------------------|
| `ryu`     | Textual TUI (`tui:main`)       |
| `ryu-ai`  | Textual TUI (`tui:main`)       |
| `ryu-cli` | CLI agent (`ryu_ai.core:main`) |

## Quickstart

Launch the interactive TUI:

```bash
ryu
```

### TUI keys

Press <kbd>F1</kbd> in the app for this list at any time.

| Key | Action |
| --- | --- |
| `ctrl+q` | Quit (prompts to save open edits) |
| `ctrl+p` | Go to file (fuzzy finder) |
| `ctrl+b` | Toggle the file tree |
| `ctrl+e` | Toggle editor / conversation |
| `ctrl+n` / `ctrl+tab` | New session / next session |
| `ctrl+,` | Settings |
| `alt+h` / `alt+l` | Narrower / wider right panel (aliases `f5` / `f6`) |
| `alt+j` / `alt+k` | Previous / next open file (aliases `f7` / `f8`) |

In the editor:

| Key | Action |
| --- | --- |
| `ctrl+s` | Save |
| `ctrl+w` | Close tab (prompts if unsaved) |
| `ctrl+f` / `f3` / `shift+f3` | Find / find next / find previous |
| `ctrl+g` | Go to line |
| `ctrl+r` | Reload from disk |
| `ctrl+z` / `ctrl+y` | Undo / redo |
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

# Run the auto-driver Worker as plain conversation (no tool execution)
ryu-cli --auto "draft a release plan" --no-tools
```

Full CLI surface (`ryu-cli --help`):

```
usage: ryu-cli [-h] [-x ...] [--auto ...] [--rounds ROUNDS] [--no-tools]

Ryu AI agent

options:
  -h, --help           show this help message and exit
  -x, --exec ...       Execute a command non-interactively and exit
  --auto, --drive ...  Auto-driver mode: treat the prompt as a GOAL; a Driver
                       agent directs a Worker agent until the goal is met
  --rounds ROUNDS      Max Driver<->Worker rounds in auto-driver mode (default 20)
  --no-tools           In auto-driver mode, run the Worker as plain
                       conversation (no tool execution)
```

## Configuration

`ryu` reads a **user config** from `~/.ryu/config.yml` (required) and an
optional **per-project config** from `./.ryu/config.yml`. Keys present in the
project config override the user config; everything else (backend, model,
credentials) is inherited from the user config.

Common config keys:

| Key            | Meaning                                                        |
|----------------|----------------------------------------------------------------|
| `backend`      | Which LLM backend to use (default: `bedrock`)                  |
| `model`        | Model name/alias (default: `anthropic.claude-sonnet-4-6`)      |
| `max_tokens`   | Max output tokens per request (must be set for API calls)      |
| `project_name` | Name of the current project                                    |
| `project_type` | Project type preset, e.g. `python`, `rust`, `node`, `go`, …    |
| `test_command` | Command used by the `test` tool                                |

Per-project agent state (tasks, context, memory, audit log) is stored under
the project's `.ryu/` directory.

Example `~/.ryu/config.yml`:

```yaml
backend: bedrock
model: anthropic.claude-sonnet-4-6
max_tokens: 8192
```

### API keys / environment variables

Credentials may be set in `~/.ryu/config.yml` or via environment variables.
The environment variables read per backend are:

- **OpenRouter:** `OPENROUTER_API_KEY` (or `openrouter_api_key` in config)
- **Google (Gemini):** `GOOGLE_API_KEY` (or `google_api_key` / `google_api_keys` in config)
- **Anthropic (AWS):** `ANTHROPIC_API_KEY`, `ANTHROPIC_WORKSPACE_ID`
  (or `anthropic_api_key` / `anthropic_workspace_id` in config)
- **AWS Bedrock:** `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_SESSION_TOKEN`,
  `AWS_DEFAULT_REGION` / `AWS_REGION`, and `BEDROCK_API_KEY` / `AWS_BEARER_TOKEN_BEDROCK`
- **Claude Code:** nothing to set — see below

### Claude Code (Pro/Max subscription)

The `claude-code` backend runs `ryu` on a Claude Pro/Max subscription instead of
metered API credit, reusing the OAuth token the Claude Code CLI already holds:

```yaml
backend: claude-code
model: opus          # opus → claude-opus-5, sonnet → claude-sonnet-5, haiku → claude-haiku-4-5
max_tokens: 16000
```

Credentials are discovered automatically, in this order:

1. `CLAUDE_CODE_OAUTH_TOKEN` — a long-lived token from `claude setup-token`
2. `~/.claude/.credentials.json` — written by `claude` after `/login`
3. the macOS Keychain (`Claude Code-credentials` service)

Expiring tokens are refreshed transparently and written back to the credential
store, so the CLI and `ryu` stay in sync. When the plan's usage window is spent,
the backend reports the reset time rather than retrying — switch with
`/backend anthropic-aws` to carry on against metered credit.

| Config key                      | Default | Meaning                                       |
|---------------------------------|---------|-----------------------------------------------|
| `claude_code_oauth_token`       | `""`    | Explicit token; overrides discovery           |
| `claude_code_credentials_path`  | `""`    | Non-standard credential file location         |
| `claude_code_write_credentials` | `true`  | Persist refreshed tokens back to the store    |

> Subscription credentials are issued for Anthropic's own clients, so driving
> them from a third-party agent sits in a grey area under the Claude consumer
> terms and is done at the account owner's risk. The `anthropic-aws` and
> `bedrock` backends remain the metered alternative.

## Supported providers

`ryu` ships these backends (in `ryu_ai/backends.py`):

- `OpenRouterBackend` — OpenRouter
- `GoogleBackend` — Google Gemini
- `BedrockBackend` — AWS Bedrock
- `AnthropicAWSBackend` — Anthropic on AWS
- `ClaudeCodeBackend` — Anthropic via a Claude Pro/Max subscription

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
