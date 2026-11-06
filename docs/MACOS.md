# Running ryu on macOS

Works on both Apple Silicon (arm64) and Intel (x86_64). No compiled artifacts —
the same source tree runs on macOS and Linux.

## 1. Get Python

macOS ships a Python, but its version and `pip` behaviour vary. Install a known
good interpreter:

```bash
brew install python@3.13
```

Python ≥ 3.10 is required. Prefer **3.12 or 3.13**: `tiktoken` has no prebuilt
wheel for 3.14 yet, so on 3.14 pip may try to build it from source.

## 2. Install

From the unpacked archive (or a git clone):

```bash
./install.sh
```

This creates `./.venv`, installs ryu and its dependencies, and symlinks six
commands into `~/.local/bin`:

| Command | What it does |
|---------|--------------|
| `ryu` / `ryu-ai` | Textual TUI |
| `ryu-cli` | non-interactive CLI (pipes, CI, hooks) |
| `ryu-setup` | first-run config wizard |
| `ryu-eval` | tool-loop regression evals |
| `ryu-toolstats` | tool-usage aggregation |

If `~/.local/bin` is not on your `PATH`, the script prints the exact line to
add to `~/.zshrc`. Or skip symlinks with `./install.sh --no-link` and use
`./run.sh` instead.

## 3. Configure a backend

```bash
ryu-setup
```

The default backend is **`claude-code`**, which reuses the login held by the
Claude Code CLI — no API key to enter. If you have not signed in yet:

```bash
claude          # then /login
```

Alternatively pick a metered key (`anthropic-aws`, `openrouter`, `google`) or
any OpenAI-compatible provider (Moonshot/Kimi, Z.ai/GLM, DeepSeek, Groq,
Ollama). Config is written to `~/.ryu/config.yml` with `0600` permissions.

> On macOS the Claude Code OAuth token is also read from the **Keychain**
> (service `Claude Code-credentials`), so an existing CLI login is picked up
> automatically.

## 4. Run

```bash
ryu                              # interactive TUI
ryu-cli -p "explain this repo"   # one-shot
git diff | ryu-cli -p "review" -q
```

## Optional: fonts

The TUI's settings screen (ctrl+,) lists curated monospace fonts. On macOS,
install them with:

```bash
./scripts/install_fonts.sh
```

Fonts land in `~/Library/Fonts/ryu-mono/` (macOS picks them up automatically).
The TUI scans `~/Library/Fonts`, `/Library/Fonts` and the system font
directories to show which are present. ryu cannot change your terminal's font —
apply the chosen name in your terminal emulator's settings.

## Sandboxing

Set `sandbox_mode: jail` in `.ryu/config.yml` to confine writes. On macOS the
kernel-level tier uses `sandbox-exec` when available; otherwise it degrades to
the pure-Python path policy (which needs no extra tooling).

## Uninstall

```bash
./uninstall.sh            # remove ./.venv and the CLI symlinks
./uninstall.sh --purge    # also delete ~/.ryu (config, memory, tasks)
./uninstall.sh --dry-run  # show what would be removed
```

## Known constraints

- **`anthropic` is pinned `<1.0`.** anthropic 1.x moved to `httpx2`; ryu passes
  `httpx.Timeout` objects into the client, which 1.x rejects. Do not loosen the
  pin without porting `ryu_ai/backends.py`.
- **Python 3.14 + tiktoken.** No prebuilt wheel yet; use 3.12/3.13 or expect a
  source build.
- **The repo root is not a virtualenv.** Older checkouts doubled as one
  (`pyvenv.cfg`, `bin/`, `lib/`). `install.sh` always creates its own `.venv`,
  so those are ignored.
