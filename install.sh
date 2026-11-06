#!/usr/bin/env bash
# ============================================================
# ryu — installer / upgrader
#
# Works on macOS (Intel + Apple Silicon) and Linux.
#
#   ./install.sh              install into ./.venv and link CLIs
#   ./install.sh --dev        also install pytest/ruff/mypy
#   ./install.sh --no-link    skip ~/.local/bin symlinks
#   ./install.sh --global     symlink into /usr/local/bin (may need sudo)
#
# Idempotent: re-running upgrades the existing .venv in place.
# ============================================================
set -euo pipefail

# ── config ───────────────────────────────────────────────────
SRC_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="${RYU_VENV:-$SRC_DIR/.venv}"
DEV=0
LINK=1
BIN_DIR="${RYU_BIN_DIR:-$HOME/.local/bin}"

while [ $# -gt 0 ]; do
  case "$1" in
    --dev)      DEV=1 ;;
    --no-link)  LINK=0 ;;
    --global)   BIN_DIR="/usr/local/bin" ;;
    --venv)     shift; VENV_DIR="$1" ;;
    -h|--help)  sed -n '2,14p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
  shift
done

ok()   { printf '  \033[32m✓\033[0m %s\n' "$1"; }
info() { printf '  \033[36m→\033[0m %s\n' "$1"; }
warn() { printf '  \033[33m!\033[0m %s\n' "$1"; }
die()  { printf '  \033[31m✗\033[0m %s\n' "$1" >&2; exit 1; }
hdr()  { printf '\n\033[1m%s\033[0m\n' "$1"; }

OS="$(uname -s)"
hdr "ryu installer  ($OS, $(uname -m))"

# ── 1. find a suitable python (>=3.10, prefer 3.12/3.13) ─────
# tiktoken ships prebuilt wheels up to ~3.13; 3.14 often has none and
# would force a source build. Prefer a mid-range interpreter when present.
find_python() {
  for cand in python3.13 python3.12 python3.11 python3.10 python3; do
    if command -v "$cand" >/dev/null 2>&1; then
      if "$cand" -c 'import sys; sys.exit(0 if sys.version_info >= (3,10) else 1)' 2>/dev/null; then
        command -v "$cand"; return 0
      fi
    fi
  done
  return 1
}

hdr "1/5  Locating Python ≥ 3.10"
PYBIN="$(find_python || true)"
[ -n "$PYBIN" ] || die "No Python ≥ 3.10 found. Install one:
    macOS:  brew install python@3.12
    or download from https://www.python.org/downloads/"
PYVER="$("$PYBIN" -c 'import sys;print("%d.%d.%d"%sys.version_info[:3])')"
ok "using $PYBIN (Python $PYVER)"
case "$PYVER" in
  3.14*) warn "Python 3.14 detected — if 'tiktoken' fails to install, use 3.12 or 3.13 instead." ;;
esac

# ── 2. create / reuse virtualenv ─────────────────────────────
hdr "2/5  Virtualenv"
if [ -x "$VENV_DIR/bin/python" ]; then
  ok "reusing existing venv at $VENV_DIR"
else
  info "creating venv at $VENV_DIR"
  "$PYBIN" -m venv "$VENV_DIR" || die "venv creation failed (need python3-venv on Debian/Ubuntu)"
  ok "venv created"
fi
VPY="$VENV_DIR/bin/python"
"$VPY" -m pip install --quiet --upgrade pip setuptools wheel
ok "pip/setuptools/wheel up to date"

# ── 3. install ryu ───────────────────────────────────────────
hdr "3/5  Installing ryu-ai"
if [ "$DEV" -eq 1 ]; then
  "$VPY" -m pip install -e "$SRC_DIR[dev]" || die "pip install failed"
  ok "installed editable + dev extras"
else
  "$VPY" -m pip install -e "$SRC_DIR" || die "pip install failed"
  ok "installed editable"
fi

# sanity: the package must import
"$VPY" -c 'import ryu_ai, tui' 2>/dev/null \
  && ok "import check passed" \
  || die "installed but 'import ryu_ai' failed — see traceback above"

# ── 4. link console scripts ──────────────────────────────────
hdr "4/5  Console commands"
SCRIPTS=(ryu ryu-ai ryu-cli ryu-setup ryu-eval ryu-toolstats)
if [ "$LINK" -eq 1 ]; then
  mkdir -p "$BIN_DIR"
  for s in "${SCRIPTS[@]}"; do
    if [ -x "$VENV_DIR/bin/$s" ]; then
      ln -sf "$VENV_DIR/bin/$s" "$BIN_DIR/$s"
    fi
  done
  ok "linked ${#SCRIPTS[@]} commands into $BIN_DIR"
  case ":$PATH:" in
    *":$BIN_DIR:"*) ok "$BIN_DIR is on PATH" ;;
    *) warn "$BIN_DIR is NOT on your PATH. Add this to ~/.zshrc (macOS default shell):"
       printf '\n      export PATH="%s:$PATH"\n\n' "$BIN_DIR"
       warn "then run: source ~/.zshrc" ;;
  esac
else
  info "skipping symlinks (--no-link); use $VENV_DIR/bin/ryu directly"
fi

# ── 5. done ──────────────────────────────────────────────────
hdr "5/5  Next steps"
cat <<EOF

  Configure a backend (creates ~/.ryu/config.yml):

      ryu-setup

  Then start the TUI:

      ryu

  Non-interactive:

      ryu-cli -p "explain this repo"

  Installed commands: ${SCRIPTS[*]}
EOF
