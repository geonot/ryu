#!/usr/bin/env bash
# ============================================================
# ryu — portable launcher
#
# Runs ryu from its own venv regardless of whether the console
# scripts are on PATH. Useful for launching from anywhere, from
# an IDE task, or when ~/.local/bin isn't on PATH.
#
#   ./run.sh                 launch the TUI
#   ./run.sh cli -p "hi"     launch the CLI with args
#   ./run.sh setup           run the config wizard
#   ./run.sh eval            run the regression eval suite
#
# Honors RYU_VENV if the venv lives elsewhere.
# ============================================================
set -euo pipefail

SRC_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="${RYU_VENV:-$SRC_DIR/.venv}"

if [ ! -x "$VENV_DIR/bin/python" ]; then
  echo "No venv at $VENV_DIR — run ./install.sh first." >&2
  exit 1
fi

cmd="${1:-tui}"
[ $# -gt 0 ] && shift

case "$cmd" in
  tui|ryu|"")  exec "$VENV_DIR/bin/python" "$SRC_DIR/tui.py" "$@" ;;
  cli)         exec "$VENV_DIR/bin/python" -m ryu_ai.core "$@" ;;
  setup)       exec "$VENV_DIR/bin/python" -m ryu_ai.setup_wizard "$@" ;;
  eval)        exec "$VENV_DIR/bin/python" -m ryu_ai.evalcli "$@" ;;
  stats)       exec "$VENV_DIR/bin/python" -m ryu_ai.toolstats "$@" ;;
  *)           exec "$VENV_DIR/bin/python" -m ryu_ai.core "$cmd" "$@" ;;
esac
