#!/usr/bin/env bash
# ============================================================
# ryu — uninstaller
#
#   ./uninstall.sh           remove the local .venv and CLI symlinks
#   ./uninstall.sh --purge   also delete ~/.ryu (config, memory, tasks)
#   ./uninstall.sh --dry-run show what would be removed
# ============================================================
set -euo pipefail

SRC_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="${RYU_VENV:-$SRC_DIR/.venv}"
BIN_DIR="${RYU_BIN_DIR:-$HOME/.local/bin}"
PURGE=0
DRY=0

while [ $# -gt 0 ]; do
  case "$1" in
    --purge)   PURGE=1 ;;
    --dry-run) DRY=1 ;;
    --venv)    shift; VENV_DIR="$1" ;;
    -h|--help) sed -n '2,9p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
  shift
done

ok()   { printf '  \033[32m✓\033[0m %s\n' "$1"; }
info() { printf '  \033[36m→\033[0m %s\n' "$1"; }
hdr()  { printf '\n\033[1m%s\033[0m\n' "$1"; }
rm_path() {
  [ -e "$1" ] || return 0
  if [ "$DRY" -eq 1 ]; then info "would remove $1"; else rm -rf "$1"; ok "removed $1"; fi
}

hdr "ryu uninstaller"
[ "$DRY" -eq 1 ] && info "DRY RUN — nothing will be deleted"

hdr "1/2  CLI symlinks ($BIN_DIR)"
for s in ryu ryu-ai ryu-cli ryu-setup ryu-eval ryu-toolstats; do
  # only remove if it is our symlink (points into our venv)
  if [ -L "$BIN_DIR/$s" ]; then
    target="$(readlink "$BIN_DIR/$s" || true)"
    case "$target" in
      "$VENV_DIR"/*) rm_path "$BIN_DIR/$s" ;;
      *) info "leaving $BIN_DIR/$s (points elsewhere: $target)" ;;
    esac
  fi
done

hdr "2/2  Virtualenv"
rm_path "$VENV_DIR"

if [ "$PURGE" -eq 1 ]; then
  hdr "Purge user data"
  rm_path "$HOME/.ryu"
else
  info "keeping ~/.ryu (config, memory, tasks). Use --purge to remove it."
fi

echo
ok "uninstall complete"
