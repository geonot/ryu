#!/usr/bin/env bash
# ============================================================
# ryu — build a clean, distributable tarball
#
# Produces  dist/ryu-<version>.tar.gz  containing only source + tooling —
# no venv, no caches, no secrets, no local agent state. The payload is pure
# Python plus portable shell, so the same archive runs on macOS and Linux.
#
#   ./make_dist.sh                build the tarball
#   ./make_dist.sh --with-git     keep the .git directory (full history)
#   ./make_dist.sh --zip          also produce a .zip (Finder-friendly)
#   ./make_dist.sh --platform N   label the artifact for a target OS (e.g. macos)
#   ./make_dist.sh --platform-tag embed build host's os/arch in the filename
#   ./make_dist.sh --out DIR      write to DIR instead of ./dist
# ============================================================
set -euo pipefail

SRC_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VERSION="$(cat "$SRC_DIR/VERSION" 2>/dev/null || echo dev)"
OS="$(uname -s | tr '[:upper:]' '[:lower:]')"
ARCH="$(uname -m)"
OUT_DIR="$SRC_DIR/dist"
WITH_GIT=0
MAKE_ZIP=0
PLATFORM_TAG=0
PLATFORM=""

while [ $# -gt 0 ]; do
  case "$1" in
    --with-git)     WITH_GIT=1 ;;
    --zip)          MAKE_ZIP=1 ;;
    --platform)     shift; PLATFORM="$1" ;;
    --platform-tag) PLATFORM_TAG=1 ;;
    --out)          shift; OUT_DIR="$1" ;;
    -h|--help)      sed -n '2,16p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
  shift
done

# The payload is pure Python plus portable shell — no compiled artifacts — so
# the default name is OS/arch-neutral and the same tarball runs on macOS and
# Linux. --platform labels the TARGET os (honest: the payload does not care
# what built it). --platform-tag embeds the BUILD host instead.
if [ -n "$PLATFORM" ]; then
  NAME="ryu-${VERSION}-${PLATFORM}"
elif [ "$PLATFORM_TAG" -eq 1 ]; then
  NAME="ryu-${VERSION}-${OS}-${ARCH}"
else
  NAME="ryu-${VERSION}"
fi
STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT
mkdir -p "$OUT_DIR"
DEST="$STAGE/$NAME"

ok()   { printf '  \033[32m✓\033[0m %s\n' "$1"; }
hdr()  { printf '\n\033[1m%s\033[0m\n' "$1"; }

hdr "Staging $NAME"

# ── copy with excludes ───────────────────────────────────────
# Everything here is either regenerable, machine-local, or secret.
EXCLUDES=(
  # virtualenvs (the repo doubles as one on the author's machine)
  "--exclude=./venv" "--exclude=./.venv" "--exclude=./bin"
  "--exclude=./lib" "--exclude=./lib64" "--exclude=./include"
  "--exclude=./share" "--exclude=./pyvenv.cfg"
  # caches / build artifacts
  "--exclude=__pycache__" "--exclude=*.pyc" "--exclude=*.pyo"
  "--exclude=.mypy_cache" "--exclude=.pytest_cache" "--exclude=.ruff_cache"
  "--exclude=.benchmarks" "--exclude=*.egg-info" "--exclude=build" "--exclude=dist"
  "--exclude=.coverage"
  # secrets / TLS material
  "--exclude=*.key" "--exclude=*.csr" "--exclude=*.pem"
  # local agent state & logs (keep only the example project config)
  "--exclude=./.ryu/tasks" "--exclude=./.ryu/memory.json"
  "--exclude=./.ryu/audit.log" "--exclude=./.ryu/audit.log.*"
  "--exclude=./.ryu/conversations" "--exclude=./.ryu/trace"
  "--exclude=./.ryu/scrollback" "--exclude=./.ryu/checkpoints"
  "--exclude=./.ryu/context" "--exclude=./.ryu/agents"
  "--exclude=./.ryu/rationale-archive.txt"
  # scratch / unrelated working trees and tool caches
  "--exclude=./props" "--exclude=./logs" "--exclude=./.claude"
  # benchmark outputs & eval logs
  "--exclude=./bench/results" "--exclude=./logs/run_evaluation"
  # OS cruft
  "--exclude=.DS_Store" "--exclude=._*"
)
[ "$WITH_GIT" -eq 0 ] && EXCLUDES+=("--exclude=./.git")

mkdir -p "$DEST"
tar -C "$SRC_DIR" "${EXCLUDES[@]}" -cf - . | tar -C "$DEST" -xf -
ok "staged (git: $([ $WITH_GIT -eq 1 ] && echo included || echo excluded))"

# sanity: the essentials must be present
for f in pyproject.toml install.sh run.sh ryu_ai/core.py tui.py; do
  [ -e "$DEST/$f" ] || { echo "  ✗ missing $f in staging — aborting" >&2; exit 1; }
done
ok "essential files present"

# macOS preflight: two ways an archive that works on Linux extracts broken on
# a Mac. (1) a lost exec bit turns `./install.sh` into "permission denied";
# (2) CRLF endings make bash fail on `\r` in the shebang line.
for f in install.sh run.sh uninstall.sh make_dist.sh; do
  [ -x "$DEST/$f" ] || { echo "  ✗ $f is not executable in staging — aborting" >&2; exit 1; }
done
if LC_ALL=C grep -q $'\r' "$DEST"/*.sh 2>/dev/null; then
  echo "  ✗ CRLF line endings in a shell script — macOS bash will fail" >&2
  exit 1
fi
ok "macOS preflight passed (exec bits, LF endings)"

# ── tarball ──────────────────────────────────────────────────
hdr "Writing archive"
TARBALL="$OUT_DIR/$NAME.tar.gz"
# COPYFILE_DISABLE=1 suppresses the ._ AppleDouble sidecar files that bsdtar
# would otherwise embed when run on macOS; harmless (and ignored) on GNU tar.
rm -f "$TARBALL"
COPYFILE_DISABLE=1 tar -C "$STAGE" -czf "$TARBALL" "$NAME"
ok "$(du -h "$TARBALL" | cut -f1)  →  $TARBALL"

if [ "$MAKE_ZIP" -eq 1 ]; then
  if command -v zip >/dev/null 2>&1; then
    ( cd "$STAGE" && zip -qr "$OUT_DIR/$NAME.zip" "$NAME" -x '*.DS_Store' )
    ok "$(du -h "$OUT_DIR/$NAME.zip" | cut -f1)  →  $OUT_DIR/$NAME.zip"
  else
    printf '  \033[33m!\033[0m zip not installed — skipping .zip (tarball is ready)\n'
  fi
fi

hdr "Done"
cat <<EOF

  Extract and install:

      tar -xzf $TARBALL
      cd $NAME && ./install.sh

  Then:

      ryu-setup      # configure a backend
      ryu            # start the TUI
EOF
