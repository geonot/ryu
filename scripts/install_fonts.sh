#!/usr/bin/env bash
# ============================================================
# ryu — monospace font installer
# Downloads curated coding fonts from GitHub into
#   ~/.local/share/fonts/ryu-mono/
# and refreshes the fontconfig cache.
#
# Fonts installed:
#   JetBrains Mono  · Fira Code      · Cascadia Code / Mono
#   Hack            · IBM Plex Mono  · Source Code Pro
#   Inconsolata     · Roboto Mono    · Space Mono
# ============================================================
set -euo pipefail

if [ "$(uname -s)" = "Darwin" ]; then
  FONT_DIR="${HOME}/Library/Fonts/ryu-mono"
else
  FONT_DIR="${HOME}/.local/share/fonts/ryu-mono"
fi
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

mkdir -p "$FONT_DIR"

ok()  { echo "  ✓  $1"; }
err() { echo "  ✗  $1 (skipping)"; }
hdr() { echo ""; echo "── $1 ──"; }

# ── JetBrains Mono ──────────────────────────────────────────
hdr "JetBrains Mono"
curl -fsSL "https://github.com/JetBrains/JetBrainsMono/releases/download/v2.304/JetBrainsMono-2.304.zip" \
     -o "$TMP/jbm.zip" && \
  unzip -q "$TMP/jbm.zip" -d "$TMP/jbm" && \
  find "$TMP/jbm/fonts/ttf" -name "JetBrainsMono-*.ttf" -exec cp {} "$FONT_DIR/" \; && \
  ok "JetBrains Mono" || err "JetBrains Mono"

# ── Fira Code ────────────────────────────────────────────────
hdr "Fira Code"
curl -fsSL "https://github.com/tonsky/FiraCode/releases/download/6.2/Fira_Code_v6.2.zip" \
     -o "$TMP/fira.zip" && \
  unzip -q "$TMP/fira.zip" -d "$TMP/fira" && \
  find "$TMP/fira" -name "*.ttf" -path "*/ttf/*" -exec cp {} "$FONT_DIR/" \; && \
  ok "Fira Code" || err "Fira Code"

# ── Cascadia Code / Mono ─────────────────────────────────────
hdr "Cascadia Code + Mono"
curl -fsSL "https://github.com/microsoft/cascadia-code/releases/download/v2404.23/CascadiaCode-2404.23.zip" \
     -o "$TMP/cascadia.zip" && \
  unzip -q "$TMP/cascadia.zip" -d "$TMP/cascadia" && \
  find "$TMP/cascadia/ttf" -name "*.ttf" ! -name "*NF*" ! -name "*PL*" -exec cp {} "$FONT_DIR/" \; && \
  ok "Cascadia Code / Mono" || err "Cascadia Code"

# ── Hack ─────────────────────────────────────────────────────
hdr "Hack"
curl -fsSL "https://github.com/source-foundry/Hack/releases/download/v3.003/Hack-v3.003-ttf.zip" \
     -o "$TMP/hack.zip" && \
  unzip -q "$TMP/hack.zip" -d "$TMP/hack" && \
  find "$TMP/hack" -name "*.ttf" -exec cp {} "$FONT_DIR/" \; && \
  ok "Hack" || err "Hack"

# ── IBM Plex Mono ────────────────────────────────────────────
hdr "IBM Plex Mono"
curl -fsSL "https://github.com/IBM/plex/releases/download/%40ibm%2Fplex-mono%401.1.0/ibm-plex-mono.zip" \
     -o "$TMP/plex.zip" && \
  unzip -q "$TMP/plex.zip" -d "$TMP/plex" && \
  find "$TMP/plex" -name "IBMPlexMono-Regular.ttf" -o -name "IBMPlexMono-Bold.ttf" -o -name "IBMPlexMono-SemiBold.ttf" \
       | xargs -I{} cp {} "$FONT_DIR/" && \
  ok "IBM Plex Mono" || err "IBM Plex Mono"

# ── Source Code Pro ──────────────────────────────────────────
hdr "Source Code Pro"
curl -fsSL "https://github.com/adobe-fonts/source-code-pro/releases/download/2.042R-u%2F1.062R-i%2F1.026R-vf/OTF-source-code-pro-2.042R-u_1.062R-i.zip" \
     -o "$TMP/scp.zip" && \
  unzip -q "$TMP/scp.zip" -d "$TMP/scp" && \
  find "$TMP/scp" \( -name "SourceCodePro-Regular.otf" -o -name "SourceCodePro-Bold.otf" \) \
       -exec cp {} "$FONT_DIR/" \; && \
  ok "Source Code Pro" || err "Source Code Pro"

# ── Inconsolata ──────────────────────────────────────────────
hdr "Inconsolata"
curl -fsSL "https://github.com/googlefonts/Inconsolata/raw/main/fonts/ttf/Inconsolata-Regular.ttf" \
     -o "$FONT_DIR/Inconsolata-Regular.ttf" && ok "Inconsolata Regular" || err "Inconsolata Regular"
curl -fsSL "https://github.com/googlefonts/Inconsolata/raw/main/fonts/ttf/Inconsolata-Bold.ttf" \
     -o "$FONT_DIR/Inconsolata-Bold.ttf"    && ok "Inconsolata Bold"    || err "Inconsolata Bold"

# ── Roboto Mono ──────────────────────────────────────────────
hdr "Roboto Mono"
curl -fsSL "https://github.com/googlefonts/RobotoMono/raw/main/fonts/ttf/RobotoMono-Regular.ttf" \
     -o "$FONT_DIR/RobotoMono-Regular.ttf" && ok "Roboto Mono Regular" || err "Roboto Mono Regular"
curl -fsSL "https://github.com/googlefonts/RobotoMono/raw/main/fonts/ttf/RobotoMono-Bold.ttf" \
     -o "$FONT_DIR/RobotoMono-Bold.ttf"    && ok "Roboto Mono Bold"    || err "Roboto Mono Bold"

# ── Space Mono ───────────────────────────────────────────────
hdr "Space Mono"
curl -fsSL "https://github.com/googlefonts/spacemono/raw/main/fonts/SpaceMono-Regular.ttf" \
     -o "$FONT_DIR/SpaceMono-Regular.ttf" && ok "Space Mono Regular" || err "Space Mono Regular"
curl -fsSL "https://github.com/googlefonts/spacemono/raw/main/fonts/SpaceMono-Bold.ttf" \
     -o "$FONT_DIR/SpaceMono-Bold.ttf"    && ok "Space Mono Bold"    || err "Space Mono Bold"

# ── Refresh font cache ───────────────────────────────────────
echo ""
echo "── Refreshing font cache ──"
if [ "$(uname -s)" = "Darwin" ]; then
  # macOS picks up ~/Library/Fonts automatically; just nudge the font server
  # so apps that cache aggressively (e.g. iTerm2) notice the new files.
  atsutil databases -remove >/dev/null 2>&1 && ok "font cache refreshed" \
    || ok "fonts installed (macOS picks them up automatically)"
else
  fc-cache -f "$FONT_DIR" && ok "fc-cache updated" || err "fc-cache (run manually: fc-cache -f)"
fi

echo ""
echo "Done! Open ryu → ctrl+, → Settings to pick your font."
echo "Font directory: $FONT_DIR"
echo ""
echo "Installed families:"
if [ "$(uname -s)" = "Darwin" ]; then
  ls -1 "$FONT_DIR" 2>/dev/null | sed 's/\.[^.]*$//' | sort -u | sed 's/^/  /'
else
  fc-list | grep -iE "JetBrains|Fira Code|Cascadia|Source Code Pro|IBM Plex Mono|Hack|Inconsolata|Space Mono|Roboto Mono" \
          | awk -F: '{print $2}' | sort -u | sed 's/^/  /'
fi
