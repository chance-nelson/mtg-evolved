#!/usr/bin/env bash
# Link the large data assets into the repo from a data workspace.
#
#   scripts/link-data.sh [DATA_SRC]
#
# DATA_SRC defaults to $MTG_BOT_DATA or ../mtg-bot (the original workspace).
# For every known asset: symlink it from DATA_SRC when present; for the two
# directories the tools write to (runs/, reports/) create an empty one when
# the source has nothing. Safe to re-run: existing symlinks are refreshed,
# real directories are left alone.
set -euo pipefail

REPO="$(cd "$(dirname "$0")/.." && pwd)"
SRC="${1:-${MTG_BOT_DATA:-$REPO/../mtg-bot}}"
echo "data workspace: $SRC"

# Directories and files that may be symlinked in as-is.
ASSETS=(vectors card_database card env forge-runtime match_logs runs reports)

for name in "${ASSETS[@]}"; do
    src="$SRC/$name"
    dst="$REPO/$name"
    if [ -L "$dst" ]; then
        ln -sfn "$src" "$dst"          # refresh an existing link
    elif [ -e "$dst" ]; then
        echo "  skip $name (already a real directory/file)"
        continue
    fi
    if [ -e "$src" ]; then
        ln -s "$src" "$dst"
        echo "  linked $name -> $src"
    elif [ "$name" = runs ] || [ "$name" = reports ]; then
        mkdir -p "$dst"
        echo "  created empty $name (no source)"
    else
        echo "  MISSING $name (no source at $src) — see README.md § Data assets"
    fi
done

# The Forge installer jar, if the workspace has one.
for jar in "$SRC"/forge-installer-*.jar; do
    [ -e "$jar" ] || continue
    ln -sfn "$jar" "$REPO/$(basename "$jar")"
    echo "  linked $(basename "$jar")"
done

# The July-2026 materialised edge lists are archived (mtg-bot/_archive/edgelists)
# and deliberately NOT linked: no current tool reads them. Regenerate a single
# threshold into edgelists/ with `make graph THRESH=...` if ever needed.

echo "done."