#!/usr/bin/env bash
# Create an epoch on a running C2 server.
#
# Usage:
#   ./create-epoch.sh --seeds <deck...> --pool <deck...> [options]
#
# Options (default in brackets):
#   --population N      [8]    candidates per generation
#   --games N           [4]    games per candidate x pool deck
#   --generations N     [3]    generation budget
#   --agent NAME        [v0]   arena agent (v0 screens, live validates)
#   --max-turns N       [50]
#   --timeout-sec N     [900]  per-game wall-clock cap
#   --seed N            [20260101]  base seed for game pairing
#   --breed-strategy S  offspring criterion (default elites-plus-crossover)
#   --breed-params JSON strategy knobs, e.g. '{"max_depth": 4}'
#   --name NAME         epoch name
#
# Deck arguments are host paths. Paths under $DECK_DB_DIR (from .env) are
# translated to their container location (/deck_database/...); absolute paths
# starting with / are passed through as container paths; anything else is an
# error (the server can only see its mounts).
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
# shellcheck disable=SC1091
[ -f "$HERE/.env" ] && set -a && . "$HERE/.env" && set +a

C2_URL="${C2_URL:-http://localhost:${C2_PORT:-8080}}"
C2_TOKEN="${C2_TOKEN:?set C2_TOKEN (in .env or the environment)}"
DECK_DB_DIR="${DECK_DB_DIR:?set DECK_DB_DIR (in .env or the environment)}"

SEEDS=()
POOL=()
POPULATION=8
GAMES=4
GENERATIONS=3
AGENT="v0"
MAX_TURNS=50
TIMEOUT_SEC=900
SEED=20260101
BREED_STRATEGY="elites-plus-crossover"
BREED_PARAMS='{}'
NAME=""

while [ $# -gt 0 ]; do
    case "$1" in
        --seeds)        shift; while [ $# -gt 0 ] && [ "${1:0:2}" != "--" ]; do SEEDS+=("$1"); shift; done; continue ;;
        --pool)         shift; while [ $# -gt 0 ] && [ "${1:0:2}" != "--" ]; do POOL+=("$1"); shift; done; continue ;;
        --population)   POPULATION="$2"; shift ;;
        --games)        GAMES="$2"; shift ;;
        --generations)  GENERATIONS="$2"; shift ;;
        --agent)        AGENT="$2"; shift ;;
        --max-turns)    MAX_TURNS="$2"; shift ;;
        --timeout-sec)  TIMEOUT_SEC="$2"; shift ;;
        --seed)         SEED="$2"; shift ;;
        --breed-strategy) BREED_STRATEGY="$2"; shift ;;
        --breed-params) BREED_PARAMS="$2"; shift ;;
        --name)         NAME="$2"; shift ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
    shift
done

[ ${#SEEDS[@]} -gt 0 ] || { echo "need at least one --seeds deck" >&2; exit 2; }
[ ${#POOL[@]} -gt 0 ]  || { echo "need at least one --pool deck" >&2; exit 2; }

map_deck() {
    local p="$1"
    case "$p" in
        /*)
            # Absolute: either already a container path or under the deck mount.
            case "$p" in
                /deck_database/*) echo "$p" ;;
                "$DECK_DB_DIR"/*) echo "/deck_database/${p#"$DECK_DB_DIR"/}" ;;
                *) echo "error: $p is absolute but not under \$DECK_DB_DIR and not a container path" >&2; return 1 ;;
            esac
            ;;
        *)
            local abs
            abs="$(cd "$(dirname "$p")" && pwd)/$(basename "$p")"
            case "$abs" in
                "$DECK_DB_DIR"/*) echo "/deck_database/${abs#"$DECK_DB_DIR"/}" ;;
                *) echo "error: $p is not under \$DECK_DB_DIR ($DECK_DB_DIR)" >&2; return 1 ;;
            esac
            ;;
    esac
}

json_seeds="["; first=1
for d in "${SEEDS[@]}"; do
    c="$(map_deck "$d")" || exit 1
    [ $first -eq 1 ] || json_seeds+=", "
    json_seeds+="\"$c\""; first=0
done
json_seeds+="]"

json_pool="["; first=1
for d in "${POOL[@]}"; do
    c="$(map_deck "$d")" || exit 1
    [ $first -eq 1 ] || json_pool+=", "
    json_pool+="\"$c\""; first=0
done
json_pool+="]"

body=$(cat <<EOF
{
  "seed_decks": $json_seeds,
  "pool": $json_pool,
  "population": $POPULATION,
  "games_per_matchup": $GAMES,
  "max_generations": $GENERATIONS,
  "agent": "$AGENT",
  "max_turns": $MAX_TURNS,
  "timeout_sec": $TIMEOUT_SEC,
  "seed": $SEED,
  "breed_strategy": "$BREED_STRATEGY",
  "breed_params": $BREED_PARAMS$([ -n "$NAME" ] && echo ", \"name\": \"$NAME\"")
}
EOF
)

echo "POST $C2_URL/api/epochs"
echo "$body" | python3 -m json.tool >/dev/null 2>&1 || { echo "bad JSON (check --breed-params is valid JSON)" >&2; exit 1; }
curl -sS -X POST "$C2_URL/api/epochs" \
    -H "Content-Type: application/json" \
    -H "X-C2-Token: $C2_TOKEN" \
    -d "$body"
echo