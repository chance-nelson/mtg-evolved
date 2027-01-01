#!/usr/bin/env bash
# rollout-workers.sh — recreate this host's MTG worker containers on a new
# worker image, preserving each container's C2_/CLIENT_ env, work volume and
# restart policy. The stale ENGINE_COMMIT env is dropped so the new image's
# baked-in value takes effect.
#
#   rollout-workers.sh [--dry-run] [--no-start] [--image REF] [NAME|PATTERN ...]
#
#   --dry-run    show the plan; touch nothing
#   --no-start   recreate with `docker create` — containers stay down, for
#                hosts whose starts are controlled elsewhere (hitagi)
#   --image REF  image to roll out to (default: the registry's latest)
#
# Default targets: every container whose name ends in -w<N>. Named targets may
# be exact container names or regexes. Pulls the image and tags it
# mtg-worker:latest (the fleet convention) before recreating.
#
# A stopped worker releases its in-flight games, which are recomputed elsewhere
# (those of a worker older than that are lost to lease expiry first); the
# pool-mode client keeps undelivered results on disk, so rollouts are lossless
# for finished games.

set -euo pipefail

IMAGE="ghcr.io/chance-nelson/mtg-evolved-worker:latest"
LOCAL_TAG="mtg-worker:latest"
DRY=0
START=1
TARGETS=()

while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run)  DRY=1; shift ;;
    --no-start) START=0; shift ;;
    --image)    IMAGE="${2:?--image needs a reference}"; shift 2 ;;
    -h|--help)  sed -n '2,19p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *)          TARGETS+=("$1"); shift ;;
  esac
done

# -- resolve targets -------------------------------------------------------------

if [ ${#TARGETS[@]} -eq 0 ]; then
  mapfile -t TARGETS < <(docker ps -a --format '{{.Names}}' | grep -E -- '-w[0-9]+$' | sort)
fi
[ ${#TARGETS[@]} -gt 0 ] || { echo "no worker containers found"; exit 1; }

RESOLVED=()
for t in "${TARGETS[@]}"; do
  if docker inspect "$t" >/dev/null 2>&1; then
    RESOLVED+=("$t")
  else
    while IFS= read -r n; do RESOLVED+=("$n"); done \
      < <(docker ps -a --format '{{.Names}}' | grep -E -- "$t" | sort)
  fi
done
[ ${#RESOLVED[@]} -gt 0 ] || { echo "targets matched no containers: ${TARGETS[*]}"; exit 1; }

# -- pull + tag --------------------------------------------------------------------

if [ "$DRY" = 0 ]; then
  echo "pulling $IMAGE ..."
  docker pull "$IMAGE" >/dev/null
  docker tag "$IMAGE" "$LOCAL_TAG"
fi
NEW_COMMIT=$(docker image inspect "$LOCAL_TAG" \
  --format '{{range .Config.Env}}{{println .}}{{end}}' 2>/dev/null \
  | sed -n 's/^ENGINE_COMMIT=//p' || echo "?")
echo "image: $IMAGE  (local tag $LOCAL_TAG, ENGINE_COMMIT=$NEW_COMMIT)"

# -- recreate -----------------------------------------------------------------------

recreated=0
for name in "${RESOLVED[@]}"; do
  state=$(docker inspect "$name" --format '{{.State.Status}}' 2>/dev/null) \
    || { echo "$name: gone — skipped"; continue; }
  old_image=$(docker inspect "$name" --format '{{.Config.Image}}')
  old_commit=$(docker inspect "$name" --format '{{range .Config.Env}}{{println .}}{{end}}' \
    | sed -n 's/^ENGINE_COMMIT=//p' || true)
  restart=$(docker inspect "$name" --format '{{.HostConfig.RestartPolicy.Name}}')

  # The work volume: named or bind, captured as its docker run -v argument.
  mtype=$(docker inspect "$name" --format '{{range .Mounts}}{{.Type}}{{end}}')
  mname=$(docker inspect "$name" --format '{{range .Mounts}}{{.Name}}{{end}}')
  msrc=$(docker inspect "$name" --format '{{range .Mounts}}{{.Source}}{{end}}')
  mdst=$(docker inspect "$name" --format '{{range .Mounts}}{{.Destination}}{{end}}')
  vargs=()
  if [ "$mtype" = "volume" ] && [ -n "$mname" ]; then
    vargs=(-v "$mname:$mdst")
  elif [ -n "$msrc" ]; then
    vargs=(-v "$msrc:$mdst")
  fi

  # Runtime env only (the image supplies the rest); ENGINE_COMMIT comes from
  # the new image, never from the old container.
  envs=()
  while IFS= read -r e; do
    [ -n "$e" ] && envs+=(-e "$e")
  done < <(docker inspect "$name" --format '{{range .Config.Env}}{{println .}}{{end}}' \
    | grep -E '^(C2_|CLIENT_)' | grep -v '^ENGINE_COMMIT=')

  run_args=(--name "$name" --restart "$restart"
            ${envs[@]+"${envs[@]}"} ${vargs[@]+"${vargs[@]}"} "$LOCAL_TAG")

  action="recreate + start"
  [ "$START" = 0 ] && action="recreate only (no start)"
  if [ "$DRY" = 1 ]; then
    echo "$name: $state  $old_image ($old_commit) -> $LOCAL_TAG ($NEW_COMMIT)  [$action]"
    continue
  fi

  [ "$state" = "running" ] && docker stop -t 30 "$name" >/dev/null
  docker rm "$name" >/dev/null
  if [ "$START" = 1 ]; then
    docker run -d "${run_args[@]}" >/dev/null
    echo "$name: recreated and started"
  else
    docker create "${run_args[@]}" >/dev/null
    echo "$name: recreated (not started)"
  fi
  recreated=$((recreated + 1))
done

if [ "$DRY" = 0 ]; then
  echo "recreated $recreated container(s)"
  docker ps -a --format '  {{.Names}}\t{{.Status}}\t{{.Image}}' \
    | grep -E "^($(IFS='|'; echo "${RESOLVED[*]}"))" || true
fi