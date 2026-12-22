#!/usr/bin/env bash
# Runs ON the EC2 server every 2 minutes (systemd: hai-lab-release.timer).
#
# Pull-based delivery. CI never logs in to the server: after it has built and
# smoke-tested an image, it moves the tag :live on GHCR to that image. This
# script notices the change, switches the app to that commit's image, waits
# for the container's health check, and rolls back by itself on failure.
#
#   release.sh            release :live if it changed
#   release.sh rollback   go back to the image that was live before
set -euo pipefail
DIR=/home/ubuntu/hai-lab
IMAGE=ghcr.io/hai-research-labs/finsight-llm
RAW=https://raw.githubusercontent.com/hai-research-labs/finsight-llm
cd "$DIR"
exec 9> "$DIR/.release.lock"
flock -n 9 || exit 0 # a release is already running

image_in() { sed -n 's/^FINSIGHT_IMAGE=//p' "$1" 2> /dev/null || true; }

wait_healthy() { # up to ~7 minutes: model load + the image's health check
  local id status=missing
  id=$(docker compose ps -q finsight)
  for _ in $(seq 1 42); do
    status=$(docker inspect -f '{{.State.Health.Status}}' "$id" 2> /dev/null || echo missing)
    if [ "$status" = healthy ]; then return 0; fi
    sleep 10
  done
  echo "finsight not healthy (last status: $status)"
  return 1
}

switch_to() { # $1 = image reference
  echo "FINSIGHT_IMAGE=$1" > .env
  docker compose up -d --remove-orphans
  docker compose exec -T caddy caddy reload --config /etc/caddy/Caddyfile
}

fetch() { # $1 = commit, $2 = file in deploy/hai-lab; overwrite in place (bind mounts keep the inode)
  curl -fsSL "$RAW/$1/deploy/hai-lab/$2" -o "$2.new"
  cat "$2.new" > "$2"
  rm "$2.new"
}

if [ "${1:-}" = rollback ]; then
  prev=$(image_in .env.prev)
  if [ -z "$prev" ]; then echo "no previous release"; exit 1; fi
  switch_to "$prev"
  wait_healthy
  exit 0
fi

docker pull -q "$IMAGE:live" > /dev/null
sha=$(docker image inspect -f '{{range .Config.Env}}{{println .}}{{end}}' "$IMAGE:live" |
  sed -n 's/^FINSIGHT_GIT_SHA=//p')
want="$IMAGE:$sha"
if [ -z "$sha" ] || [ "$want" = "$(image_in .env)" ] || [ "$sha" = "$(cat .failed 2> /dev/null)" ]; then
  exit 0 # nothing new (or this commit already failed here)
fi

echo "$(date -Is) releasing $want (was $(image_in .env))"
fetch "$sha" compose.yml
fetch "$sha" Caddyfile
cp .env .env.prev 2> /dev/null || true
docker tag "$IMAGE:live" "$want"
switch_to "$want"
if ! wait_healthy; then
  echo "$sha" > .failed
  echo "rolling back to $(image_in .env.prev)"
  switch_to "$(image_in .env.prev)"
  wait_healthy || true
  exit 1
fi
echo "$(date -Is) released $want"
docker image prune -af --filter "until=168h" > /dev/null # keep the 30 GB disk free
# Update this script last, by replacing the file (the running copy keeps its inode).
curl -fsSL "$RAW/$sha/deploy/hai-lab/release.sh" -o release.sh.new && chmod +x release.sh.new &&
  mv release.sh.new release.sh
