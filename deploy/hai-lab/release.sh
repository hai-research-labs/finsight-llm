#!/usr/bin/env bash
# Runs ON the EC2 server every 2 minutes (systemd: hai-lab-release.timer).
#
# Pull-based delivery. CI never logs in to the server: after it has built and
# smoke-tested an image, it moves the tag :live on GHCR to that image. This
# script notices the change, switches the app to that commit's image, waits
# for the container's health check, and rolls back by itself on failure.
#
# Two channels, each a tag on GHCR and an app container on this server:
#   :staging -> finsight-staging (staging.finsight.yogasuhas.com), moved by CI on every merge
#   :live    -> finsight         (finsight.yogasuhas.com), moved by CI on a version tag v*
# Both share the model server and Qdrant (staging uses its own Qdrant collection).
#
#   release.sh            release staging, then live, if their tag changed
#   release.sh rollback   put the live site back on the image that was live before,
#                         and skip that commit until another one is tagged
#                         (to allow it again: rm /home/ubuntu/hai-lab/.failed)
set -euo pipefail
DIR=/home/ubuntu/hai-lab
IMAGE=ghcr.io/hai-research-labs/finsight-llm
RAW=https://raw.githubusercontent.com/hai-research-labs/finwren
cd "$DIR"
exec 9> "$DIR/.release.lock"
flock -n 9 || exit 0 # a release is already running
touch .env

var_in() { sed -n "s/^$1=//p" "$2" 2> /dev/null || true; }   # $1 = variable, $2 = file
set_var() {                                                    # $1 = variable, $2 = value
  grep -v "^$1=" .env > .env.tmp || true
  echo "$1=$2" >> .env.tmp
  cat .env.tmp > .env
  rm .env.tmp
}

wait_healthy() { # $1 = service; up to ~7 minutes: model load + the image's health check
  local id status=missing
  id=$(docker compose ps -q "$1")
  for _ in $(seq 1 42); do
    status=$(docker inspect -f '{{.State.Health.Status}}' "$id" 2> /dev/null || echo missing)
    if [ "$status" = healthy ]; then return 0; fi
    sleep 10
  done
  echo "$1 not healthy (last status: $status)"
  return 1
}

fetch_config() { # $1 = commit; both files are downloaded before either is replaced
  curl -fsSL "$RAW/$1/deploy/hai-lab/compose.yml" -o compose.yml.new
  curl -fsSL "$RAW/$1/deploy/hai-lab/Caddyfile" -o Caddyfile.new
  keep
  cat compose.yml.new > compose.yml # overwrite in place: bind mounts keep the inode
  cat Caddyfile.new > Caddyfile
  rm compose.yml.new Caddyfile.new
}

keep() { cp compose.yml compose.yml.prev && cp Caddyfile Caddyfile.prev; } # before a live release
restore() { cat compose.yml.prev > compose.yml && cat Caddyfile.prev > Caddyfile; }

caddy_valid() { # the Caddyfile and compose.yml on disk, checked in a throwaway container
  docker compose run --rm --no-deps -T caddy caddy validate --config /etc/caddy/Caddyfile
}

reload_caddy() { # Caddy needs a moment if its container was just recreated
  for _ in $(seq 1 10); do
    if docker compose exec -T caddy caddy reload --config /etc/caddy/Caddyfile; then return 0; fi
    sleep 3
  done
  echo "caddy did not reload"
  return 1
}

commit_of() { # $1 = tag; the commit the image was built from
  docker pull -q "$IMAGE:$1" > /dev/null 2>&1 || return 0
  docker image inspect -f '{{range .Config.Env}}{{println .}}{{end}}' "$IMAGE:$1" |
    sed -n 's/^FINSIGHT_GIT_SHA=//p'
}

cap_system_log() { # the server's own log (journald): at most 500 MB
  local conf=/etc/systemd/journald.conf.d/finsight.conf
  if [ -f "$conf" ]; then return 0; fi
  mkdir -p "$(dirname "$conf")"
  printf '[Journal]\nSystemMaxUse=500M\n' > "$conf"
  systemctl restart systemd-journald
}

disk_report() { # once an hour: what uses the disk, in MB, for /health and the Watch workflow
  if [ -n "$(find .disk.json -mmin -60 2> /dev/null)" ]; then return 0; fi
  local root=/var/lib/docker logs volumes all v
  mb() { du -xscm "$@" 2> /dev/null | tail -1 | cut -f1; }
  logs=$(mb "$root/containers")
  volumes=$(mb "$root/volumes")
  all=$(mb "$root" /var/lib/containerd)
  {
    printf '{"measured_at": "%s", "mb": {' "$(date -Is)"
    printf '"images": %d, "container logs": %d, ' $((all - logs - volumes)) "$logs"
    for v in "$root"/volumes/*/; do
      printf '"volume %s": %d, ' "$(basename "$v")" "$(mb "$v")"
    done
    printf '"/var/log": %d}}\n' "$(mb /var/log)"
  } > .disk.json
  for v in finsight finsight-staging; do
    docker compose exec -T "$v" sh -c 'cat > /app/state/disk.json' < .disk.json || true
  done
}

if [ "${1:-}" = rollback ]; then
  prev=$(var_in FINSIGHT_IMAGE .env.prev)
  if [ -z "$prev" ]; then echo "no previous release"; exit 1; fi
  bad=$(var_in FINSIGHT_IMAGE .env)
  # :live still points at the bad commit: without this mark the timer releases it again.
  if [ "$bad" != "$prev" ]; then echo "${bad##*:}" > .failed; fi
  set_var FINSIGHT_IMAGE "$prev"
  if [ -f compose.yml.prev ] && [ -f Caddyfile.prev ]; then restore; fi
  docker compose up -d --remove-orphans
  reload_caddy
  wait_healthy finsight
  exit 0
fi

# Housekeeping never stops a release.
cap_system_log || echo "system log limit not set"
disk_report || echo "disk report failed"

# Staging: only the staging container changes. The Compose file and the Caddy
# configuration are server infrastructure; they change with live releases.
# Free space before pulling, in case a manual step left images behind.
if [ "$(df --output=pcent / | tail -1 | tr -dc 0-9)" -gt 80 ]; then
  docker image prune -af > /dev/null
fi

sha=$(commit_of staging)
want="$IMAGE:$sha"
if [ -n "$sha" ] && [ "$want" != "$(var_in FINSIGHT_STAGING_IMAGE .env)" ] &&
  [ "$sha" != "$(cat .failed-staging 2> /dev/null)" ]; then
  echo "$(date -Is) staging $want (was $(var_in FINSIGHT_STAGING_IMAGE .env))"
  before=$(var_in FINSIGHT_STAGING_IMAGE .env)
  docker tag "$IMAGE:staging" "$want"
  set_var FINSIGHT_STAGING_IMAGE "$want"
  docker compose up -d finsight-staging
  if wait_healthy finsight-staging; then
    echo "$(date -Is) staged $want"
  else
    echo "$sha" > .failed-staging
    set_var FINSIGHT_STAGING_IMAGE "${before:-$(var_in FINSIGHT_IMAGE .env)}"
    docker compose up -d finsight-staging
  fi
fi

sha=$(commit_of live)
want="$IMAGE:$sha"
if [ -z "$sha" ] || [ "$want" = "$(var_in FINSIGHT_IMAGE .env)" ] || [ "$sha" = "$(cat .failed 2> /dev/null)" ]; then
  exit 0 # nothing new (or this commit already failed here)
fi

echo "$(date -Is) releasing $want (was $(var_in FINSIGHT_IMAGE .env))"
fetch_config "$sha"
if ! caddy_valid; then # nothing has been switched yet
  echo "$sha" > .failed
  echo "invalid Caddyfile; the site stays as it is"
  restore
  exit 1
fi
cp .env .env.prev
docker tag "$IMAGE:live" "$want"
set_var FINSIGHT_IMAGE "$want"
docker compose up -d --remove-orphans
if ! reload_caddy || ! wait_healthy finsight; then
  echo "$sha" > .failed
  echo "rolling back to $(var_in FINSIGHT_IMAGE .env.prev)"
  set_var FINSIGHT_IMAGE "$(var_in FINSIGHT_IMAGE .env.prev)"
  restore
  docker compose up -d --remove-orphans
  reload_caddy || true
  wait_healthy finsight || true
  exit 1
fi
echo "$(date -Is) released $want"
# Keep the 30 GB disk free: each release leaves a ~5 GB image behind, and a full
# disk made a release fail (2026-12-23). Remove every image no container uses;
# older versions stay on GHCR, so a rollback pulls them again.
docker image prune -af > /dev/null
docker builder prune -af > /dev/null 2>&1 || true
# Update this script last, by replacing the file (the running copy keeps its inode).
curl -fsSL "$RAW/$sha/deploy/hai-lab/release.sh" -o release.sh.new && chmod +x release.sh.new &&
  mv release.sh.new release.sh
