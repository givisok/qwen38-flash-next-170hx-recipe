#!/bin/bash
# switch-to.sh <launcher> <fallback-launcher> - put a stack on the rig and
# wait until it serves; if it does not serve, put the other one back.
# Inside CT 101, detached (it must outlive the ssh it started from):
#
#   pct exec 101 -- bash -c 'setsid nohup bash /root/qwen38fn/runs/jump-next/scripts/switch-to.sh run-qwen38fn-jump.sh runs/nd/run-qwen38fn-jump.sh.before-f8d35134 >/dev/null 2>&1 &'
#
# Both are paths under /root/qwen38fn. Before anything is stopped: both
# exist, the first one's image is on the rig, its fork tree is clean and
# descends from its base commit (the same defaults the launcher itself
# checks, read here before the stop instead of after it). Then the serving
# container is stopped (an explicit docker stop beats the unless-stopped
# policy), the launcher is run, and /v1/models is polled with the key until
# it answers 200. BOOT_TIMEOUT (default 1500 s) is the budget; a container
# that stopped running ends the wait a minute later - and so does an engine
# that died in its start-up twice: its API process starts it again inside a
# container that stays "running", and logs one DEAD_LINE per death (an engine
# that died five times kept the rig down 18 min 41 s on 2026-12-07, under a
# container the wait took for alive). DEAD_AFTER=0 turns that off. A serving
# stack gets the PLE table warmed and its boot marks read into the status
# file.
# A stack that does not serve is replaced by the fallback launcher the same
# way, so the rig is never left down by a failed boot; if that fails too, the
# last line says DOWN. A kill after the stop puts the fallback back as well.
# Verdict: runs/jump-next/switch-<stamp>.status, one line per mark; the last
# is SWITCHED to <launcher> in N s | FELL BACK to <launcher> in N s | DOWN |
# ABORT. The log of the container that was replaced and of a failed one, and
# the launch outputs, are kept beside it.
set -u
GO=${1:?launcher under /root/qwen38fn}
BACK=${2:?fallback launcher under /root/qwen38fn}
RUN=/root/qwen38fn
T=$RUN/tools
J=$RUN/runs/jump-next
mkdir -p "$J"
S=$(date -u +%Y%m%dT%H%M%SZ)
ST="$J/switch-$S.status"
BOOT_TIMEOUT=${BOOT_TIMEOUT:-1500}
STOPPED=0
RESTORING=0
# shellcheck disable=SC1091
source /root/.qwen38fn_env

code() {
  curl -s -m 10 -o /dev/null -w '%{http_code}' \
    -H "Authorization: Bearer $QWEN38FN_API_KEY" http://127.0.0.1:8080/v1/models
}
mark() { echo "$(date -u +%FT%TZ) $*" | tee -a "$ST"; }
# the default of a launcher's variable: BASE=${BASE:-<default>}
default() { sed -nE "s/^$1=\\\$\\{$1:-([^}]*)\\}.*/\\1/p" "$RUN/$2" | head -n 1; }

# The line the API process prints when the engine core fails to start
# (RuntimeError: Engine core initialization failed. See root cause above.):
# in the logs of 2026-12-05/06 it is in the one failed boot and in none of
# the 23 healthy ones.
DEAD_LINE=${DEAD_LINE:-Engine core initialization failed}
DEAD_AFTER=${DEAD_AFTER:-2}
deaths() { docker logs qwen-intel 2>&1 | grep -cF "$DEAD_LINE"; }

# 0 when /v1/models answers 200; gives up after $1 s, or a minute after the
# container stopped running.
wait_healthy() {
  local end=$(( $(date +%s) + $1 )) dead=0
  while [ "$(date +%s)" -lt "$end" ]; do
    [ "$(code)" = 200 ] && return 0
    case "$(docker inspect -f '{{.State.Status}}' qwen-intel 2>/dev/null)" in
      running) dead=0 ;;
      *) dead=$((dead + 1)); [ "$dead" -ge 6 ] && return 1 ;;
    esac
    sleep 10
  done
  return 1
}

warm() {
  local out="$J/switch-$S-warm.out" rc
  timeout --foreground 2400 bash "$T/ple-autowarm.sh" --once > "$out" 2>&1; rc=$?
  mark "WARM rc=$rc $(grep -oE 'resident=[0-9.]+/[0-9.]+GiB \([0-9.]+%\)' "$out" | tail -n 1)"
}

# the launcher's own line about the overlay, and the engine's about the KV cache
boot_marks() {  # $1 = launch output
  mark "overlay: $(grep -m1 -E '^overlay: ' "$1" | cut -c1-200)"
  docker logs qwen-intel 2>&1 | grep -E 'GPU KV cache size|Maximum concurrency|Application startup complete' | tail -n 3 \
    | cut -c1-200 | while read -r l; do mark "boot: $l"; done
  mark "container: $(docker inspect -f '{{.Config.Image}} started {{.State.StartedAt}} restarts {{.RestartCount}} policy {{.HostConfig.RestartPolicy.Name}} binds {{len .HostConfig.Binds}}' qwen-intel)"
}

try() {  # $1 = launcher, $2 = label; 0 when it serves
  ( cd "$RUN" && bash "$1" ) > "$J/switch-$S-$2.launch.out" 2>&1 \
    || mark "$2: launch rc=$?"
  local t0=$(date +%s) dead
  while [ $(( $(date +%s) - t0 )) -lt "$BOOT_TIMEOUT" ]; do
    if [ "$(code)" = 200 ]; then
      mark "$2: HTTP 200 after $(( $(date +%s) - t0 )) s ($(docker inspect -f '{{.Config.Image}}' qwen-intel))"
      return 0
    fi
    if [ "$DEAD_AFTER" -gt 0 ]; then
      dead=$(deaths)
      if [ "$dead" -ge "$DEAD_AFTER" ]; then
        mark "$2: the engine died in its start-up $dead times after $(( $(date +%s) - t0 )) s"
        return 1
      fi
    fi
    case "$(docker inspect -f '{{.State.Status}}' qwen-intel 2>/dev/null)" in
      running) ;;
      *) sleep 60; [ "$(code)" = 200 ] && continue; break ;;
    esac
    sleep 5
  done
  mark "$2: not serving after $(( $(date +%s) - t0 )) s"
  return 1
}

on_exit() {
  if [ "$STOPPED" = 1 ] && [ "$RESTORING" = 0 ] && [ "$(code)" != 200 ]; then
    RESTORING=1; mark "exit with the rig down: putting $BACK back"
    docker rm -f qwen-intel > /dev/null 2>&1
    if try "$BACK" fallback; then mark "FELL BACK to $BACK"; else mark "DOWN: neither stack serves - needs a hand"; fi
  fi
}
trap on_exit EXIT

echo "switch $S: $GO, fallback $BACK, boot timeout ${BOOT_TIMEOUT}s" > "$ST"
fail() { mark "ABORT: $*"; exit 1; }
for f in "$GO" "$BACK"; do [ -f "$RUN/$f" ] || fail "missing $RUN/$f"; done
GB=$(default BASE "$GO"); GI=$(default IMAGE "$GO"); GF=$(default FORK "$GO")
[ -n "$GB" ] && [ -n "$GI" ] && [ -n "$GF" ] || fail "cannot read the defaults of $GO"
docker image inspect "$GI" > /dev/null 2>&1 || fail "image $GI is not on the rig"
[ -e "$GF/vllm" ] || fail "fork tree not found: $GF/vllm"
[ -z "$(git -C "$GF" status --porcelain)" ] || fail "$GF has uncommitted changes"
git -C "$GF" merge-base --is-ancestor "$GB" HEAD || fail "$GF does not descend from $GB"
NO=$(git -C "$GF" diff --name-only --diff-filter=AM "$GB" HEAD -- vllm | grep -c '\.py$')
[ "$NO" -gt 0 ] || fail "$GF changes no .py under vllm/ against $GB"
mark "PREFLIGHT ok: $GO = $GI + $GF ($(git -C "$GF" rev-parse --short=10 HEAD), $(git -C "$GF" branch --show-current)), overlay $NO files; fallback $BACK"
[ -f "$T/ple-autowarm.sh" ] || fail "missing $T/ple-autowarm.sh"

docker logs qwen-intel > "$J/switch-$S-before.dockerlog" 2>&1
mark "before: $(docker inspect -f '{{.Config.Image}} since {{.State.StartedAt}}' qwen-intel 2>/dev/null), /v1/models $(code)"
T0=$(date +%s)
docker stop -t 30 qwen-intel; STOPPED=1
mark "stopped the serving container"
if try "$GO" go; then
  warm
  boot_marks "$J/switch-$S-go.launch.out"
  mark "SWITCHED to $GO in $(( $(date +%s) - T0 )) s"
  exit 0
fi
RESTORING=1
docker logs qwen-intel > "$J/switch-$S-failed.dockerlog" 2>&1
mark "falling back to $BACK"
docker rm -f qwen-intel > /dev/null 2>&1
if try "$BACK" fallback; then
  warm
  mark "FELL BACK to $BACK in $(( $(date +%s) - T0 )) s"
  exit 1
fi
mark "DOWN: neither stack serves - needs a hand"
exit 1
