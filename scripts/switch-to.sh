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
# One switch at a time: the run holds LOCK with flock, and a second one
# ends with "another switch runs" before it writes a word (2026-12-09: two
# fought for the one container name, and the EXIT trap of the older removed
# the production container the younger had just launched). A TERM or HUP
# ends the switch through that trap as well - except while the system shuts
# down: then nothing is removed and nothing is launched, only a container
# this switch had stopped is started again, so that it comes back after the
# boot (2026-12-09 18:36 MSK: the trap of a switch that was dying with the
# host launched the fallback over the daemon's own death). The trap and the
# fallback remove the container that served before the switch and the one
# the switch launched, nothing else: another's container is left alone and
# waited for.
# Before the stop as well: docker must have its DOCKER chain in the nat
# table. An nftables flush takes it away, and then no container can publish
# a port (2026-12-09: 9 min 20 s down) - without it the switch is ABORT
# while the running container still serves. PREFLIGHT_ONLY=1 ends after the
# checks.
# Verdict: runs/jump-next/switch-<stamp>.status, one line per mark; the last
# is SWITCHED to <launcher> in N s | FELL BACK to <launcher> in N s | DOWN |
# ABORT | SIGNALED. The log of the container that was replaced and of a
# failed one, and the launch outputs, are kept beside it.
# RUN= and QWEN38FN_ENV= exist for the mock test
# (tests/switch-to-mock-test.sh);
# on the rig they keep their defaults.
set -u
GO=${1:?launcher under /root/qwen38fn}
BACK=${2:?fallback launcher under /root/qwen38fn}
RUN=${RUN:-/root/qwen38fn}
T=$RUN/tools
J=$RUN/runs/jump-next
LOCK=$J/switch.lock
mkdir -p "$J"
exec 9> "$LOCK" || exit 3
if ! flock -n 9; then
  echo "switch-to.sh: another switch runs (it holds $LOCK) - not started; its status: $(ls -t "$J"/switch-*.status 2>/dev/null | head -n 1)" >&2
  exit 3
fi
S=$(date -u +%Y%m%dT%H%M%SZ)
ST="$J/switch-$S.status"
BOOT_TIMEOUT=${BOOT_TIMEOUT:-1500}
STOPPED=0
RESTORING=0
SIGNALED=
PREV_ID=
LAUNCHED_ID=
HOW=
# shellcheck disable=SC1091
source "${QWEN38FN_ENV:-/root/.qwen38fn_env}"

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
  timeout --foreground 2400 bash "$T/ple-autowarm.sh" --once > "$out" 2>&1 9>&-; rc=$?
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
  ( cd "$RUN" && bash "$1" ) > "$J/switch-$S-$2.launch.out" 2>&1 9>&- \
    || mark "$2: launch rc=$?"
  # what holds the name once our launcher has returned is this switch's -
  # a launch that died at the port leaves one in "created"
  LAUNCHED_ID=$(docker inspect -f '{{.Id}}' qwen-intel 2>/dev/null)
  local t0=$(date +%s) dead
  while [ $(( $(date +%s) - t0 )) -lt "$BOOT_TIMEOUT" ]; do
    if [ "$(code)" = 200 ]; then
      # 200 from a container this launch did not make is not this stack's
      if [ -n "$LAUNCHED_ID" ] && [ "$(docker inspect -f '{{.Id}}' qwen-intel 2>/dev/null)" != "$LAUNCHED_ID" ]; then
        mark "$2: another's container answers 200 ($(docker inspect -f '{{.Config.Image}}' qwen-intel 2>/dev/null)), not the one $2 launched"
        return 1
      fi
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

shutting_down() {
  [ -e /run/systemd/shutdown/scheduled ] && return 0
  systemctl list-jobs --no-legend 2>/dev/null | awk '$2 ~ /^(shutdown|reboot|halt|poweroff|kexec)\.target$/ { found = 1 } END { exit !found }'
}

# removes the container that served before the switch or the one the switch
# launched; 1 when nothing is to remove - or when another's holds the name,
# which is then left alone
drop_ours() {
  local id
  id=$(docker inspect -f '{{.Id}}' qwen-intel 2>/dev/null) || return 0
  if [ "$id" != "$PREV_ID" ] && { [ -z "$LAUNCHED_ID" ] || [ "$id" != "$LAUNCHED_ID" ]; }; then
    mark "the container holding the name ($(docker inspect -f '{{.Config.Image}}, {{.State.Status}}' qwen-intel 2>/dev/null)) neither served before this switch nor was launched by it: left as it is"
    return 1
  fi
  docker rm -f qwen-intel > /dev/null 2>&1
}

restore() {  # the fallback after a failed switch: 0 when the rig serves; HOW says by what
  HOW=foreign
  if drop_ours; then
    HOW=launched
    try "$BACK" fallback && return 0
  elif wait_healthy "$BOOT_TIMEOUT"; then
    mark "the container that holds the name serves: left as it is"
    return 0
  fi
  mark "DOWN: neither stack serves - needs a hand"
  return 1
}

on_exit() {
  local rc=$?
  if [ -n "$SIGNALED" ] && shutting_down; then
    # the daemon goes down with us: a launch here would race its death, and
    # a removal could leave nothing to come back after the boot
    if [ "$STOPPED" = 1 ] && [ -z "$LAUNCHED_ID" ] \
       && [ "$(docker inspect -f '{{.State.Status}}' qwen-intel 2>/dev/null)" != running ]; then
      docker start qwen-intel > /dev/null 2>&1 \
        && mark "the container this switch had stopped is started again: it comes back after the boot"
    fi
    mark "SIGNALED ($SIGNALED) while the system shuts down: nothing removed, nothing launched - the container as it is comes back after the boot$( [ "$LAUNCHED_ID" = "" ] || echo "; it is the one this switch launched - switch to production if that is not it")"
    exit 143
  fi
  if [ "$STOPPED" = 1 ] && [ "$RESTORING" = 0 ] && [ "$(code)" != 200 ]; then
    RESTORING=1; mark "exit with the rig down: putting $BACK back"
    restore && [ "$HOW" = launched ] && mark "FELL BACK to $BACK"
  fi
  exit "$rc"
}
trap on_exit EXIT
on_signal() { SIGNALED=$1; exit 143; }  # the EXIT trap does the rest
trap 'on_signal TERM' TERM
trap 'on_signal HUP' HUP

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
# docker publishes the port through the nat table; without the chain every
# launch ends rc=125 "Unable to enable DNAT rule" - after the stop. The
# running container keeps serving, so the right move is not to start.
iptables -t nat -S DOCKER > /dev/null 2>&1 \
  || fail "docker cannot publish a port: no DOCKER chain in the nat table (an nftables flush takes it away) - restart docker in CT 101 first; the serving container is not touched"
mark "PREFLIGHT ok: $GO = $GI + $GF ($(git -C "$GF" rev-parse --short=10 HEAD), $(git -C "$GF" branch --show-current)), overlay $NO files; fallback $BACK"
[ -f "$T/ple-autowarm.sh" ] || fail "missing $T/ple-autowarm.sh"
if [ "${PREFLIGHT_ONLY:-0}" = 1 ]; then mark "PREFLIGHT ONLY: nothing stopped"; exit 0; fi

docker logs qwen-intel > "$J/switch-$S-before.dockerlog" 2>&1
PREV_ID=$(docker inspect -f '{{.Id}}' qwen-intel 2>/dev/null)
mark "before: $(docker inspect -f '{{.Config.Image}} since {{.State.StartedAt}}' qwen-intel 2>/dev/null), /v1/models $(code)"
T0=$(date +%s)
STOPPED=1  # from here the rig is this switch's to bring back: the trap reads it
docker stop -t 30 qwen-intel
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
if restore && [ "$HOW" = launched ]; then
  warm
  mark "FELL BACK to $BACK in $(( $(date +%s) - T0 )) s"
fi
exit 1
