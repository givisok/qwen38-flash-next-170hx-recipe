#!/bin/bash
# switch-stack.sh jump|old - replace the serving container and wait until it
# serves. Inside CT 101, detached (it must outlive the ssh it started from):
#
#   pct exec 101 -- bash -c 'setsid nohup bash /root/qwen38fn/runs/jump/scripts/switch-stack.sh jump >/dev/null 2>&1 &'
#
#   jump : /root/qwen38fn/run-qwen38fn-jump.sh  (the fork re-ported onto main)
#   old  : /root/qwen38fn/run-qwen38fn.sh        (the pinned base + the fork)
#
# The serving container is stopped (an explicit docker stop beats the
# unless-stopped policy), the asked-for launcher is run, and /v1/models is
# polled with the key until it answers 200. BOOT_TIMEOUT (default 1500 s) is
# the budget; a container that stopped running ends the wait a minute later.
# If the asked-for stack does not serve, the other launcher is run instead,
# so the rig is never left down by a failed boot; if that fails too, the last
# line says DOWN.
# Verdict: runs/jump/switch-<stamp>.status, one line per mark; the last is
# SWITCHED to <which> in N s | FELL BACK in N s | DOWN | ABORT. The log of
# the container that was replaced and of a failed one are kept beside it.
set -u
WHICH=${1:?jump|old}
J=/root/qwen38fn/runs/jump
RUN=/root/qwen38fn
mkdir -p "$J"
S=$(date -u +%Y%m%dT%H%M%SZ)
ST="$J/switch-$S.status"
BOOT_TIMEOUT=${BOOT_TIMEOUT:-1500}
case "$WHICH" in
  jump) GO=run-qwen38fn-jump.sh; BACK=run-qwen38fn.sh ;;
  old) GO=run-qwen38fn.sh; BACK=run-qwen38fn-jump.sh ;;
  *) echo "usage: $0 jump|old" >&2; exit 2 ;;
esac
# shellcheck disable=SC1091
source /root/.qwen38fn_env

code() {
  curl -s -m 10 -o /dev/null -w '%{http_code}' \
    -H "Authorization: Bearer $QWEN38FN_API_KEY" http://127.0.0.1:8080/v1/models
}
mark() { echo "$(date -u +%FT%TZ) $*" | tee -a "$ST"; }

try() {  # $1 = launcher, $2 = label
  ( cd "$RUN" && bash "$1" ) > "$J/switch-$S-$2.launch.out" 2>&1 \
    || mark "$2: launch rc=$?"
  local t0=$(date +%s) dead=0
  while [ $(( $(date +%s) - t0 )) -lt "$BOOT_TIMEOUT" ]; do
    if [ "$(code)" = 200 ]; then
      mark "$2: HTTP 200 after $(( $(date +%s) - t0 )) s ($(docker inspect -f '{{.Config.Image}}' qwen-intel))"
      return 0
    fi
    case "$(docker inspect -f '{{.State.Status}}' qwen-intel 2>/dev/null)" in
      running) dead=0 ;;
      *) dead=$((dead + 1)); [ "$dead" -ge 12 ] && break ;;
    esac
    sleep 5
  done
  mark "$2: not serving after $(( $(date +%s) - t0 )) s"
  return 1
}

[ -f "$RUN/$GO" ] || { mark "ABORT: missing $RUN/$GO"; exit 1; }
[ -f "$RUN/$BACK" ] || { mark "ABORT: missing $RUN/$BACK"; exit 1; }
docker logs qwen-intel > "$J/switch-$S-before.dockerlog" 2>&1
mark "before: $(docker inspect -f '{{.Config.Image}} since {{.State.StartedAt}}' qwen-intel 2>/dev/null), /v1/models $(code)"
T0=$(date +%s)
docker stop -t 30 qwen-intel
mark "stopped the serving container"
if try "$GO" "$WHICH"; then
  mark "SWITCHED to $WHICH in $(( $(date +%s) - T0 )) s"
  exit 0
fi
docker logs qwen-intel > "$J/switch-$S-failed.dockerlog" 2>&1
mark "falling back to the other stack"
if try "$BACK" "fallback"; then
  mark "FELL BACK in $(( $(date +%s) - T0 )) s"
  exit 1
fi
mark "DOWN: neither stack serves - needs a hand"
exit 1
