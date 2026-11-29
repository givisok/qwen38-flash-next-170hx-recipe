#!/bin/bash
# ple-autowarm.sh - keep the PLE table of the qwen38fn stack page-cache-resident.
#
# Why: every vLLM start loads 85 GiB of weights through the page cache. The
# loader touches each weight page twice (mmap fault + CPU copy), which puts
# 24-39 GiB of weight shards on the active file LRU; they outlive the boot and
# the kernel reclaims the once-read PLE pages instead. Result: the 47.7 GiB PLE
# table sits at ~25-28% after every start (plain `cat` warms plateau at 57%)
# and decode runs in the slow "post-wash" class until somebody warms it.
# ple_resident.py --drop-weights --warm is the fix (three boots, 2026-11-28).
#
# Modes:
#   --watch  (default, run by ple-autowarm.service): notice every new start of
#            the container, wait until the server answers, warm. Every
#            CHECK_S seconds re-check residency and re-warm if it dropped.
#   --once   wait for the server, warm once, exit (manual use / tests).
#            PLE_AUTOWARM_NOWAIT=1 skips the wait.
#
# It only reshuffles the page cache: nothing is written, the server is not
# touched. The api key is read from the prod yml and never logged.
# Rollback: systemctl disable --now ple-autowarm.service
set -u
RUN=${PLE_AUTOWARM_RUN:-/root/qwen38fn}   # the test drive points this at a sandbox
T=$RUN/tools
LOG=$RUN/runs/ple-autowarm.log
CONTAINER=${CONTAINER:-qwen-intel}
BASE=${PLE_AUTOWARM_BASE:-http://127.0.0.1:8080}
WAIT_S=${PLE_AUTOWARM_WAIT_S:-1800}    # max wait for a server that never answers
CHECK_S=${PLE_AUTOWARM_CHECK_S:-900}   # residency re-check interval in --watch
MIN_PCT=${PLE_AUTOWARM_MIN_PCT:-98}    # re-warm below this residency
POLL_S=${PLE_AUTOWARM_POLL_S:-5}       # health poll interval
LOOP_S=${PLE_AUTOWARM_LOOP_S:-30}      # main loop interval
MODE=${1:---watch}

mkdir -p "$RUN/runs"
log() { echo "$(date -u +%FT%TZ) $*" >> "$LOG"; }
KEY=$(awk '/^api-key:/{print $2}' "$RUN/configs/awq-1m-fp8-ssmbf16-mtp4-ngram.yml")
if [ -z "$KEY" ]; then
  log "no api key in the prod yml - cannot poll the server, exiting"
  exit 1
fi

healthy() {
  [ "$(curl -s -m 5 -o /dev/null -w '%{http_code}' \
        -H "Authorization: Bearer $KEY" "$BASE/v1/models")" = "200" ]
}

# "container id + start time": changes on every start, restart or re-create.
instance() {
  docker inspect -f '{{.Id}} {{.State.StartedAt}}' "$CONTAINER" 2>/dev/null
}

residency() {  # prints the summary line of ple_resident.py
  python3 "$T/ple_resident.py" 2>&1
}

pct_of() {  # 0-100 from a summary line, empty if unparsable
  echo "$1" | grep -oE 'resident=[0-9.]+/[0-9.]+GiB \([0-9.]+%\)' | head -1 \
    | grep -oE '\([0-9.]+%\)' | tr -d '()%'
}

below_min() {  # true when the summary line shows a residency under MIN_PCT
  local p
  p=$(pct_of "$1")
  [ -n "$p" ] && awk -v p="$p" -v m="$MIN_PCT" 'BEGIN { exit !(p + 0 < m + 0) }'
}

warm() {  # $1 = reason
  local before rc
  before=$(residency)
  log "warm ($1); before: $before"
  if ! below_min "$before"; then
    log "already resident - nothing to do"
    return 0
  fi
  rc=0
  python3 "$T/ple_resident.py" --drop-weights --warm >> "$LOG" 2>&1 || rc=$?
  log "after: $(residency) (rc=$rc)"
  if healthy; then log "server 200 after the warm"; else log "WARNING: no 200 from the server after the warm"; fi
  return $rc
}

wait_healthy() {  # 0 once the server answered 3 polls in a row, 1 on timeout
  local t0 ok
  t0=$(date +%s); ok=0
  while [ "$ok" -lt 3 ]; do
    if [ $(( $(date +%s) - t0 )) -gt "$WAIT_S" ]; then return 1; fi
    if healthy; then ok=$((ok + 1)); else ok=0; fi
    sleep "$POLL_S"
  done
  return 0
}

case "$MODE" in
  --once)
    if [ "${PLE_AUTOWARM_NOWAIT:-0}" = 1 ] || wait_healthy; then
      warm "manual --once"
    else
      log "no server at $BASE within ${WAIT_S}s - nothing to warm"
    fi
    tail -n 4 "$LOG"
    ;;
  --watch)
    log "watching container '$CONTAINER' at $BASE (check every ${CHECK_S}s, min ${MIN_PCT}%)"
    seen=""; last_check=0
    while true; do
      id=$(instance)
      if [ -n "$id" ] && [ "$id" != "$seen" ]; then
        if wait_healthy; then
          warm "new server instance ${id:0:12}"
        else
          log "instance ${id:0:12} did not answer within ${WAIT_S}s - skipping it"
        fi
        # Remember the instance that was handled, not whatever is running
        # now: a container that started while this one was being warmed
        # (a quick switch) reloaded the weights and evicted the PLE again,
        # so the next pass must see it as new and warm it too (2026-11-29:
        # three switches in an hour left the third one cold for 15 min).
        seen="$id"
        last_check=$(date +%s)
      fi
      if [ -n "$seen" ] && [ $(( $(date +%s) - last_check )) -ge "$CHECK_S" ]; then
        last_check=$(date +%s)
        if healthy; then
          before=$(residency)
          if below_min "$before"; then warm "periodic check"; fi
        fi
      fi
      # keep the log small: last 400 lines are plenty
      if [ "$(wc -l < "$LOG")" -gt 2000 ]; then
        tail -n 400 "$LOG" > "$LOG.tmp" && cat "$LOG.tmp" > "$LOG" && rm -f "$LOG.tmp"
      fi
      sleep "$LOOP_S"
    done
    ;;
  *)
    echo "usage: ple-autowarm.sh [--watch | --once]" >&2
    exit 2
    ;;
esac
