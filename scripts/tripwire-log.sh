#!/bin/bash
# tripwire-log.sh - one line per hour with the prefix-cache tripwires of the
# qwen38fn serving log (CT 101). Run by tripwire-log.timer.
#
# Why: the fork's rule for the prefix-cache code is "degrade, never crash".
# [partial-cow] and [hash-promote] are the two paths that were engine-killing
# asserts on 2026-11-03/04 - and both crashes came hours after boot (~6 h and
# ~20 h). Today they drop the cache entry and the request prefills more;
# Traceback is any exception, ERROR the engine's own error class. All four
# must stay at 0. A count checked by hand cannot tell WHEN something started;
# an hourly line can.
#
# Every run appends to $LOG:
#   <utc> up=<container uptime> restarts=<n> lines=<n>(+<new>) cow=<new>
#   promote=<new> tb=<new> err=<new> | total: cow= promote= tb= err= |
#   PLE=<residency %> | OK | ALERT
# The interval is the lines appended since the previous run; "total" is since
# the container was created. ALERT = anything non-zero in the interval (the
# matching lines then also go to <log>-alerts.log, because `docker logs` is
# gone with the container). If the log no longer carries the prefix seen last
# time (container re-created, log rotated), the interval is the whole log and
# the line says "realign". The service exits 1 on ALERT, so `systemctl
# --failed` shows it until the next clean hour. If docker cannot give the log
# at all (no such container, docker not up yet), the line ends in NOLOG with
# docker's message instead of a verdict.
#
# Read-only: docker logs, docker inspect, ple_resident.py (mincore).
# Rollback: systemctl disable --now tripwire-log.timer
#
# Test hooks (scripts/tripwire-log-test.sh): LOGSRC=<file> stands in for
# `docker logs`; STATE=, TRIPWIRE_LOG=, TRIPWIRE_NO_DOCKER=1, TRIPWIRE_NO_PLE=1.
set -u
RUN=/root/qwen38fn
LOG=${TRIPWIRE_LOG:-$RUN/runs/tripwire.log}
STATE=${STATE:-/run/tripwire-log.state}   # "<lines> <sha of them>" at the previous run
CONTAINER=${CONTAINER:-qwen-intel}
PLE_SCRIPT=$RUN/tools/ple_resident.py
PAT_ERR='ERROR|EngineCore.*(dead|died)'

mkdir -p "$(dirname "$LOG")"
tmp=$(mktemp /tmp/tripwire-log.XXXXXX) || exit 1
trap 'rm -f "$tmp" "$tmp.new"' EXIT

docker_err=""
if [ -n "${LOGSRC:-}" ]; then
  cp "$LOGSRC" "$tmp" 2>/dev/null || : > "$tmp"
elif [ "${TRIPWIRE_NO_DOCKER:-0}" = 1 ]; then
  : > "$tmp"
elif ! docker logs "$CONTAINER" > "$tmp" 2>&1; then
  # Both streams merged, in the order the json log holds them (stable across
  # reads): vLLM's own log lines are stderr, progress bars stdout. A non-zero
  # exit means the file holds docker's error, not a serving log (NOLOG below).
  docker_err=$(head -c 200 "$tmp" | tr '\n' ' ')
  docker_err=${docker_err% }
  : > "$tmp"
fi
total=$(wc -l < "$tmp" | tr -d ' ')

# Where does the previous run end inside this log?
stored=0 stored_sha=""
[ -f "$STATE" ] && read -r stored stored_sha _ < "$STATE"
case "$stored" in ''|*[!0-9]*) stored=0 ;; esac
prev=$stored
[ "$prev" -gt "$total" ] && prev=0
if [ "$prev" -gt 0 ]; then
  [ "$(head -n "$prev" "$tmp" | sha256sum | cut -d' ' -f1)" = "$stored_sha" ] || prev=0
fi
realign=""
[ "$stored" -gt 0 ] && [ "$prev" = 0 ] && realign=" realign"
tail -n +$(( prev + 1 )) "$tmp" > "$tmp.new"
new=$(( total - prev ))
# Only complete lines are fingerprinted: a trailing line still being written
# must not look like a changed prefix at the next run.
printf '%s %s\n' "$total" "$(head -n "$total" "$tmp" | sha256sum | cut -d' ' -f1)" > "$STATE.tmp" \
  && mv "$STATE.tmp" "$STATE"

cnt() { grep -cE -- "$1" "$2"; true; }   # -E: PAT_ERR alternates
c_cow=$(cnt 'partial-cow' "$tmp.new");  t_cow=$(cnt 'partial-cow' "$tmp")
c_pro=$(cnt 'hash-promote' "$tmp.new"); t_pro=$(cnt 'hash-promote' "$tmp")
c_tb=$(cnt 'Traceback' "$tmp.new");     t_tb=$(cnt 'Traceback' "$tmp")
c_err=$(cnt "$PAT_ERR" "$tmp.new");     t_err=$(cnt "$PAT_ERR" "$tmp")

# container uptime / restart count
up="-" restarts="-"
if [ "${TRIPWIRE_NO_DOCKER:-0}" != 1 ]; then
  if info=$(docker inspect -f '{{.State.StartedAt}} {{.RestartCount}} {{.State.Status}}' "$CONTAINER" 2>/dev/null); then
    read -r started restarts status _ <<< "$info"
    if s=$(date -d "$started" +%s 2>/dev/null) && [ -n "$s" ]; then
      up=$(awk -v s="$s" -v n="$(date +%s)" 'BEGIN { d = n - s; if (d < 0) d = 0
        printf "%dd%02dh%02dm", int(d / 86400), int(d % 86400 / 3600), int(d % 3600 / 60) }')
    fi
    [ "$status" = running ] || up="$up($status)"
  fi
fi

# PLE residency - the same probe the autowarm uses
ple="-"
if [ "${TRIPWIRE_NO_PLE:-0}" != 1 ] && [ -f "$PLE_SCRIPT" ]; then
  p=$(timeout 90 python3 "$PLE_SCRIPT" 2>/dev/null \
      | grep -oE 'resident=[0-9.]+/[0-9.]+GiB \([0-9.]+%\)' | head -1 \
      | grep -oE '\([0-9.]+%\)' | tr -d '()%')
  [ -n "$p" ] && ple="$p%"
fi

ts=$(date -u +%FT%TZ)
status=OK
[ $(( c_cow + c_pro + c_tb + c_err )) -gt 0 ] && status=ALERT
[ -n "$docker_err" ] && status="NOLOG ($docker_err)"
printf '%s up=%s restarts=%s lines=%s(+%s)%s cow=%s promote=%s tb=%s err=%s | total: cow=%s promote=%s tb=%s err=%s | PLE=%s | %s\n' \
  "$ts" "$up" "$restarts" "$total" "$new" "$realign" "$c_cow" "$c_pro" "$c_tb" "$c_err" \
  "$t_cow" "$t_pro" "$t_tb" "$t_err" "$ple" "$status" >> "$LOG"

if [ "$status" = ALERT ]; then
  { echo "== $ts (+$new lines; matching lines of the interval, first 20):"
    grep -E 'partial-cow|hash-promote|Traceback|'"$PAT_ERR" "$tmp.new" | cut -c1-300 | head -20
  } >> "${LOG%.log}-alerts.log"
fi

# keep the log small: the last 500 lines are plenty
if [ "$(wc -l < "$LOG")" -gt 2000 ]; then
  tail -n 500 "$LOG" > "$LOG.tmp" && cat "$LOG.tmp" > "$LOG" && rm -f "$LOG.tmp"
fi
tail -n 1 "$LOG"
[ "$status" != ALERT ]
