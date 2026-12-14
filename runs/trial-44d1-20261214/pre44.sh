#!/bin/bash
# pre44.sh - on the production that serves, before the server-down trial of
# 2026-12-14: the before pass (the lanes against N and one storm), then the
# baseline arm (the whole measurement set, about 35 min) - one detached chain
# (scripts/ct.sh launch takes no argument), on a quiet server, after the
# preparation and the gates. Nothing here touches the config, the container
# or the trees. Each step's rc is taken before anything else is printed.
# <trial directory>/pre44.log; the last line is PRE DONE.
set -u
RUN=/root/qwen38fn
D=$RUN/runs/nd/trial-44d1-20261214
LOG=$D/pre44.log
BEFORE=${BEFORE:-$D/before44.sh}
BASELINE=${BASELINE:-$D/baseline44.sh}
say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }
healthy() {
  if [ -n "${HEALTHY_CMD:-}" ]; then ( eval "$HEALTHY_CMD" )
  else [ "$(curl -s -m 10 -o /dev/null -w '%{http_code}' http://127.0.0.1:8080/health)" = 200 ]; fi
}
: > "$D/pre44.start"
healthy || { say "NOT STARTED: nothing serves - the before pass and the baseline arm are not taken"; exit 1; }
[ -z "$(docker ps --format '{{.Names}}' | /usr/bin/grep -v '^qwen-intel$')" ] || { say "NOT STARTED: another container runs: $(docker ps --format '{{.Names}}' | /usr/bin/grep -v '^qwen-intel$' | tr '\n' ' ')"; exit 1; }
say "1/2 the before pass (the lanes against N, one storm)"
timeout 1500 bash "$BEFORE" >> "$LOG" 2>&1
rc=$?
say "the before pass rc=$rc"
if [ "$rc" != 0 ] || ! /usr/bin/grep -q 'before done' "$D/before44.log" 2>/dev/null; then
  say "FAILED: the before pass did not end with its done line (rc=$rc) - the baseline arm is not started"
  exit 1
fi
say "2/2 the baseline arm (about 35 min)"
timeout 3600 bash "$BASELINE" >> "$LOG" 2>&1
rc=$?
tag=$(cat "$D/baseline.tag" 2>/dev/null)
say "the baseline arm rc=$rc, tag ${tag:-none}"
if [ "$rc" != 0 ] || [ -z "$tag" ] || ! /usr/bin/grep -qE 'ARM done' "$RUN/runs/jump-next/$tag.status" 2>/dev/null; then
  say "PRE FAILED: the baseline arm $tag is not done (rc=$rc)"
  exit 1
fi
say "PRE DONE: baseline $tag; health $(healthy && echo 200 || echo down)"
