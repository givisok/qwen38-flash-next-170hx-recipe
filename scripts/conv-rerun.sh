#!/bin/bash
# conv-rerun.sh - inside CT 101, detached: rerun the trial arm of the #52905
# trial on an idle server. Waits until the server has been idle for 60 s
# (no running request, no decode step), runs conv-arm.sh, then checks that the
# arm saw no foreign traffic: every sd_bench window must show the prompt token
# count of the clean base arm (3171). Up to 3 attempts, 40 min of waiting each.
# Log: /root/qwen38fn/runs/nd/conv-rerun.log (last line starts with RERUN:)
set -u
S=/root/qwen38fn/runs/nd
Q=$S/qdm_metrics.py
L=$S/conv-rerun.log
# shellcheck disable=SC1091
source /root/.qwen38fn_env
: > "$L"
say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$L"; }
for attempt in 2 3 4; do
  ok=0; t0=$(date +%s); waited=0
  while [ $(( $(date +%s) - t0 )) -lt 2400 ]; do
    python3 "$Q" snap /tmp/w.a.json; sleep 10; python3 "$Q" snap /tmp/w.b.json
    d=$(python3 "$Q" delta /tmp/w.a.json /tmp/w.b.json); r=$(python3 "$Q" running)
    if [ "$r" = "0" ] && ! echo "$d" | grep -qE "steps=[1-9]"; then ok=$((ok + 1)); else ok=0; fi
    [ "$ok" -ge 6 ] && break
  done
  rm -f /tmp/w.a.json /tmp/w.b.json
  if [ "$ok" -lt 6 ]; then say "RERUN: giving up, the server was not idle for 60 s within 40 min"; exit 1; fi
  say "RERUN attempt $attempt: server idle for 60 s, starting the arm"
  TAG=conv-trial$attempt-$(date -u +%Y%m%dT%H%M%SZ)
  bash "$S/conv-arm.sh" "$TAG"
  bad=$(grep -E "sd_bench [1-6] rc=" "$S/$TAG.status" | grep -vc "prompt=3171 tok")
  if grep -q "CONV ARM DONE" "$S/$TAG.status" && [ "$bad" = 0 ] && [ "$(python3 "$Q" running)" = 0 ]; then
    say "RERUN: $TAG clean (6 sd_bench windows at prompt=3171, server idle at the end)"
    exit 0
  fi
  echo "$(date -u +%FT%TZ) DISCARDED: foreign traffic or a failed step (windows off prompt=3171: $bad)" >> "$S/$TAG.status"
  say "RERUN: $TAG contaminated or failed (windows off prompt=3171: $bad), next attempt"
done
say "RERUN: three attempts, none clean"
exit 1
