#!/bin/bash
# rerun-port-when-quiet.sh - the port's rig half again when the rig is free:
# no request finished and none running for QUIET minutes in a row, outside
# 02:00-08:00 MSK (the prep's own rule), before DEADLINE seconds; then the
# watch runner with the same patch (the suites finished today are taken as
# they are, only the missing ones run), followed to its verdict.
REC=/home/givis/ZCodeProject/qwen38-flash-next-170hx-recipe
PATCH=/home/givis/Projects/vllm/rebase-rc0/on-main-a7969e711d-20261210.diff
BASE=a7969e711d0c399ab6e652d833873969d54ad5e4
QUIET=${QUIET:-20}
DEADLINE=${DEADLINE:-50400}
t0=$(date +%s); last=""; since=""
while [ $(( $(date +%s) - t0 )) -lt "$DEADLINE" ]; do
  now=$(date +%s)
  h=$(TZ=Europe/Moscow date +%H)
  case "$h" in 02|03|04|05|06|07) last=""; since=""; sleep 600; continue ;; esac
  c=$(bash "$REC/scripts/ct.sh" exec '. /root/.qwen38fn_env; m() { curl -s -m 10 -H "Authorization: Bearer $QWEN38FN_API_KEY" http://127.0.0.1:8080/metrics; }; echo "$(m | grep -E "^vllm:request_success_total\{" | awk "{s+=\$2} END {printf \"%d\", s}")/$(m | grep -E "^vllm:num_requests_(running|waiting)\{" | awk "{s+=\$2} END {print s+0}")/$(ps -eo cmd | grep -cE "[s]witch-to\.sh|[f]ullchain|[d]raft_probe|[u]pstream-prep|[d]ts-trial")"' 2>/dev/null | tail -n 1)
  case "$c" in
    */0/0) if [ "$c" = "$last" ]; then :; else last="$c"; since=$now; fi ;;
    *) last=""; since="" ;;
  esac
  if [ -n "$since" ] && [ $(( now - since )) -ge $(( QUIET * 60 )) ]; then
    echo "quiet for $QUIET minutes at $(TZ=Europe/Moscow date '+%H:%M:%S MSK'): starting the rig half again"
    cd "$REC" && NEW_BASE=$BASE bash scripts/upstream-run.sh --diff "$PATCH" 2>&1 | /usr/bin/grep -viE 'api[_-]?key|secret|password|bearer' | cut -c1-420
    echo "runner rc=${pipestatus[1]} at $(TZ=Europe/Moscow date '+%H:%M:%S MSK')"
    exit 0
  fi
  sleep 60
done
echo "the rig was not quiet for $QUIET minutes before the deadline ($(TZ=Europe/Moscow date '+%H:%M:%S MSK')): the rig half not started again"
exit 3
