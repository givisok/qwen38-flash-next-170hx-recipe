#!/bin/bash
# Repo copy of the rig's /root/qwen38fn/runs/nd/fix/abchain.sh (paths inside are the rig's).
# abchain.sh - the fresh-boot A/B after the fix (the user's request of
# 2026-12-06 03:46 MSK: all the usual tests, make sure all is OK). The first
# full arm on the fixed stack read the cached-prefix ladder 7-15 % slower
# than the base trial's arm of the morning (same base, same config, PLE at
# 100 % in both), and the usual kit showed long replies without their codes.
# Both stacks of the same base get a fresh boot and the same arm, then the
# fixed stack is back:
#   1. a fresh boot of the fixed tree (2dce32109a), the arm
#   2. a fresh boot of the tree before the fix (2cabe59d6e, the rollback
#      launcher), the same arm
#   3. back to the fixed tree; the final checks; the compares
# The arm: the PLE warm as ab_run.sh does it, then ab_batt's ladder, parallel
# turns, cold prefill, the logprob gate and contention (5 reps); the
# recall-your-own-reply probe with the tag of tonight's first arm (the same
# six prompts, paired); the 4-agent stress probe eight times (replies kept).
# Only on an idle server; never leaves the rig down.
# Status: runs/nd/abchain.status (last line ABCHAIN DONE (OK) | otherwise)
set -u
cd /root/qwen38fn
. /root/.qwen38fn_env
S=runs/nd/abchain.status
mkdir -p runs/nd/logs
exec >> runs/nd/logs/abchain.log 2>&1
say() { echo "$(date -u +%FT%TZ) $*" | tee -a $S; }
metrics() { curl -s -m 10 -H "Authorization: Bearer $QWEN38FN_API_KEY" http://127.0.0.1:8080/metrics; }
load() { metrics | grep -E '^vllm:num_requests_(running|waiting)\{' | awk '{s+=$2} END {print s+0}'; }
finished() { metrics | grep -E '^vllm:request_success_total\{' | awk '{s+=$2} END {printf "%d", s}'; }
health() { curl -s -m 10 -o /dev/null -w '%{http_code}' -H "Authorization: Bearer $QWEN38FN_API_KEY" http://127.0.0.1:8080/v1/models; }
ple() { python3 tools/ple_resident.py 2>&1 | tail -n 1 | grep -o 'resident=[^(]*([0-9.]*%)'; }
bound() { docker inspect -f '{{range .Mounts}}{{.Source}} {{end}}' qwen-intel 2>/dev/null | grep -oE '/root/src/vllm-jump/[a-z0-9-]+' | sort | uniq -c | tr -s ' \n' ' '; }
ontree() { docker inspect -f '{{range .Mounts}}{{.Source}} {{end}}' qwen-intel 2>/dev/null | tr ' ' '\n' | grep -c "^/root/src/vllm-jump/$1/"; }
gate() {  # an idle server for 30 s; up to 20 min
  local ok=0 t0=$(date +%s)
  while [ $(( $(date +%s) - t0 )) -lt 1200 ]; do
    if [ "$(load)" = 0 ]; then ok=$((ok + 1)); else ok=0; fi
    [ $ok -ge 3 ] && return 0
    sleep 10
  done
  return 1
}
lastmark() { ls -t runs/jump-next/switch-*.status | head -n 1 | xargs tail -n 1 | cut -c1-110; }
YML=/root/qwen38fn/configs/jump-1m-fp8-ssmbf16-mtp4-ngram.yml
GO=run-qwen38fn-jump.sh
PREV=runs/nd/run-qwen38fn-jump.prev-2cabe59d6.sh
PAIR=marlin-all-arm-recall   # the tag base-arm.sh hands to ab_recall.py: the same six prompts as tonight's first arm
arm() {  # arm <tag>
  local T=$1 f0 t0 r
  sleep 60
  say "arm $T: $(docker inspect -f '{{.Config.Image}} started {{.State.StartedAt}}' qwen-intel); binds: $(bound); PLE $(ple); load $(load); finished $(finished)"
  f0=$(finished); t0=$(date +%s)
  python3 tools/ple_resident.py --drop-weights --warm > runs/nd/logs/abchain-$T-ple.out 2>&1
  say "arm $T: PLE warm rc=$? $(ple)"
  timeout --foreground 1800 python3 tools/ab_batt.py "$T" --sections ladder,conc,cold,logprob,contention --reps 5 --yml $YML > runs/nd/logs/abchain-$T-abatt.out 2>&1
  say "arm $T: battery (ladder, conc, cold, logprob, contention; 5 reps) rc=$? in $(( $(date +%s) - t0 )) s; requests $(( $(finished) - f0 ))"
  f0=$(finished); t0=$(date +%s)
  timeout --foreground 1500 python3 tools/ab_recall.py $PAIR > runs/jump-next/abchain-$T-paired-recall.out 2>&1
  r=$?
  cp runs/mnbt-ab/$PAIR-recall.json runs/mnbt-ab/abchain-$T-paired-recall.json 2>/dev/null
  say "arm $T: recall (the prompts of tonight's first arm, paired) rc=$r in $(( $(date +%s) - t0 )) s; requests $(( $(finished) - f0 ))"
  grep -E 'SUMMARY|codes  |identical answers|FIRST/LAST|quotation|word overlap' runs/jump-next/abchain-$T-paired-recall.out | cut -c1-230 | while read -r l; do say "  $T | $l"; done
  for i in 1 2 3 4 5 6 7 8; do
    f0=$(finished); t0=$(date +%s)
    python3 runs/nd/pub/stress_texts.py "$T-s$i" 4 2200 > runs/nd/logs/abchain-$T-s$i.out 2>&1
    r=$?
    say "arm $T: stress $i rc=$r in $(( $(date +%s) - t0 )) s; requests $(( $(finished) - f0 )): $(grep SUMMARY runs/nd/logs/abchain-$T-s$i.out | sed 's/^SUMMARY //' | cut -c1-150)"
    grep -E '^ +[0-9]+ +\|' runs/nd/logs/abchain-$T-s$i.out | cut -c1-150 | while read -r l; do say "  $T |   $l"; done
  done
  say "arm $T: over; load $(load); PLE $(ple)"
}
switch() {  # switch <n> <go> <fallback>
  local n=$1 go=$2 back=$3
  gate || say "WARNING: the server did not become idle in 20 min before switch $n (load $(load)); going on"
  bash runs/jump-next/scripts/switch-to.sh $go $back > runs/nd/logs/abchain-switch$n.out 2>&1
  local rc=$?
  say "switch $n ($go, fallback $back) rc=$rc : $(lastmark); binds: $(bound); HTTP $(health)"
  return $rc
}
cmp() {  # cmp <base tag> <test tag>
  python3 -I tools/ab_compare.py runs/mnbt-ab/$1.json runs/mnbt-ab/$2.json > runs/nd/logs/abchain-cmp-$1-vs-$2.out 2>&1
  say "compare $1 | $2 rc=$? : $(grep -E 'fit (base|test)' runs/nd/logs/abchain-cmp-$1-vs-$2.out | tr -s ' ' | tr '\n' ' ' | cut -c1-220)"
}
rm -f $S
[ "$(load)" = 0 ] || { say "ABCHAIN STOPPED: the rig is in use (load $(load))"; exit 1; }
[ -f runs/mnbt-ab/$PAIR-recall.first-full-arm.json ] || cp runs/mnbt-ab/$PAIR-recall.json runs/mnbt-ab/$PAIR-recall.first-full-arm.json
say "fresh-boot A/B: fixed tree 2dce32109a, then the tree before the fix 2cabe59d6e, then back; now: $(docker inspect -f '{{.Config.Image}} started {{.State.StartedAt}}' qwen-intel); binds: $(bound)"
say "== 1. a fresh boot of the fixed stack"
switch 1 $GO $PREV
[ "$(health)" = 200 ] && [ "$(ontree develop-next)" -gt 0 ] || { say "ABCHAIN STOPPED: the fixed stack does not serve after switch 1"; exit 1; }
arm abfix
say "== 2. a fresh boot of the tree before the fix"
switch 2 $PREV $GO
if [ "$(health)" = 200 ] && [ "$(ontree prev-2cabe59d6)" -gt 0 ] && [ "$(ontree develop-next)" -eq 0 ]; then
  arm abpre
else
  say "the tree before the fix is not serving after switch 2; its arm is skipped"
fi
say "== 3. back to the fixed stack"
switch 3 $GO $PREV
V=NOT-OK
if [ "$(health)" = 200 ] && [ "$(ontree develop-next)" -gt 0 ] && [ "$(ontree prev-2cabe59d6)" -eq 0 ]; then V=OK; fi
cmp trial-new-20261205T101856Z abfix
cmp trial-new-20261205T101856Z abpre
cmp abpre abfix
say "end: $(docker inspect -f '{{.State.StartedAt}} restarts {{.RestartCount}} policy {{.HostConfig.RestartPolicy.Name}}' qwen-intel); tree $(git -C /root/src/vllm-jump/develop-next log -1 --format=%h); binds: $(bound); HTTP $(health); PLE $(ple); $(python3 -I runs/nd/idle_check.py | tail -1); errors in the log $(docker logs qwen-intel 2>&1 | grep -ciE 'traceback|error:') ABCHAIN DONE ($V)"
