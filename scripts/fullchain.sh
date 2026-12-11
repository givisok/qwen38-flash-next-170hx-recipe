#!/bin/bash
# Repo copy of the rig's /root/qwen38fn/runs/nd/fix/fullchain.sh (paths inside are the rig's).
# fullchain.sh - the whole usual set on the serving stack, detached, one
# status line per step (runs/nd/fullchain.status, last line FULLCHAIN DONE |
# FULLCHAIN STOPPED). Every part starts only on an idle server, and the
# request counters are written at both ends of it (a foreign request shows
# in their difference).
#   A. base-arm.sh   the whole measurement set: ab_run (turn ladder, parallel
#                    turns, cold prefill, the logprob gate, contention; then
#                    std_battery, sd_bench 1 4, needle_1m), a 6-turn
#                    conversation, recall-your-own-reply, sd_bench 8, the deep
#                    check, teacher-forced logprobs (code twice)
#   B. speed_arm.sh  the speed arm of an A/B: the battery, prose waves x6 with
#                    the server's counters and the answers' fingerprints, code
#                    waves x3, prose waves x4, sd_bench 8 twice
#   C. conv-arm.sh   six sd_bench 1 4 between reads of the spec-decode counters
#                    (ms per verification step, acceptance), nd_probe shape,
#                    std_battery, the greedy texts, needle_1m, sd_bench 8
#   D. nd_probe over all its sets (shape, length, batch, hist, converge), the
#                    reference prompt's logprobs (cross-boot bit compare), the
#                    parser check, N=16 load, exact cold prefill, then
#                    bi_probe.py: a request's answer alone and beside
#                    decoders, a prefill, both; a prompt's logprobs cold,
#                    beside another prefill and from a cache hit (a reading
#                    to track, INVARIANT / NOT INVARIANT / NO READING)
set -u
cd /root/qwen38fn
. /root/.qwen38fn_env
TAG=${1:-marlin-all}
S=runs/nd/fullchain.status
mkdir -p runs/nd/logs
exec >> runs/nd/logs/fullchain.log 2>&1
say() { echo "$(date -u +%FT%TZ) $*" | tee -a $S; }
metrics() { curl -s -m 10 -H "Authorization: Bearer $QWEN38FN_API_KEY" http://127.0.0.1:8080/metrics; }
load() { metrics | grep -E '^vllm:num_requests_(running|waiting)\{' | awk '{s+=$2} END {print s+0}'; }
finished() { metrics | grep -E '^vllm:request_success_total\{' | awk '{s+=$2} END {printf "%d", s}'; }
health() { curl -s -m 10 -o /dev/null -w '%{http_code}' -H "Authorization: Bearer $QWEN38FN_API_KEY" http://127.0.0.1:8080/v1/models; }
gate() {  # an idle server for 30 s; up to 30 min
  local ok=0 t0=$(date +%s)
  while [ $(( $(date +%s) - t0 )) -lt 1800 ]; do
    if [ "$(load)" = 0 ]; then ok=$((ok + 1)); else ok=0; fi
    [ $ok -ge 3 ] && return 0
    sleep 10
  done
  return 1
}
part() {  # part <name> <command...>: counters at both ends, the exit status
  local name=$1; shift
  gate || say "WARNING ($name): the server did not become idle in 30 min; going on (load $(load))"
  local f0=$(finished) t0=$(date +%s)
  say "== $name: start (load $(load), finished $f0)"
  "$@" > "runs/nd/logs/fullchain-$name.out" 2>&1
  local rc=$?
  say "== $name: rc=$rc in $(( $(date +%s) - t0 )) s; requests finished $(( $(finished) - f0 )); load $(load); HTTP $(health)"
  return $rc
}
rm -f $S
say "FULLCHAIN $TAG: $(docker inspect -f '{{.Config.Image}} started {{.State.StartedAt}} restarts {{.RestartCount}}' qwen-intel); tree $(git -C /root/src/vllm-jump/develop-next log -1 --format=%h); $(python3 -I runs/nd/idle_check.py | tail -1); PLE $(python3 tools/ple_resident.py 2>&1 | tail -1 | grep -o 'resident=[^(]*([0-9.]*%)')"

part A-base-arm bash runs/jump-next/scripts/base-arm.sh $TAG-arm
grep -E '^20[0-9-]+T' runs/jump-next/$TAG-arm.status | cut -c25-200 | tail -n 60 | while read -r l; do say "  A | $l"; done

part B-speed-arm bash runs/nd/pub/speed_arm.sh ab-$TAG
grep -E '^## ' runs/nd/logs/fullchain-B-speed-arm.out | cut -c1-330 | while read -r l; do say "  B | $l"; done

part C-conv-arm bash runs/nd/conv-arm.sh $TAG-conv
grep -E 'sd_bench [1-6] rc=|nd_probe|std_battery|greedy|needle|ARM|CONV' runs/nd/$TAG-conv.status | cut -c25-330 | while read -r l; do say "  C | $l"; done

part D1-nd-probe python3 tools/nd_probe.py $TAG-nd --sets shape,length,batch,hist,converge
grep -E '^==|differ|IDENTICAL|same' runs/nd/logs/fullchain-D1-nd-probe.out | cut -c1-240 | tail -n 40 | while read -r l; do say "  D | $l"; done

part D2-logprob-ref python3 runs/nd/pub/logprob_ref.py runs/nd/$TAG.ref.json
tail -n 1 runs/nd/logs/fullchain-D2-logprob-ref.out | cut -c1-200 | while read -r l; do say "  D | $l"; done

part D3-parser bash runs/jump-next/scripts/sw-parser.sh
say "  D | parser output: $(ls -t runs/jump-next/sw-parser-*.out | head -n 1)"

part D4-verify16 bash runs/nd/pub/verify16.sh
grep -E '^=== AGGREGATE' runs/nd/logs/fullchain-D4-verify16.out | while read -r l; do say "  D | $l"; done

part D5-prefill python3 runs/nd/pub/prefill_exact.py
grep -E 'prompt_tokens' runs/nd/logs/fullchain-D5-prefill.out | while read -r l; do say "  D | $l"; done

part D6-batch-invariance python3 runs/nd/pub/bi_probe.py $TAG-bi
grep -E '^BI-PROBE|^   (control|decoders|prefill|both|shared|hit)[,: ]' runs/nd/logs/fullchain-D6-batch-invariance.out | cut -c1-330 | while read -r l; do say "  D | $l"; done

say "end: $(docker inspect -f '{{.State.StartedAt}} restarts {{.RestartCount}}' qwen-intel); PLE $(python3 tools/ple_resident.py 2>&1 | tail -1 | grep -o 'resident=[^(]*([0-9.]*%)'); HTTP $(health); $(python3 -I runs/nd/idle_check.py | tail -1); errors in the log $(docker logs qwen-intel 2>&1 | grep -ciE 'traceback|error:') FULLCHAIN DONE"
