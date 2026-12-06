#!/bin/bash
# Repo copy of the rig's runs/nd/fix/w1chain.sh (2026-12-06); it stopped after its D2 part - see w1chain2.sh.
# w1chain.sh - offer 2 (the canonical-order kernel with one warp at the block
# of 64) end to end, and the load replay of offer 5 (a used server's cached
# turns), detached. Status: runs/nd/w1chain.status, one line per step; the
# last line W1CHAIN DONE | W1CHAIN STOPPED: <why>.
#   1. the server as it is (tree 2dce32109a, up since 02:49Z): the battery,
#      the cached-turn probe (py-spy on the API process and the engine beside
#      it), the turn ladder and the cold prefill x5
#   2. the switch, one restart: run-qwen38fn-jump.sh (tree 7a0af7b49f), the
#      fallback runs/nd/run-qwen38fn-jump.prev-2dce32109a.sh
#   3. the fresh boot: the probe; the measurement set of the fresh-boot A/Bs
#      (ladder, conc, cold, logprob, contention; 5 reps); the battery; the
#      reference logprobs against the night's reference; nd_probe shape +
#      length; the parser check
#   4. the whole usual set as the load - the parts of fullchain.sh, the
#      steps of its base arm one by one - with the probe after every part
#   5. the probe, the turn ladder and the cold prefill x5 once more
set -u
cd /root/qwen38fn
. /root/.qwen38fn_env
S=runs/nd/w1chain.status
mkdir -p runs/nd/logs
exec >> runs/nd/logs/w1chain.log 2>&1
say() { echo "$(date -u +%FT%TZ) $*" | tee -a $S; }
metrics() { curl -s -m 10 -H "Authorization: Bearer $QWEN38FN_API_KEY" http://127.0.0.1:8080/metrics; }
load() { metrics | grep -E '^vllm:num_requests_(running|waiting)\{' | awk '{s+=$2} END {print s+0}'; }
finished() { metrics | grep -E '^vllm:request_success_total\{' | awk '{s+=$2} END {printf "%d", s}'; }
health() { curl -s -m 10 -o /dev/null -w '%{http_code}' -H "Authorization: Bearer $QWEN38FN_API_KEY" http://127.0.0.1:8080/v1/models; }
ple() { python3 tools/ple_resident.py 2>&1 | tail -n 1 | grep -o 'resident=[^(]*([0-9.]*%)'; }
bound() { docker inspect -f '{{range .Mounts}}{{.Source}} {{end}}' qwen-intel 2>/dev/null | grep -oE '/root/src/vllm-jump/[a-z0-9-]+' | sort | uniq -c | tr -s ' \n' ' '; }
gate() {  # an idle server for 30 s; up to 30 min
  local ok=0 t0=$(date +%s)
  while [ $(( $(date +%s) - t0 )) -lt 1800 ]; do
    if [ "$(load)" = 0 ]; then ok=$((ok + 1)); else ok=0; fi
    [ $ok -ge 3 ] && return 0
    sleep 10
  done
  return 1
}
apipid() { local p; for p in $(pgrep -f 'bin/vllm serve'); do tr '\0' ' ' < /proc/$p/cmdline 2>/dev/null | grep -qa '^/usr/bin/python3 /usr/local/bin/vllm serve' && { echo $p; return; }; done; }
engpid() { pgrep -f 'VLLM::EngineCore' | head -n 1; }
procstate() {  # procstate <label>: the two processes, the pressure stalls, the CPU clocks
  local a=$(apipid) e=$(engpid)
  say "  $1 | api pid $a: $(grep -E 'VmRSS|RssAnon|Threads' /proc/$a/status 2>/dev/null | tr -s ' \t' ' ' | tr '\n' ' ')| engine pid $e: $(grep -E 'VmRSS|RssAnon' /proc/$e/status 2>/dev/null | tr -s ' \t' ' ' | tr '\n' ' ')"
  say "  $1 | pressure: $(cat /proc/pressure/cpu /proc/pressure/memory /proc/pressure/io 2>/dev/null | tr '\n' ' ' | tr -s ' ' ' ')"
  say "  $1 | cpu MHz: $(grep MHz /proc/cpuinfo | awk '{printf "%.0f\n", $4}' | sort -n | awk '{a[NR]=$1} END {printf "min %d med %d max %d", a[1], a[int((NR+1)/2)], a[NR]}'); finished $(finished); PLE $(ple); $(grep -E 'MemTotal|MemAvailable|^Cached' /proc/meminfo | tr -s ' \t' ' ' | tr '\n' ' ')"
}
probe() {  # probe <tag> [spy]: pass A, the cached-turn probe alone (the timings); with "spy" pass B, the probe again with py-spy on the API process and the engine beside it (the stacks - its pauses make its own timings useless, it shows how big they are)
  local T=$1 SPYON=${2:-} a e r
  gate || say "WARNING (probe $T): the server did not become idle in 30 min; going on (load $(load))"
  python3 runs/nd/pub/used_probe.py "$T" > runs/nd/logs/w1chain-$T-probe.out 2>&1
  r=$?
  procstate $T
  say "probe $T rc=$r"
  grep '^UP |' runs/nd/logs/w1chain-$T-probe.out | cut -c6-340 | while read -r l; do say "  $T | $l"; done
  [ "$SPYON" = spy ] || return $r
  a=$(apipid); e=$(engpid)
  [ -n "$a" ] || say "WARNING (probe $T): the API process was not found - no py-spy of it"
  [ -n "$a" ] && timeout --foreground 120 $SPY record --pid $a --duration 40 --rate 50 --idle --format raw --output runs/nd/logs/pyspy-$T-api.raw > runs/nd/logs/pyspy-$T-api.out 2>&1 &
  [ -n "$e" ] && timeout --foreground 120 $SPY record --pid $e --duration 40 --rate 50 --idle --format raw --output runs/nd/logs/pyspy-$T-eng.raw > runs/nd/logs/pyspy-$T-eng.out 2>&1 &
  python3 runs/nd/pub/used_probe.py "$T-spy" > runs/nd/logs/w1chain-$T-spy.out 2>&1
  wait
  say "probe $T beside py-spy (its own overhead): $(grep -E '^UP \| (tiny|mid |long)' runs/nd/logs/w1chain-$T-spy.out | awk '{printf "%s hdr %s ttft %s; ", $3, $13, $20}')"
  say "py-spy $T: api $(grep -oE 'Samples: [0-9]+ Errors: [0-9]+' runs/nd/logs/pyspy-$T-api.out 2>/dev/null) | engine $(grep -oE 'Samples: [0-9]+ Errors: [0-9]+' runs/nd/logs/pyspy-$T-eng.out 2>/dev/null)"
  return $r
}
ladder() {  # ladder <tag> <sections>
  local T=$1 SEC=$2 f0=$(finished) t0=$(date +%s)
  python3 tools/ple_resident.py --drop-weights --warm > runs/nd/logs/w1chain-$T-ple.out 2>&1
  say "$T: PLE $(ple); load $(load); finished $(finished); binds: $(bound)"
  timeout --foreground 1800 python3 tools/ab_batt.py "$T" --sections "$SEC" --reps 5 --yml $YML > runs/nd/logs/w1chain-$T-abatt.out 2>&1
  say "$T: battery ($SEC; 5 reps) rc=$? in $(( $(date +%s) - t0 )) s; requests $(( $(finished) - f0 ))"
  awk '/LADDER SUMMARY/,/COLD SUMMARY/' runs/nd/logs/w1chain-$T-abatt.out | grep -E '^ +[0-9]+ +\|' | cut -c1-120 | while read -r l; do say "  $T |$l"; done
  grep -E 'CONC SUMMARY' -A 3 runs/nd/logs/w1chain-$T-abatt.out | grep -E '^ +[0-9]+ \|' | cut -c1-160 | while read -r l; do say "  $T | $l"; done
  awk '/COLD SUMMARY/,0' runs/nd/logs/w1chain-$T-abatt.out | grep -E '^ +[0-9]+ +\|' | cut -c1-140 | while read -r l; do say "  $T |$l"; done
  grep -E '\[logprob\]' runs/nd/logs/w1chain-$T-abatt.out | cut -c1-170 | while read -r l; do say "  $T | $l"; done
}
battery() {  # battery <tag>
  local T=$1 B
  bash runs/nd/battery.sh "$T" > runs/nd/logs/w1chain-$T-battery.out 2>&1
  B=$(ls -t runs/nd/speed-$T-*.out 2>/dev/null | head -n 1)
  say "$T: battery $B"
  grep -hE 'tok/s|TTFT|byte-identical|found|PASS|FAIL' "$B" | cut -c1-210 | while read -r l; do say "  $T | $l"; done
}
part() {  # part <name> <command...>: counters at both ends, the exit status, the probe after it
  local name=$1; shift
  gate || say "WARNING ($name): the server did not become idle in 30 min; going on (load $(load))"
  local f0=$(finished) t0=$(date +%s)
  say "== $name: start (load $(load), finished $f0)"
  "$@" > "runs/nd/logs/w1chain-$name.out" 2>&1
  local rc=$?
  say "== $name: rc=$rc in $(( $(date +%s) - t0 )) s; requests finished $(( $(finished) - f0 )); load $(load); HTTP $(health)"
  probe "after-$name" "${SPYAFTER:-}"
  return $rc
}

YML=/root/qwen38fn/configs/jump-1m-fp8-ssmbf16-mtp4-ngram.yml
GO=run-qwen38fn-jump.sh
BACK=runs/nd/run-qwen38fn-jump.prev-2dce32109a.sh
SPY=/usr/local/bin/py-spy
T=/root/qwen38fn/tools; SCR=/root/qwen38fn/runs/jump/scripts; DEEP=/root/qwen38fn/runs/jump/deep; OUT=/root/qwen38fn/runs/mnbt-ab
TAG=w1; REPS=5

rm -f $S
say "W1CHAIN: $(docker inspect -f '{{.Config.Image}} started {{.State.StartedAt}} restarts {{.RestartCount}}' qwen-intel); tree $(git -C /root/src/vllm-jump/develop-next log -1 --format=%h) (serving 2dce32109a until the switch); $(python3 -I runs/nd/idle_check.py | tail -1); PLE $(ple)"
[ "$(git -C /root/src/vllm-jump/develop-next log -1 --format=%h)" = 7a0af7b49f ] && [ -z "$(git -C /root/src/vllm-jump/develop-next status --porcelain)" ] || { say "W1CHAIN STOPPED: develop-next is not the clean merge 7a0af7b49f"; exit 1; }
[ -x "$BACK" ] && [ -d /root/src/vllm-jump/prev-2dce32109a/vllm ] || { say "W1CHAIN STOPPED: the fallback is missing"; exit 1; }

# 1. the server as it is
gate || { say "W1CHAIN STOPPED: the server did not become idle in 30 min at the start (load $(load)); production untouched"; exit 1; }
say "== before: $(docker inspect -f '{{.Config.Image}} started {{.State.StartedAt}} restarts {{.RestartCount}}' qwen-intel); binds: $(bound); HTTP $(health); finished $(finished); PLE $(ple)"
procstate before
probe pre-used spy
battery pre-w1
ladder pre-w1 ladder,cold

# 2. the switch
gate || { say "W1CHAIN STOPPED: the server did not become idle in 30 min before the switch (load $(load)); production untouched"; exit 1; }
say "== switch: go $GO, fallback $BACK; load $(load); finished $(finished); $(date -u +%FT%TZ)"
bash runs/jump-next/scripts/switch-to.sh $GO $BACK > runs/nd/logs/w1chain-switch.out 2>&1
rc=$?
ST=$(ls -t runs/jump-next/switch-*.status | head -n 1)
say "switch rc=$rc; status $ST: $(tail -n 1 $ST | cut -c25-200)"
grep -E 'PREFLIGHT|HTTP 200|WARM|SWITCHED|FELL|DOWN|ABORT|container:|boot:' $ST | cut -c25-230 | while read -r l; do say "  switch | $l"; done
if ! grep -q 'SWITCHED to' "$ST"; then say "W1CHAIN STOPPED: the switch did not end SWITCHED (see $ST); HTTP $(health); binds: $(bound)"; exit 1; fi
[ "$(docker inspect -f '{{range .Mounts}}{{.Source}} {{end}}' qwen-intel | tr ' ' '\n' | grep -c '^/root/src/vllm-jump/develop-next/')" -ge 1 ] || { say "W1CHAIN STOPPED: the new container does not bind develop-next; binds: $(bound)"; exit 1; }
say "errors in the new container's log: $(docker logs qwen-intel 2>&1 | grep -ciE 'traceback|error|exception')"

# 3. the fresh boot
sleep 60
say "== fresh: $(docker inspect -f '{{.Config.Image}} started {{.State.StartedAt}} restarts {{.RestartCount}} policy {{.HostConfig.RestartPolicy.Name}} binds {{len .HostConfig.Binds}}' qwen-intel); binds: $(bound); HTTP $(health); PLE $(ple)"
procstate fresh
probe fresh spy
ladder w1-fresh ladder,conc,cold,logprob,contention
battery w1-fresh
part D2-logprob-ref python3 runs/nd/pub/logprob_ref.py runs/nd/$TAG.ref.json
say "  logprob_ref: $(tail -n 1 runs/nd/logs/w1chain-D2-logprob-ref.out | cut -c1-160)"
python3 runs/nd/pub/logprob_ref_compare.py runs/nd/marlin-all.ref.json runs/nd/$TAG.ref.json 2>&1 | cut -c1-200 | while read -r l; do say "  logprob compare | $l"; done
part D1-nd-probe python3 tools/nd_probe.py $TAG-nd --sets shape,length
grep -E '^==|differ|IDENTICAL|same' runs/nd/logs/w1chain-D1-nd-probe.out | cut -c1-240 | tail -n 30 | while read -r l; do say "  nd_probe | $l"; done
part D3-parser bash runs/jump-next/scripts/sw-parser.sh
P=$(ls -t runs/jump-next/sw-parser-*.out | head -n 1); say "  parser $P: FAIL lines $(grep -c FAIL "$P"); $(grep -ciE 'PASS' "$P") PASS lines"

# 4. the whole usual set as the load; the probe after every part
SPYAFTER=spy part A1-ab-run bash $T/ab_run.sh $TAG-arm $YML "ladder,conc,cold,logprob,contention" $REPS
grep -nE '^== battery|^rc=|needle|PASS|FAIL|tok/s|resident=' "$OUT/$TAG-arm.log" 2>/dev/null | cut -c1-200 | tail -n 40 | while read -r l; do say "  A1 | $l"; done
SPYAFTER=spy part A2-turns python3 $T/ab_turns.py $TAG-turns 40000 600
tail -n 14 runs/nd/logs/w1chain-A2-turns.out 2>/dev/null | cut -c1-200 | while read -r l; do say "  A2 | $l"; done
SPYAFTER=spy part A3-recall python3 $T/ab_recall.py $TAG-recall
tail -n 14 runs/nd/logs/w1chain-A3-recall.out 2>/dev/null | cut -c1-200 | while read -r l; do say "  A3 | $l"; done
SPYAFTER=spy part A4-sd8 python3 $T/sd_bench.py 8
tail -n 16 runs/nd/logs/w1chain-A4-sd8.out 2>/dev/null | cut -c1-200 | while read -r l; do say "  A4 | $l"; done
SPYAFTER=spy part A5-deepcheck bash $SCR/jump-deepcheck.sh $TAG-deep
grep -E 'rc=' $DEEP/$TAG-deep/summary.txt 2>/dev/null | cut -c1-120 | while read -r l; do say "  A5 | $l"; done
SPYAFTER=spy part A6-deep-logprob bash $SCR/deep-logprob.sh $TAG-lp 2
grep -E 'rc=' $DEEP/$TAG-lp/logprob-summary.txt 2>/dev/null | cut -c1-120 | while read -r l; do say "  A6 | $l"; done
SPYAFTER=spy part B-speed-arm bash runs/nd/pub/speed_arm.sh ab-$TAG
grep -E '^## ' runs/nd/logs/w1chain-B-speed-arm.out | cut -c1-330 | while read -r l; do say "  B | $l"; done
SPYAFTER=spy part C-conv-arm bash runs/nd/conv-arm.sh $TAG-conv
grep -E 'sd_bench [1-6] rc=|nd_probe|std_battery|greedy|needle|ARM|CONV' runs/nd/$TAG-conv.status 2>/dev/null | cut -c25-330 | while read -r l; do say "  C | $l"; done
part D1b-nd-probe-all python3 tools/nd_probe.py $TAG-nd-all --sets batch,hist,converge
grep -E '^==|differ|IDENTICAL|same' runs/nd/logs/w1chain-D1b-nd-probe-all.out | cut -c1-240 | tail -n 24 | while read -r l; do say "  D | $l"; done
part D3b-parser bash runs/jump-next/scripts/sw-parser.sh
P=$(ls -t runs/jump-next/sw-parser-*.out | head -n 1); say "  parser $P: FAIL lines $(grep -c FAIL "$P")"
part D4-verify16 bash runs/nd/pub/verify16.sh
grep -E '^=== AGGREGATE' runs/nd/logs/w1chain-D4-verify16.out | cut -c1-220 | while read -r l; do say "  D | $l"; done
part D5-prefill python3 runs/nd/pub/prefill_exact.py
grep -E 'prompt_tokens' runs/nd/logs/w1chain-D5-prefill.out | cut -c1-220 | while read -r l; do say "  D | $l"; done

# 5. once more
ladder w1-used ladder,cold
probe end-used spy
say "end: $(docker inspect -f '{{.State.StartedAt}} restarts {{.RestartCount}}' qwen-intel); PLE $(ple); HTTP $(health); $(python3 -I runs/nd/idle_check.py | tail -1); errors in the log $(docker logs qwen-intel 2>&1 | grep -ciE 'traceback|error|exception'); tree $(git -C /root/src/vllm-jump/develop-next log -1 --format=%h)"
say "W1CHAIN DONE"
