#!/bin/bash
# pphop-trial.sh - offer 27, arm A (the PP hop without its per-step metadata
# exchange) on CT 101, detached:
#   1. an idle server
#   2. the CPU suites, the stock tree against the candidate tree, one
#      container at a time, beside the serving stack (base-trial.sh with
#      SUITES_ONLY=1, the scripts of runs/nd/pphop/bin); the fork's own tests
#      of the change must have passed
#   3. with no failing test id only on the fork: the candidate through
#      switch-to.sh, the production launcher as the fallback
#   4. what serves is checked (the switch in the container's environment,
#      its line in the engine's log, gpu_worker.py bound), then smoke
#      requests; a failure puts production back
#   5. WARM_MIN minutes after the boot: the whole usual set (fullchain.sh
#      pphop-a) under a watchdog (a restart or a dead server stops it), then
#      the storm probe (two draws of K=4, one of K=1 = the solo profile)
#   6. production back, whatever the candidate's readings were (the
#      production launcher, the previous one as the fallback)
#   7. WARM_MIN minutes after that boot: the storm probe, then the whole
#      usual set on the production fresh boot (fullchain.sh pphop-base-fresh)
# Nothing is left on the candidate: keeping it is a separate switch, by the
# decision taken from the workstation.
# Status: runs/nd/pphop/trial.status; the last line PPHOP TRIAL DONE ... |
# PPHOP TRIAL STOPPED <why>. A chain still running at DEADLINE_UTC is stopped.
set -u
cd /root/qwen38fn
. /root/.qwen38fn_env
O=runs/nd/pphop
BIN=$O/bin
J=$O/jump-next
S=$O/trial.status
CAND=runs/nd/run-qwen38fn-jump.pphop-a.sh
PROD=run-qwen38fn-jump.sh
OLD=runs/nd/run-qwen38fn-jump.prev-7a0af7b49f.sh   # the rollback's fallback
TREE=/root/src/vllm-jump/feat-pp-hop-rows
STOCK=/root/src/vllm-jump/stock-next
WARM_MIN=${WARM_MIN:-6}
MEM=${MEM:-4g}
DEADLINE=${DEADLINE:-$(date -d '2026-12-09 00:55:00 UTC' +%s)}
[ "$DEADLINE" -gt $(( $(date +%s) + 3 * 3600 )) ] || DEADLINE=$(( $(date +%s) + 3 * 3600 ))
# The image and its base as the production launcher names them.
BASE=$(sed -nE 's/^BASE=\$\{BASE:-([^}]*)\}.*/\1/p' $PROD | head -n 1)
IMG=$(sed -nE 's/^IMAGE=\$\{IMAGE:-([^}]*)\}.*/\1/p' $PROD | head -n 1)
say() { echo "$(date -u +%FT%TZ) $*" | tee -a $S; }
code() { curl -s -m 10 -o /dev/null -w '%{http_code}' -H "Authorization: Bearer $QWEN38FN_API_KEY" http://127.0.0.1:8080/v1/models; }
load() { curl -s -m 10 -H "Authorization: Bearer $QWEN38FN_API_KEY" http://127.0.0.1:8080/metrics | grep -E '^vllm:num_requests_(running|waiting)\{' | awk '{s+=$2} END {print s+0}'; }
restarts() { docker inspect -f '{{.RestartCount}}' qwen-intel 2>/dev/null; }
last() { grep -E ' (SWITCHED to|FELL BACK to|DOWN|ABORT)' "$1" 2>/dev/null | tail -n 1 | sed -E 's/^[0-9TZ:-]+ //'; }
verdict() { say "PPHOP TRIAL STOPPED: $*"; exit 1; }
rollback() {  # after the switch only: production back, then stop
  say "rollback: $*"
  bash runs/jump-next/scripts/switch-to.sh $PROD $OLD > $O/rollback.out 2>&1
  verdict "$*; back on production: $(last $O/rollback.out) ($(code))"
}
ple() { python3 tools/ple_resident.py 2>&1 | tail -n 1 | grep -o 'resident=[^(]*([0-9.]*%)'; }
smoke() {  # $1 = requests at once, $2 = max tokens; 0 when every answer is 200 with choices
  local n=$1 tok=$2 i ok=0
  for i in $(seq 1 "$n"); do
    ( curl -s -m 180 -o "$O/smoke-$i.json" -w '%{http_code}' -H "Authorization: Bearer $QWEN38FN_API_KEY" \
        -H 'Content-Type: application/json' http://127.0.0.1:8080/v1/chat/completions \
        -d "{\"model\":\"qwen3.8\",\"max_tokens\":$tok,\"temperature\":0,\"messages\":[{\"role\":\"user\",\"content\":\"Write three sentences about the sea.\"}]}" \
        > "$O/smoke-$i.code" ) &
  done
  wait
  for i in $(seq 1 "$n"); do
    [ "$(cat "$O/smoke-$i.code")" = 200 ] && grep -q '"choices"' "$O/smoke-$i.json" && ok=$((ok + 1))
  done
  echo "$ok/$n"
}
chain() {  # chain <tag> <watchdog 0|1>: 0 when the chain ran to its end
  local tag=$1 wd=$2 pid bad=0 state
  setsid bash runs/nd/fix/fullchain.sh $tag > $O/fullchain-$tag.out 2>&1 &
  pid=$!
  while :; do
    state=$(ps -p "$pid" -o stat= 2>/dev/null | tr -d ' ')
    [ -z "$state" ] && break
    case "$state" in *Z*) break ;; esac
    if [ "$(date +%s)" -gt "$DEADLINE" ]; then say "deadline: stopping the chain $tag"; break; fi
    if [ "$wd" = 1 ]; then
      if [ "$(restarts)" != 0 ] || [ "$(code)" != 200 ]; then bad=$((bad + 1)); else bad=0; fi
      [ $bad -ge 3 ] && { say "watchdog: restarts $(restarts), HTTP $(code) - stopping the chain $tag"; break; }
    fi
    sleep 20
  done
  if [ -n "$state" ]; then
    kill -TERM -- "-$pid" 2>/dev/null; sleep 5; kill -KILL -- "-$pid" 2>/dev/null
  fi
  wait "$pid"
  return 0
}
keep() {  # the chain's outputs, per arm
  local tag=$1 f
  for f in runs/nd/logs/fullchain-*.out; do cp -p "$f" "$O/$tag-$(basename "$f")"; done
  cp -p runs/nd/fullchain.status "$O/$tag-fullchain.status"
  echo "$(tail -n 1 runs/nd/fullchain.status | sed -E 's/^[0-9TZ:-]+ //' | cut -c1-150)"
}
storm() {  # storm <label>: two draws of K=4, one of K=1 (a short prompt: the solo profile)
  local label=$1 out i
  out=/root/qwen38fn/runs/gdnmix-$(date -u +%Y%m%dT%H%M%SZ)-$label
  mkdir -p "$out"
  for i in 1 2; do python3 $BIN/mix_run.py "$out" $i 4 > $O/storm-$label-d$i.out 2>&1; sleep 6; done
  python3 $BIN/mix_run.py "$out" 3 1 200 > $O/storm-$label-d3.out 2>&1
  tar czf $O/storm-$label.tgz -C "$(dirname "$out")" "$(basename "$out")"
  python3 -I $BIN/storm_summary.py "$out" | while read -r l; do say "storm $label $l"; done
}
warm() {  # sleep until WARM_MIN minutes after the container's start
  local boot w
  boot=$(date -d "$(docker inspect -f '{{.State.StartedAt}}' qwen-intel)" +%s)
  w=$(( boot + WARM_MIN * 60 - $(date +%s) ))
  [ "$w" -gt 0 ] && sleep "$w"
}
rm -f $S
for f in $TREE/vllm/distributed/pp_transport/rows_hint.py $STOCK/vllm/envs.py $CAND $OLD $PROD \
         $BIN/base-trial.sh $BIN/jump-test.sh $BIN/mix_run.py $BIN/storm_summary.py \
         runs/jump-next/scripts/switch-to.sh runs/nd/fix/fullchain.sh runs/nd/py-spy tools/corpora/corpus-code.txt; do
  [ -e "$f" ] || { echo "PPHOP TRIAL STOPPED: missing $f" | tee $S; exit 1; }
done
say "PPHOP TRIAL start: $(code) from $PROD (image $IMG, base ${BASE:0:10}); candidate $CAND on $TREE ($(git -C $TREE log -1 --format='%h (%s)' 2>/dev/null | cut -c1-90)); deadline $(date -u -d @$DEADLINE +%H:%M)Z"

# 1. an idle server (up to 15 min)
ok=0 t0=$(date +%s)
while [ $(( $(date +%s) - t0 )) -lt 900 ]; do
  if [ "$(load)" = 0 ]; then ok=$((ok + 1)); else ok=0; fi
  [ $ok -ge 3 ] && break
  sleep 10
done
[ $ok -ge 3 ] || verdict "the server is not idle (load $(load))"
[ "$(code)" = 200 ] || verdict "the server does not answer 200"

# 2. the suites
t0=$(date +%s)
say "suites: stock then the candidate, one container at a time (mem $MEM)"
env SUITES_ONLY=1 PARALLEL=0 J=$PWD/$J S=$PWD/$BIN STOCK=$STOCK NEW_BASE=$BASE \
  NEW_IMAGE=$IMG NEW_FORK=$TREE MEM=$MEM bash $BIN/base-trial.sh > $O/suites.out 2>&1
rc=$?
cmpf=$(ls -t $J/suites/compare-*.txt 2>/dev/null | head -n 1)
say "suites: rc=$rc in $(( ($(date +%s) - t0) / 60 )) min: $(tail -n 1 "$cmpf" 2>/dev/null)"
[ "$rc" = 0 ] || verdict "the suites' run ended with rc=$rc (see $O/suites.out)"
grep -q '^TOTAL failing ids only on the fork: 0$' "$cmpf" || verdict "failing test ids only on the fork (see $cmpf)"
prow=$(ls -t $J/suites/fork-*-pp-rows.log 2>/dev/null | head -n 1)
psum=$(tail -n 1 "$prow" 2>/dev/null | cut -c1-120)
say "  the change's own tests on the fork: $psum"
echo "$psum" | grep -qE '^[0-9]+ passed(, [0-9]+ (skipped|deselected|xfailed|xpassed))* in [0-9.]+s' \
  || verdict "the change's own tests did not pass on the fork ($psum)"

# 3. the switch
bash runs/jump-next/scripts/switch-to.sh $CAND $PROD > $O/switch.out 2>&1
sl=$(last $O/switch.out)
say "switch: $sl"
case "$sl" in "SWITCHED to"*) ;; *) verdict "the switch did not put the candidate on ($sl)";; esac

# 4. what serves
envn=$(docker inspect -f '{{range .Config.Env}}{{println .}}{{end}}' qwen-intel | grep -c '^VLLM_PP_HOP_ROWS_HINT=1$')
logn=$(docker logs qwen-intel 2>&1 | grep -c 'row count from the scheduler output')
binds=$(docker inspect -f '{{range .Mounts}}{{if eq .Destination "/usr/local/lib/python3.14/dist-packages/vllm/v1/worker/gpu_worker.py"}}bound{{end}}{{end}}' qwen-intel)
say "serving: $(docker inspect -f '{{.Config.Image}} started {{.State.StartedAt}}' qwen-intel); the switch in the container's env x$envn, its line in the engine's log x$logn, gpu_worker.py ${binds:-not bound}; PLE $(ple)"
[ "$envn" = 1 ] && [ "$logn" -ge 1 ] && [ "$binds" = bound ] || rollback "the candidate is not what serves"
r=$(smoke 1 64); say "smoke, one request: $r"
[ "$r" = 1/1 ] || rollback "the smoke request failed ($r)"
r=$(smoke 4 128); say "smoke, four requests at once: $r"
[ "$r" = 4/4 ] || rollback "the four smoke requests failed ($r)"
say "smoke, four at once: restarts $(restarts), errors in the log $(docker logs qwen-intel 2>&1 | grep -ciE 'traceback|error:')"

# 5. the candidate's chain and storm
warm
say "candidate chain: PLE $(ple), $(code)"
# The first reading, before the long chain: the solo profile (K=1).
first=/root/qwen38fn/runs/gdnmix-$(date -u +%Y%m%dT%H%M%SZ)-cand-first
mkdir -p "$first"
python3 $BIN/mix_run.py "$first" 3 1 200 > $O/first-cand.out 2>&1
tar czf $O/first-cand.tgz -C "$(dirname "$first")" "$(basename "$first")"
python3 -I $BIN/storm_summary.py "$first" | while read -r l; do say "first reading, candidate $l"; done
chain pphop-a 1
say "candidate chain: $(keep pphop-a); HTTP $(code); restarts $(restarts)"
if [ "$(restarts)" = 0 ] && [ "$(code)" = 200 ] && grep -q 'FULLCHAIN DONE' runs/nd/fullchain.status; then
  storm cand
  say "candidate after the storm: HTTP $(code), restarts $(restarts), errors in the log $(docker logs qwen-intel 2>&1 | grep -ciE 'traceback|error:')"
else
  say "candidate: the chain did not end by itself or the server is not itself - no storm on it"
fi

# 6. production back
bash runs/jump-next/scripts/switch-to.sh $PROD $OLD > $O/rollback.out 2>&1
rl=$(last $O/rollback.out)
say "production back: $rl"
case "$rl" in "SWITCHED to"*) ;; *) verdict "production did not come back ($rl) - the server is DOWN or on the fallback";; esac

# 7. the production fresh boot: storm, then the chain
warm
say "production chain: PLE $(ple), $(code)"
storm base-fresh
chain pphop-base-fresh 0
say "PPHOP TRIAL DONE: candidate $(tail -n 1 $O/pphop-a-fullchain.status 2>/dev/null | sed -E 's/^[0-9TZ:-]+ //' | cut -c1-120); production $(keep pphop-base-fresh); serving $PROD, HTTP $(code), restarts $(restarts), PLE $(ple)"
