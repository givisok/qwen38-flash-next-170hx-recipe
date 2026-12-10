#!/bin/bash
# dts-trial.sh - offer 26 on CT 101, detached: greedy drafts (production)
# against probabilistic drafts at the scale 1 / 0.5 / 0.2 under the agents'
# sampling traffic.
#   0. the suites of the candidate (CPU, and the kernels on a GPU) must have
#      passed in the runs before; then a quiet server: for QUIET_MIN minutes
#      no request running, waiting or finishing, until GATE_UNTIL (UTC) -
#      otherwise nothing is done. A switch comes only after another check
#      that nothing runs and nothing finishes
#   1. A0: the arm on the production stack as it runs (greedy drafts)
#   2. A1: the production tree with draft_sample_method=probabilistic (the
#      yml only), through switch-to.sh, the production launcher being the
#      fallback; what serves is checked; smoke requests; the arm
#   3. A2, A3: the candidate tree (jump/develop + upstream #72219) with the
#      draft temperature scale 0.5, then 0.2, the same way
#   4. production back, whatever the readings were; A0' on that boot
# An arm's switch is not begun unless ARM_MIN minutes remain before DEADLINE and
# the rig is out of use. A request of somebody else finishing while an arm runs
# nothing stops the trial (production back). NOT_BEFORE holds the start back
# until a given moment, whatever the traffic.
# a watchdog stops an arm whose server restarted or stopped answering and
# puts production back; the switch back to production is never skipped.
# Nothing is left on a candidate: keeping one is a separate switch, by the
# decision taken from the workstation.
# Status: runs/nd/dts/trial.status; the last line DTS TRIAL DONE ... |
# DTS TRIAL STOPPED <why>.
# DRY=1: the checks before the gate and one reading of the gate, then exit.
set -u
cd /root/qwen38fn
. /root/.qwen38fn_env
D=runs/nd/dts
BIN=$D/bin
S=$D/trial.status
PROD=run-qwen38fn-jump.sh
OLD=runs/nd/run-qwen38fn-jump.prev-7a0af7b49f.sh   # the rollback's fallback
CAND=$D/run-qwen38fn-jump.dts-%s.sh                 # p1, s05, s02
TREE=/root/src/vllm-jump/feat-draft-temp
PRODTREE=/root/src/vllm-jump/develop-next
V=/usr/local/lib/python3.14/dist-packages/vllm
QUIET_MIN=${QUIET_MIN:-20}
GATE_UNTIL=${GATE_UNTIL:-$(date -d '2026-12-09 22:15:00 UTC' +%s)}
DEADLINE=${DEADLINE:-$(date -d '2026-12-10 00:50:00 UTC' +%s)}
ARM_MIN=${ARM_MIN:-30}    # a switch and an arm together
WARM_MIN=${WARM_MIN:-6}
NOT_BEFORE=${NOT_BEFORE:-$(date +%s)}   # nothing starts before this moment (an epoch second); at once by default
RESUME=${RESUME:-1}          # 1: A0 (dts-base) stands from the run before - the arms at once, after QUIET_RESUME quiet minutes
QUIET_RESUME=${QUIET_RESUME:-5}
IMG=$(sed -nE 's/^IMAGE=\$\{IMAGE:-([^}]*)\}.*/\1/p' $PROD | head -n 1)
say() { echo "$(date -u +%FT%TZ) $*" | tee -a $S; }
code() { curl -s -m 10 -o /dev/null -w '%{http_code}' -H "Authorization: Bearer $QWEN38FN_API_KEY" http://127.0.0.1:8080/v1/models; }
metrics() { curl -s -m 10 -H "Authorization: Bearer $QWEN38FN_API_KEY" http://127.0.0.1:8080/metrics; }
load() { metrics | grep -E '^vllm:num_requests_(running|waiting)\{' | awk '{s+=$2} END {print s+0}'; }
finished() { metrics | grep -E '^vllm:request_success_total\{' | awk '{s+=$2} END {printf "%d", s}'; }
restarts() { docker inspect -f '{{.RestartCount}}' qwen-intel 2>/dev/null; }
last() { grep -E ' (SWITCHED to|FELL BACK to|DOWN|ABORT)' "$1" 2>/dev/null | tail -n 1 | sed -E 's/^[0-9TZ:-]+ //'; }
ple() { python3 tools/ple_resident.py 2>&1 | tail -n 1 | grep -o 'resident=[^(]*([0-9.]*%)'; }
verdict() { say "DTS TRIAL STOPPED: $*"; exit 1; }
rollback_before() { say "no switch: $*; production serves on ($(code))"; verdict "$*"; }
rb=0
onprod=0   # 1 while production is what the trial's last switch put on
inuse=0    # 1 when a request of somebody else ended an arm: nothing more is asked of the rig
back_to_prod() {  # back_to_prod <why>: 0 when production serves again (the launcher, the rollback's one as the fallback)
  local f rl
  say "back to production: $*"
  f=$D/rollback-$rb.out; rb=$((rb + 1))
  bash runs/jump-next/scripts/switch-to.sh $PROD $OLD > "$f" 2>&1
  rl=$(last "$f")
  say "production back: $rl"
  case "$rl" in "SWITCHED to"*) onprod=1; return 0 ;; *) return 1 ;; esac
}
down() { verdict "production is not serving ($*) - the server is DOWN or on the fallback: it needs a hand"; }
warm() {  # sleep until WARM_MIN minutes after the container's start
  local boot w
  boot=$(date -d "$(docker inspect -f '{{.State.StartedAt}}' qwen-intel)" +%s)
  w=$(( boot + WARM_MIN * 60 - $(date +%s) ))
  [ "$w" -gt 0 ] && sleep "$w"
}
smoke() {  # smoke <requests at once> <max tokens>: sampled like the agents; n/n when every answer is 200 with choices
  local n=$1 tok=$2 i ok=0
  for i in $(seq 1 "$n"); do
    ( curl -s -m 300 -o "$D/smoke-$i.json" -w '%{http_code}' -H "Authorization: Bearer $QWEN38FN_API_KEY" \
        -H 'Content-Type: application/json' http://127.0.0.1:8080/v1/chat/completions \
        -d "{\"model\":\"qwen3.8\",\"max_tokens\":$tok,\"temperature\":1.0,\"top_p\":0.95,\"top_k\":20,\"messages\":[{\"role\":\"user\",\"content\":\"Write three sentences about the sea.\"}]}" \
        > "$D/smoke-$i.code" ) &
  done
  wait
  for i in $(seq 1 "$n"); do
    [ "$(cat "$D/smoke-$i.code")" = 200 ] && grep -q '"choices"' "$D/smoke-$i.json" && ok=$((ok + 1))
  done
  echo "$ok/$n"
}
serving() {  # serving <p1|s05|s02>: status 0 when the yml, the draft keys and the tree of that arm are what serves
  # The status is the last line, a test: the first run of the trial returned 1 for "as intended"
  # and sent production back right after its only switch (2026-12-09 15:22:56Z).
  local a=$1 tree=$PRODTREE yml keys src good=1
  [ "$a" != p1 ] && tree=$TREE
  yml=$(docker inspect -f '{{range .Mounts}}{{if eq .Destination "/opt/stack.yml"}}{{.Source}}{{end}}{{end}}' qwen-intel)
  # states.py is a file only the candidate tree changes: bound, it says which tree serves
  src=$(docker inspect -f "{{range .Mounts}}{{if eq .Destination \"$V/v1/worker/gpu/sample/states.py\"}}{{.Source}}{{end}}{{end}}" qwen-intel)
  # the two keys of the speculative block as the container sees its yml; nothing else of it is read out
  keys="$(docker exec qwen-intel sh -c 'grep -cE "^  draft_sample_method: probabilistic$" /opt/stack.yml' 2>/dev/null)/$(docker exec qwen-intel sh -c 'grep -oE "^  draft_temperature_scale: [0-9.]+$" /opt/stack.yml' 2>/dev/null | tr -d '\n')"
  case "$a" in
    p1)  [ "$yml" = "/root/qwen38fn/$D/stack-p1.yml" ] && [ "$keys" = "1/" ] && [ -z "$src" ] || good=0 ;;
    s05) [ "$yml" = "/root/qwen38fn/$D/stack-s05.yml" ] && [ "$keys" = "1/  draft_temperature_scale: 0.5" ] \
         && [ "$src" = "$TREE/vllm/v1/worker/gpu/sample/states.py" ] || good=0 ;;
    s02) [ "$yml" = "/root/qwen38fn/$D/stack-s02.yml" ] && [ "$keys" = "1/  draft_temperature_scale: 0.2" ] \
         && [ "$src" = "$TREE/vllm/v1/worker/gpu/sample/states.py" ] || good=0 ;;
  esac
  say "serving $a: $(docker inspect -f '{{.Config.Image}} started {{.State.StartedAt}}' qwen-intel); yml $yml; states.py ${src:-not bound}; draft keys (probabilistic x<n> / scale) '$keys'; PLE $(ple); $([ "$good" = 1 ] && echo 'as intended' || echo 'NOT AS INTENDED')"
  [ "$good" = 1 ]
}
arm() {  # arm <tag>: 0 = the measurement set ran to its end by itself; 1 = it did not; 2 = the rig is in use
  local tag=$1 pid bad=0 state
  setsid bash $BIN/dts-arm.sh $tag > $D/arm-$tag.out 2>&1 &
  pid=$!
  while :; do
    state=$(ps -p "$pid" -o stat= 2>/dev/null | tr -d ' ')
    [ -z "$state" ] && break
    case "$state" in *Z*) break ;; esac
    if [ "$(date +%s)" -gt "$DEADLINE" ]; then say "deadline: stopping the arm $tag"; break; fi
    if [ "$(restarts)" != 0 ] || [ "$(code)" != 200 ]; then bad=$((bad + 1)); else bad=0; fi
    [ $bad -ge 3 ] && { say "watchdog: restarts $(restarts), HTTP $(code) - stopping the arm $tag"; break; }
    if grep -q 'FOREIGN' $D/$tag.status 2>/dev/null; then
      say "foreign traffic while the arm $tag ran: the rig is in use - stopping the arm"
      kill -TERM -- "-$pid" 2>/dev/null; sleep 5; kill -KILL -- "-$pid" 2>/dev/null; wait "$pid" 2>/dev/null
      return 2
    fi
    sleep 20
  done
  if [ -n "$state" ]; then
    kill -TERM -- "-$pid" 2>/dev/null; sleep 5; kill -KILL -- "-$pid" 2>/dev/null
  fi
  wait "$pid" 2>/dev/null
  say "arm $tag: $(tail -n 1 $D/$tag.status 2>/dev/null | sed -E 's/^[0-9TZ:-]+ //' | cut -c1-160)"
  grep -qE ' ARM DONE in' $D/$tag.status 2>/dev/null && return 0
  grep -q 'FOREIGN' $D/$tag.status 2>/dev/null && return 2
  return 1
}
wait_quiet() {  # 0 when QUIET_MIN minutes passed without a request running, waiting or finishing, before GATE_UNTIL
  local quiet=0 lastf=$(finished)
  while [ "$(date +%s)" -lt "$GATE_UNTIL" ]; do
    if [ "$(load)" = 0 ] && [ "$(finished)" = "$lastf" ]; then quiet=$(( quiet + 10 )); else quiet=0; fi
    lastf=$(finished)
    [ "$quiet" -ge $(( QUIET_MIN * 60 )) ] && return 0
    sleep 10
  done
  return 1
}
quiet_now() {  # 0 when nothing runs and nothing of anybody finished over the last 20 s
  local f1 f2
  [ "$(load)" = 0 ] || return 1
  f1=$(finished); sleep 20; f2=$(finished)
  [ "$f1" = "$f2" ] && [ "$(load)" = 0 ]
}

# one trial at a time: the pid of the one that runs; nothing of its status is touched here
if [ -e $D/trial.pid ] && kill -0 "$(cat $D/trial.pid)" 2>/dev/null; then
  echo "DTS TRIAL STOPPED: another trial runs (pid $(cat $D/trial.pid))" >&2
  exit 1
fi
[ "${DRY:-0}" = 1 ] && S=$D/trial-dry.status
if [ -e $S ] && [ "$RESUME" = 1 ] && [ "${DRY:-0}" != 1 ]; then
  # the run before stays as evidence: its status and its switch files
  st=$(date -u +%Y%m%dT%H%M%SZ)
  mv $S $D/trial-prev-$st.status
  mkdir -p $D/prev-$st
  mv $D/switch-*.out $D/rollback-*.out $D/prev-$st/ 2>/dev/null
  echo "$(date -u +%FT%TZ) resume: the status of the run before is trial-prev-$st.status, its switch files in prev-$st/" > $S
else
  rm -f $S
fi
for f in $BIN/dts-arm.sh $BIN/draft_probe.py $BIN/draft_dist.py \
         $D/run-qwen38fn-jump.dts-p1.sh $D/run-qwen38fn-jump.dts-s05.sh $D/run-qwen38fn-jump.dts-s02.sh \
         $D/stack-p1.yml $D/stack-s05.yml $D/stack-s02.yml $PROD $OLD \
         runs/jump-next/scripts/switch-to.sh runs/nd/battery.sh runs/nd/pub/logprob_ref.py \
         tools/nd_probe.py tools/needle_1m.py tools/std_battery.py tools/sd_bench.py tools/ple_resident.py \
         runs/nd/pphop/bin/mix_run.py runs/nd/pphop/bin/storm_summary.py; do
  [ -e "$f" ] || { echo "DTS TRIAL STOPPED: missing $f" | tee $S; exit 1; }
done
if [ "${DRY:-0}" != 1 ]; then
  grep -q 'DTS SUITES DONE' $D/suites.status 2>/dev/null || verdict "the candidate's CPU suites did not pass (see $D/suites.status)"
  grep -q 'DTS GPUTESTS DONE' $D/gputests.status 2>/dev/null || verdict "the candidate's GPU tests did not pass (see $D/gputests.status)"
  echo $$ > $D/trial.pid
  trap 'rm -f $D/trial.pid' EXIT
fi
[ -z "$(git -C $PRODTREE status --porcelain)" ] || verdict "the production tree is dirty"
[ -z "$(git -C $TREE status --porcelain)" ] || verdict "the candidate tree is dirty"
[ "$(docker inspect -f '{{.Config.Image}}' qwen-intel 2>/dev/null)" = "$IMG" ] || verdict "production is not on its image ($IMG)"
# 2026-12-09 23:22 MSK: an apt-get upgrade in CT 101 had restarted nftables.service, whose stop
# is `nft flush ruleset` - docker's tables included; no new container could publish its port,
# and the first switch left the rig down for 9 min. A switch is not begun in that state.
iptables -t nat -S DOCKER > /dev/null 2>&1 || verdict "docker cannot publish a port (no DOCKER chain in the nat table): the next switch would leave the rig down - restart docker in CT 101 first"
say "DTS TRIAL start$([ "$RESUME" = 1 ] && echo ' (resume: the arms and A0-prime, A0 stands)'): $(code) from $PROD (image $IMG, tree $(git -C $PRODTREE log -1 --format=%h)); candidates p1 = that tree + probabilistic drafts, s05 / s02 = $TREE ($(git -C $TREE log -1 --format=%h)) + the scale 0.5 / 0.2; gate: $QUIET_MIN min quiet until $(date -u -d @$GATE_UNTIL +%H:%M)Z; deadline $(date -u -d @$DEADLINE +%H:%M)Z"

if [ "${DRY:-0}" = 1 ]; then  # one reading of everything the real run checks first
  say "dry: load $(load), finished $(finished), HTTP $(code); docker's nat DOCKER chain: $(iptables -t nat -S DOCKER > /dev/null 2>&1 && echo present || echo MISSING); the serving check of each arm on what serves now (production: every one must say NOT AS INTENDED and end with status 1):"
  for a in p1 s05 s02; do serving $a; say "dry: serving $a -> status $?"; done
  say "DTS TRIAL DRY: suites: $(tail -n 1 $D/suites.status 2>/dev/null | cut -c1-110); gputests: $(tail -n 1 $D/gputests.status 2>/dev/null | cut -c1-110); the checks passed; nothing switched"
  exit 0
fi
if [ "$RESUME" = 1 ]; then
  # the arms go on from the run before: A0 stands, nothing is measured on production again
  grep -qE ' ARM DONE in' $D/dts-base.status 2>/dev/null || verdict "RESUME=1 but A0 did not run to its end (no ARM DONE in $D/dts-base.status)"
  say "resume: A0 stands from the run before ($(grep -E ' ARM DONE in' $D/dts-base.status | sed -E 's/^[0-9TZ:-]+ //' | cut -c1-110)); the gate: $QUIET_RESUME quiet minutes, production answering 200"
  [ "$(code)" = 200 ] || verdict "production does not answer 200 (HTTP $(code)) - nothing was switched"
  QUIET_MIN=$QUIET_RESUME wait_quiet || verdict "the server did not go quiet for $QUIET_RESUME min before $(date -u -d @$GATE_UNTIL +%H:%M)Z (load $(load)) - nothing was switched"
  [ "$(code)" = 200 ] || verdict "production stopped answering (HTTP $(code)) - nothing was switched"
  say "gate: quiet for $QUIET_RESUME min at $(date -u +%H:%M)Z; HTTP $(code)"
else
# 0. the quiet gate: no request running, waiting or finishing for QUIET_MIN minutes
while [ "$(date +%s)" -lt "$GATE_UNTIL" ] && [ "$(date +%s)" -lt "$NOT_BEFORE" ]; do sleep 60; done
say "gate: open to start from $(date -u -d @$NOT_BEFORE +%H:%M)Z; load $(load), HTTP $(code)"
wait_quiet || verdict "the server did not go quiet for $QUIET_MIN min before $(date -u -d @$GATE_UNTIL +%H:%M)Z (load $(load))"
say "gate: quiet for $QUIET_MIN min at $(date -u +%H:%M)Z; HTTP $(code)"
[ "$(code)" = 200 ] || verdict "the server does not answer 200"

# 1. A0: production as it runs; started over when the rig turns out to be in use
rc=0
until arm dts-base; rc=$?; [ "$rc" = 0 ]; do
  if [ "$rc" = 2 ]; then
    say "A0: the rig is in use - waiting for $QUIET_MIN quiet minutes again, until $(date -u -d @$GATE_UNTIL +%H:%M)Z"
    wait_quiet || verdict "the server did not go quiet again for $QUIET_MIN min before $(date -u -d @$GATE_UNTIL +%H:%M)Z"
    say "gate: quiet again at $(date -u +%H:%M)Z; HTTP $(code)"
  else
    # a baseline that does not run cleanly on production would not run cleanly on a candidate either:
    # no restart is spent on it
    verdict "A0 did not run cleanly on production (rc=$rc: $(grep -cE 'step [a-z0-9-]+: rc=[1-9]' $D/dts-base.status) steps with a failure, last line '$(tail -n 1 $D/dts-base.status | sed -E 's/^[0-9TZ:-]+ //' | cut -c1-100)') - nothing was switched"
  fi
done
fi

# 2..4. the arms; an arm that does not come up, is not what it should be, or fails its smoke
# requests costs one more switch (production back) and the next arm is tried
for a in p1 s05 s02; do
  left=$(( DEADLINE - $(date +%s) ))
  [ "$left" -ge $(( ARM_MIN * 60 )) ] || { say "no time for arm $a: $(( left / 60 )) min before the deadline"; break; }
  # the rig must be out of use: nothing running or finishing for 20 s (up to 15 min)
  q=0; t0=$(date +%s)
  while [ $(( $(date +%s) - t0 )) -lt 900 ]; do quiet_now && { q=1; break; }; sleep 10; done
  [ "$q" = 1 ] || rollback_before "the rig is in use again before arm $a (load $(load)) - no switch"
  bash runs/jump-next/scripts/switch-to.sh "$(printf "$CAND" $a)" $PROD > $D/switch-$a.out 2>&1
  sl=$(last $D/switch-$a.out)
  say "switch $a: $sl"
  case "$sl" in
    "SWITCHED to"*) onprod=0 ;;
    "FELL BACK to $PROD"*) say "the switch did not put arm $a on: production serves again; the next arm"; onprod=1; continue ;;
    *) back_to_prod "the switch did not put arm $a on ($sl)" || down "$sl"; continue ;;
  esac
  if ! serving $a; then back_to_prod "arm $a is not what serves" || down "after arm $a was not what serves"; continue; fi
  r=$(smoke 1 64); say "smoke, one sampled request: $r"
  if [ "$r" != 1/1 ]; then back_to_prod "the sampled smoke request failed on arm $a ($r)" || down "after the smoke of arm $a"; continue; fi
  r=$(smoke 4 128); say "smoke, four sampled requests at once: $r; restarts $(restarts), errors in the log $(docker logs qwen-intel 2>&1 | grep -ciE 'traceback|error:')"
  if [ "$r" != 4/4 ]; then back_to_prod "the four sampled smoke requests failed on arm $a ($r)" || down "after the smoke of arm $a"; continue; fi
  warm
  say "arm $a from $(date -u +%H:%M)Z: PLE $(ple), $(code)"
  arm dts-$a; rc=$?
  if [ "$rc" = 2 ]; then
    # the rig is in use: off the candidate, and no arm more tonight
    back_to_prod "foreign traffic on arm $a: the rig is in use again" || down "after foreign traffic on arm $a"
    inuse=1
    break
  fi
  [ "$rc" = 0 ] || say "A-$a: the arm did not run to its end by itself"
  if [ "$(restarts)" != 0 ] || [ "$(code)" != 200 ]; then
    back_to_prod "the server of arm $a is not itself after its arm" || down "after arm $a"
  fi
done

# 5. production back (if a switch of the trial has not done it), then A0' on that boot
if [ "$onprod" != 1 ]; then
  back_to_prod "the arms are over" || down "after the last arm"
fi
rc=0
if [ "$inuse" = 1 ]; then
  say "no A0': the rig is in use; production serves, HTTP $(code)"
else
  warm
  say "production chain: PLE $(ple), $(code)"
  arm dts-base-fresh; rc=$?
  [ "$rc" = 0 ] && say "A0' ran to its end" || say "A0': the arm did not run to its end by itself (rc=$rc) - production is serving"
fi
say "DTS TRIAL DONE: $(for t in dts-base dts-p1 dts-s05 dts-s02 dts-base-fresh; do printf '[%s] %s ' "$t" "$(grep -E 'TOTAL' $D/$t-probe-n1.out 2>/dev/null | sed -E 's/^pass [0-9]+ //' | cut -c1-100)"; done); serving $PROD, HTTP $(code), restarts $(restarts), PLE $(ple)"
