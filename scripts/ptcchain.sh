#!/bin/bash
# Repo copy of the rig's runs/nd/fix/ptcchain.sh (2026-12-06).
# ptcchain.sh base|switch|after - offer 7 of the 12-06 record (the prefix
# tokenization cache in the API process) end to end, detached. Status:
# runs/nd/ptcchain.status, one line per step; the last line of a part
# PTCCHAIN <part> DONE | PTCCHAIN <part> STOPPED: <why>.
#   base    the server as it is (jump/develop 7a0af7b49f, up since 07:36Z and
#           hours of traffic behind it): the battery, the cached-turn probe,
#           the growing-conversation probe (chat_turns_probe), and - offer 8 -
#           what a full tokenization costs this API process (tokage), with a
#           py-spy recording of its native stacks
#   switch  the idle gate; then the merge of what the branch has that
#           develop-next has not, into jump/develop in develop-next - the
#           chain's own, seconds before the stop, because
#           the running container binds that tree; the memory watcher (the
#           first boot with the PLE table locked); then switch-to.sh, one
#           restart, the fallback runs/nd/run-qwen38fn-jump.prev-7a0af7b49f.sh
#   after   the fresh boot: the cache's live gate (ptc_live: the counters, its
#           self-checks, the model check), the reference logprobs, nd_probe,
#           the parser check, the battery, chat_turns_probe, tokage on the
#           fresh process; then the whole usual set (fullchain.sh); then
#           tokage on the used process, the cached-turn probe, the battery and
#           chat_turns_probe once more
set -u
cd /root/qwen38fn
. /root/.qwen38fn_env
S=runs/nd/ptcchain.status
mkdir -p runs/nd/logs
exec >> runs/nd/logs/ptcchain.log 2>&1
say() { echo "$(date -u +%FT%TZ) $*" | tee -a $S; }
metrics() { curl -s -m 10 -H "Authorization: Bearer $QWEN38FN_API_KEY" http://127.0.0.1:8080/metrics; }
load() { metrics | grep -E '^vllm:num_requests_(running|waiting)\{' | awk '{s+=$2} END {print s+0}'; }
finished() { metrics | grep -E '^vllm:request_success_total\{' | awk '{s+=$2} END {printf "%d", s}'; }
health() { curl -s -m 10 -o /dev/null -w '%{http_code}' -H "Authorization: Bearer $QWEN38FN_API_KEY" http://127.0.0.1:8080/v1/models; }
ple() { python3 tools/ple_resident.py 2>&1 | tail -n 1 | grep -o 'resident=[^(]*([0-9.]*%)'; }
bound() { docker inspect -f '{{range .Mounts}}{{.Source}} {{end}}' qwen-intel 2>/dev/null | grep -oE '/root/src/vllm-jump/[a-z0-9-]+' | sort | uniq -c | tr -s ' \n' ' '; }
lockst() { tr "\n" " " < runs/nd/ple-lock.status 2>/dev/null | cut -c1-200; }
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
procstate() {  # procstate <label>: the two processes, the pressure stalls, the CPU clocks, the lock
  local a=$(apipid) e=$(engpid)
  say "  $1 | api pid $a: $(grep -E 'VmRSS|RssAnon|Threads' /proc/$a/status 2>/dev/null | tr -s ' \t' ' ' | tr '\n' ' ')| engine pid $e: $(grep -E 'VmRSS|RssAnon' /proc/$e/status 2>/dev/null | tr -s ' \t' ' ' | tr '\n' ' ')"
  say "  $1 | pressure: $(cat /proc/pressure/cpu /proc/pressure/memory /proc/pressure/io 2>/dev/null | tr '\n' ' ' | tr -s ' ' ' ')"
  say "  $1 | cpu MHz: $(grep MHz /proc/cpuinfo | awk '{printf "%.0f\n", $4}' | sort -n | awk '{a[NR]=$1} END {printf "min %d med %d max %d", a[1], a[int((NR+1)/2)], a[NR]}'); finished $(finished); PLE $(ple); $(grep -E 'MemTotal|MemAvailable|^Cached' /proc/meminfo | tr -s ' \t' ' ' | tr '\n' ' '); lock: $(lockst)"
}
probe() {  # probe <tag>: the cached-turn probe alone (the timings), with the process state around it
  local T=$1 r
  gate || say "WARNING (probe $T): the server did not become idle in 30 min; going on (load $(load))"
  python3 runs/nd/pub/used_probe.py "$T" > runs/nd/logs/ptcchain-$T-probe.out 2>&1
  r=$?
  procstate $T
  say "probe $T rc=$r"
  grep '^UP |' runs/nd/logs/ptcchain-$T-probe.out | cut -c6-340 | while read -r l; do say "  $T | $l"; done
  return $r
}
battery() {  # battery <tag>
  local T=$1 B
  gate || say "WARNING (battery $T): the server did not become idle in 30 min; going on (load $(load))"
  bash runs/nd/battery.sh "$T" > runs/nd/logs/ptcchain-$T-battery.out 2>&1
  B=$(ls -t runs/nd/speed-$T-*.out 2>/dev/null | head -n 1)
  say "$T: battery $B"
  grep -hE 'tok/s|TTFT|byte-identical|found|PASS|FAIL' "$B" | cut -c1-210 | while read -r l; do say "  $T | $l"; done
}
run() {  # run <name> <command...>: an idle server, counters at both ends, the exit status
  local name=$1; shift
  gate || say "WARNING ($name): the server did not become idle in 30 min; going on (load $(load))"
  local f0=$(finished) t0=$(date +%s)
  say "== $name: start (load $(load), finished $f0)"
  "$@" > "runs/nd/logs/ptcchain-$name.out" 2>&1
  local rc=$?
  say "== $name: rc=$rc in $(( $(date +%s) - t0 )) s; requests finished $(( $(finished) - f0 )); load $(load); HTTP $(health)"
  return $rc
}
part() {  # part <name> <command...>: run, then the cached-turn probe after it
  local name=$1; shift
  run "$name" "$@"
  probe "after-$name"
}
ct() { grep -E '^CT \|' runs/nd/logs/ptcchain-$1.out | cut -c6-260 | while read -r l; do say "  CT | $l"; done; }
memwatch() {  # memwatch <stopfile>: every 2 s the container's memory, the cgroup's events, the lock
  local f=/sys/fs/cgroup
  echo "time current anon file | high max oom oom_kill | memavail | psi_some psi_full | lock | containers"
  while [ ! -e "$1" ]; do
    echo "$(date -u +%T) $(awk -v c=$(cat $f/memory.current) -v a=$(awk '/^anon /{print $2}' $f/memory.stat) -v x=$(awk '/^file /{print $2}' $f/memory.stat) 'BEGIN{printf "%.2f %.2f %.2f", c/2^30, a/2^30, x/2^30}') | $(awk '/^(high |max |oom |oom_kill )/{printf "%s ", $2}' $f/memory.events 2>/dev/null) | $(awk '/MemAvailable/{printf "%.2f", $2/2^20}' /proc/meminfo) | $(awk 'NR==1{s=$2} NR==2{p=$2} END{print s, p}' $f/memory.pressure 2>/dev/null) | $(grep -oE 'state=[a-z]+' runs/nd/ple-lock.status 2>/dev/null) | $(docker ps -q | wc -l)"
    sleep 2
  done
}
memsummary() {  # memsummary <log>
  local W=$1
  say "memory over the switch ($(($(wc -l < $W) - 1)) samples of 2 s): current max $(awk 'NR>1 && $2>m {m=$2} END {print m}' $W) GiB; anon max $(awk 'NR>1 && $3>m {m=$3} END {print m}' $W) GiB; file max $(awk 'NR>1 && $4>m {m=$4} END {print m}' $W) GiB; MemAvailable min $(awk -F'|' 'NR>1 {gsub(/ /,"",$3); if (m=="" || $3+0<m) m=$3+0} END {print m}' $W) GiB; PSI memory some max $(awk -F'|' 'NR>1 {split($4,a," "); gsub(/avg10=/,"",a[1]); if (a[1]+0>m) m=a[1]+0} END {print (m=="" ? 0 : m)}' $W), full max $(awk -F'|' 'NR>1 {split($4,a," "); gsub(/avg10=/,"",a[2]); if (a[2]+0>m) m=a[2]+0} END {print (m=="" ? 0 : m)}' $W); events high max oom oom_kill at the start: [$(awk -F'|' 'NR==2 {print $2}' $W)], at the end: [$(awk -F'|' 'END {print $2}' $W)]; lock states: $(awk -F'|' 'NR>1 {split($0, c, " "); gsub(/ /,"",$5); if ($5!=p) {printf "%s %s; ", c[1], $5}; p=$5}' $W | sed 's/state=//g' | cut -c1-240); containers max $(awk -F'|' 'NR>1 {gsub(/ /,"",$6); if ($6+0>m) m=$6+0} END {print m}' $W)"
}

YML=/root/qwen38fn/configs/jump-1m-fp8-ssmbf16-mtp4-ngram.yml
GO=run-qwen38fn-jump.sh
BACK=runs/nd/run-qwen38fn-jump.prev-7a0af7b49f.sh
BRANCH=jump/feat/prefix-tokenization-cache
OLD=7a0af7b49f
DEV=/root/src/vllm-jump/develop-next
T=/root/qwen38fn/tools; SCR=/root/qwen38fn/runs/jump/scripts; DEEP=/root/qwen38fn/runs/jump/deep; OUT=/root/qwen38fn/runs/mnbt-ab
TAG=ptc
STOP=runs/nd/ptcchain-memwatch.stop
stop() { say "PTCCHAIN $1 STOPPED: $2"; exit 1; }
COUNTS() {  # the cache's counters
  metrics | grep -E '^vllm:prefix_tokenize_cache_' | awk '{printf "%s=%s ", $1, $2}' | sed 's/vllm:prefix_tokenize_cache_//g; s/_total//g'
}

case "${1:?base|switch|after}" in
base)
  rm -f $S
  say "PTCCHAIN base: $(docker inspect -f '{{.Config.Image}} started {{.State.StartedAt}} restarts {{.RestartCount}}' qwen-intel); tree $(git -C $DEV log -1 --format=%h) ($OLD until the switch); $(python3 -I runs/nd/idle_check.py | tail -1); PLE $(ple); lock: $(lockst)"
  [ "$(git -C $DEV log -1 --format=%h)" = $OLD ] && [ -z "$(git -C $DEV status --porcelain)" ] || stop base "develop-next is not the clean $OLD"
  gate || stop base "the server did not become idle in 30 min at the start (load $(load)); production untouched"
  say "== before: $(docker inspect -f '{{.Config.Image}} started {{.State.StartedAt}} restarts {{.RestartCount}}' qwen-intel); binds: $(bound); HTTP $(health); finished $(finished); PLE $(ple)"
  procstate before
  battery pre-ptc
  probe pre-used
  run CT-before python3 runs/nd/pub/chat_turns_probe.py before
  ct CT-before
  run AGE-tokage-aged python3 runs/nd/pub/tokage.py aged 40 spy
  grep -E '^TA \|' runs/nd/logs/ptcchain-AGE-tokage-aged.out | cut -c6-330 | while read -r l; do say "  TA | $l"; done
  say "end of base: finished $(finished); PLE $(ple); HTTP $(health); lock: $(lockst)"
  say "PTCCHAIN base DONE"
  ;;
switch)
  say "PTCCHAIN switch: go $GO, fallback $BACK"
  [ -z "$(git -C $DEV status --porcelain)" ] || stop switch "develop-next has uncommitted changes"
  git -C $DEV merge-base --is-ancestor $OLD HEAD || stop switch "develop-next does not contain $OLD"
  git -C $DEV merge-base --is-ancestor $BRANCH HEAD && stop switch "$BRANCH is already in develop-next"
  BEFORE=$(git -C $DEV log -1 --format=%h)
  [ -z "$(git -C /root/src/vllm-jump/feat-prefix-tok status --porcelain)" ] || stop switch "the feature worktree has uncommitted changes"
  [ "$(git -C $DEV rev-parse $BRANCH)" = "$(git -C /root/src/vllm-jump/feat-prefix-tok rev-parse HEAD)" ] || stop switch "$BRANCH is not where the feature worktree is"
  [ -x "$BACK" ] && [ -d /root/src/vllm-jump/prev-$OLD/vllm ] || stop switch "the fallback is missing"
  grep -q '^FORK=${FORK:-/root/src/vllm-jump/prev-'$OLD'}' "$BACK" || stop switch "$BACK is not the launcher of the prev-$OLD tree"
  grep -q 'VLLM_PREFIX_TOKENIZE_CACHE=' "$GO" || stop switch "$GO does not pass the cache's switch"
  say "before: tree $BEFORE; the branch $(git -C $DEV log -1 --format='%h %s' $BRANCH | cut -c1-200); $(python3 -I runs/nd/idle_check.py | tail -1); PLE $(ple); lock: $(lockst); MemTotal $(awk '/MemTotal/{printf "%.2f GiB", $2/2^20}' /proc/meminfo); finished $(finished)"
  gate || stop switch "the server did not become idle in 30 min before the switch (load $(load)); production untouched"
  # the merge: the tree is bound by the running container, so it changes seconds before the stop
  MSG="Merge $BRANCH into jump/develop: $(git -C $DEV log -1 --format=%s $BRANCH)"
  git -C $DEV merge --no-ff $BRANCH -m "$MSG" > runs/nd/logs/ptcchain-merge.out 2>&1 || { git -C $DEV merge --abort > /dev/null 2>&1; stop switch "the merge of $BRANCH into jump/develop failed (runs/nd/logs/ptcchain-merge.out); develop-next $(git -C $DEV log -1 --format=%h), production untouched"; }
  NEW=$(git -C $DEV log -1 --format=%h)
  [ "$(git -C $DEV rev-parse HEAD^2 2>/dev/null)" = "$(git -C $DEV rev-parse $BRANCH)" ] && [ -z "$(git -C $DEV status --porcelain)" ] || stop switch "develop-next ($NEW) is not the clean merge of $BRANCH"
  OVER=$(git -C $DEV diff --name-only --diff-filter=AM f8d35134050854e7f3fabae9d16a070d98132e05 HEAD -- vllm | grep -c '\.py$')
  git -C $DEV diff --name-only --diff-filter=AM $OLD HEAD -- vllm | tr '\n' ' ' > runs/nd/logs/ptcchain-merge-files.out
  say "merged: develop-next $(git -C $DEV log -1 --format='%h %s' | cut -c1-120); overlay $OVER files; the merge brings: $(cut -c1-300 runs/nd/logs/ptcchain-merge-files.out)"
  rm -f $STOP
  memwatch $STOP > runs/nd/logs/ptcchain-memwatch.log 2>&1 &
  MW=$!
  sleep 4
  say "== switch: go $GO, fallback $BACK; load $(load); finished $(finished); $(date -u +%FT%TZ)"
  bash runs/jump-next/scripts/switch-to.sh $GO $BACK > runs/nd/logs/ptcchain-switch.out 2>&1
  rc=$?
  ST=$(ls -t runs/jump-next/switch-*.status | head -n 1)
  say "switch rc=$rc; status $ST: $(tail -n 1 $ST | cut -c25-200)"
  grep -E 'PREFLIGHT|HTTP 200|WARM|SWITCHED|FELL|DOWN|ABORT|container:|boot:|overlay:' $ST | cut -c25-240 | while read -r l; do say "  switch | $l"; done
  sleep 30
  touch $STOP; wait $MW 2>/dev/null
  memsummary runs/nd/logs/ptcchain-memwatch.log
  grep -q 'SWITCHED to' "$ST" || stop switch "the switch did not end SWITCHED (see $ST); HTTP $(health); binds: $(bound)"
  [ "$(docker inspect -f '{{range .Mounts}}{{.Source}} {{end}}' qwen-intel | tr ' ' '\n' | grep -c "^$DEV/")" -ge 30 ] || stop switch "the new container does not bind develop-next; binds: $(bound)"
  say "== switched: $(docker inspect -f '{{.Config.Image}} started {{.State.StartedAt}} restarts {{.RestartCount}} policy {{.HostConfig.RestartPolicy.Name}} binds {{len .HostConfig.Binds}}' qwen-intel); binds: $(bound); HTTP $(health); PLE $(ple); lock: $(lockst)"
  say "errors in the new container's log: $(docker logs qwen-intel 2>&1 | grep -ciE 'traceback|error|exception'); the cache's line: $(docker logs qwen-intel 2>&1 | grep -m1 'Prefix tokenization cache is' | cut -c1-200)"
  docker logs qwen-intel 2>&1 | grep -m1 -q 'Prefix tokenization cache is on' || stop switch "the API process did not start the cache"
  say "PTCCHAIN switch DONE"
  ;;
after)
  say "PTCCHAIN after: $(docker inspect -f '{{.Config.Image}} started {{.State.StartedAt}} restarts {{.RestartCount}}' qwen-intel); tree $(git -C $DEV log -1 --format=%h); PLE $(ple); lock: $(lockst)"
  procstate fresh
  say "cache at the start: $(COUNTS)"
  part PTC-live python3 runs/nd/pub/ptc_live.py fresh --big --seed ${LIVE_SEED:-5}
  grep -E '^PL \|' runs/nd/logs/ptcchain-PTC-live.out | cut -c6-330 | while read -r l; do say "  PL | $l"; done
  say "cache after the live gate: $(COUNTS); $(docker logs qwen-intel 2>&1 | grep -c 'turning itself off') lines 'turning itself off'"
  grep -q '^PTC LIVE PASS' runs/nd/logs/ptcchain-PTC-live.out || say "WARNING: the live gate did not PASS (see runs/nd/logs/ptcchain-PTC-live.out)"
  part D2-logprob-ref python3 runs/nd/pub/logprob_ref.py runs/nd/$TAG.ref.json
  say "  logprob_ref: $(tail -n 1 runs/nd/logs/ptcchain-D2-logprob-ref.out | cut -c1-160)"
  python3 runs/nd/pub/logprob_ref_compare.py runs/nd/marlin-all.ref.json runs/nd/$TAG.ref.json 2>&1 | cut -c1-200 | while read -r l; do say "  logprob compare | $l"; done
  part D1-nd-probe python3 tools/nd_probe.py $TAG-nd --sets shape,length
  grep -E '^==|differ|IDENTICAL|same' runs/nd/logs/ptcchain-D1-nd-probe.out | cut -c1-240 | tail -n 30 | while read -r l; do say "  nd_probe | $l"; done
  part D3-parser bash runs/jump-next/scripts/sw-parser.sh
  P=$(ls -t runs/jump-next/sw-parser-*.out | head -n 1); say "  parser $P: FAIL lines $(grep -c FAIL "$P"); $(grep -ciE 'PASS' "$P") PASS lines"
  battery ptc-fresh
  run CT-after python3 runs/nd/pub/chat_turns_probe.py after
  ct CT-after
  run AGE-tokage-fresh python3 runs/nd/pub/tokage.py fresh 40 spy
  grep -E '^TA \|' runs/nd/logs/ptcchain-AGE-tokage-fresh.out | cut -c6-330 | while read -r l; do say "  TA | $l"; done
  probe fresh-used

  # the whole usual set as the load
  run F-fullchain bash runs/nd/fix/fullchain.sh $TAG
  grep -E '^20[0-9-]+T' runs/nd/fullchain.status | cut -c25-330 | while read -r l; do say "  F | $l"; done

  # once more, on the used process
  run AGE-tokage-used python3 runs/nd/pub/tokage.py used 40 spy
  grep -E '^TA \|' runs/nd/logs/ptcchain-AGE-tokage-used.out | cut -c6-330 | while read -r l; do say "  TA | $l"; done
  probe end-used
  battery ptc-used
  run CT-end python3 runs/nd/pub/chat_turns_probe.py end
  ct CT-end
  say "cache at the end: $(COUNTS); $(docker logs qwen-intel 2>&1 | grep 'Prefix tokenization cache:' | tail -n 1 | cut -c1-260)"
  procstate end
  say "end: $(docker inspect -f '{{.State.StartedAt}} restarts {{.RestartCount}}' qwen-intel); PLE $(ple); lock: $(lockst); HTTP $(health); $(python3 -I runs/nd/idle_check.py | tail -1); errors in the log $(docker logs qwen-intel 2>&1 | grep -ciE 'traceback|error|exception'); tree $(git -C $DEV log -1 --format=%h)"
  say "PTCCHAIN after DONE"
  ;;
esac
