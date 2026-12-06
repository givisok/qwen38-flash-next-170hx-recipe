#!/bin/bash
# lockchain.sh <1|2> - variant A of 2026-12-06: the PLE table locked (mlock) and CT 101's
# limit back to 72 GiB. Detached; status runs/nd/lockchain.status, the last line
# LOCKCHAIN<n> DONE.
#   part 1 (limit 78 GiB, nothing locked): the battery and the cached-turn probe BEFORE;
#          the holder started as a service (ple-lock.service, not enabled yet); the
#          container filled to its limit with the lock held (memfill.sh) - the table
#          must stay at 100 % while the kernel evicts the shards. The table's residency
#          is sampled through the fill (watch_ple).
#   between the parts: `pct set 101 --memory 73728` on the PVE host (not from here).
#   part 2 (limit 72 GiB, locked): the fill again - the test that failed without the
#          lock (the table fell to 98.4-99.5 %); the battery and the probe AFTER.
cd /root/qwen38fn
. /root/.qwen38fn_env
N=${1:?part 1 or 2}
S=runs/nd/lockchain.status
exec >> runs/nd/logs/lockchain.log 2>&1
say() { echo "$(date -u +%FT%TZ) $*" | tee -a $S; }
metrics() { curl -s -m 10 -H "Authorization: Bearer $QWEN38FN_API_KEY" http://127.0.0.1:8080/metrics; }
load() { metrics | grep -E '^vllm:num_requests_(running|waiting)\{' | awk '{s+=$2} END {print s+0}'; }
finished() { metrics | grep -E '^vllm:request_success_total\{' | awk '{s+=$2} END {printf "%d", s}'; }
health() { curl -s -m 10 -o /dev/null -w '%{http_code}' -H "Authorization: Bearer $QWEN38FN_API_KEY" http://127.0.0.1:8080/v1/models; }
ple() { python3 tools/ple_resident.py 2>&1 | tail -n 1 | grep -o 'resident=[^(]*([0-9.]*%)'; }
lockst() { python3 tools/ple_lock.py 2>&1 | tail -n 1; }
memst() { grep -E '^(anon|file|unevictable|inactive_file|active_file) ' /sys/fs/cgroup/memory.stat | awk '{printf "%s=%.2f ", $1, $2/1073741824}'; }
state() { echo "limit $(awk '/^MemTotal/ {printf "%.1f", $2/1048576}' /proc/meminfo) GiB; $(docker inspect -f '{{.Config.Image}} started {{.State.StartedAt}} restarts {{.RestartCount}}' qwen-intel); load $(load); HTTP $(health)"; }
gate() {  # an idle server for 30 s; up to 30 min
  local ok=0 t0=$(date +%s)
  while [ $(( $(date +%s) - t0 )) -lt 1800 ]; do
    if [ "$(load)" = 0 ]; then ok=$((ok + 1)); else ok=0; fi
    [ $ok -ge 3 ] && return 0
    sleep 10
  done
  return 1
}
battery() {  # battery <tag>
  local T=$1 B f0=$(finished) t0=$(date +%s)
  bash runs/nd/battery.sh "$T" > runs/nd/logs/lockchain-$T-battery.out 2>&1
  say "$T: battery rc=$? in $(( $(date +%s) - t0 )) s; requests $(( $(finished) - f0 ))"
  B=$(ls -t runs/nd/speed-$T-*.out 2>/dev/null | head -n 1)
  grep -hE 'tok/s|TTFT|byte-identical|found|PASS|FAIL' "$B" | cut -c1-210 | while read -r l; do say "  $T | $l"; done
}
probe() {  # probe <tag>: the cached-turn probe
  local T=$1
  python3 runs/nd/pub/used_probe.py "$T" > runs/nd/logs/lockchain-$T-probe.out 2>&1
  say "probe $T rc=$?"
  grep '^UP |' runs/nd/logs/lockchain-$T-probe.out | cut -c6-300 | while read -r l; do say "  $T | $l"; done
}
watch_ple() {  # watch_ple <base>: every ~3 s the residency and the cgroup's numbers, until <base>.stop
  local b=$1
  rm -f $b.log $b.stop
  ( while [ ! -f $b.stop ]; do
      echo "$(date -u +%T) $(ple) $(memst)free=$(awk '/^MemFree/ {printf "%.2f", $2/1048576}' /proc/meminfo)GiB" >> $b.log
      sleep 1
    done ) &
  echo $! > $b.pid
}
stop_watch() {  # stop_watch <base>: the least residency and the least unevictable seen
  local b=$1 mn ue
  touch $b.stop; wait "$(cat $b.pid)" 2>/dev/null; rm -f $b.stop $b.pid
  mn=$(awk '{gsub(/[()%]/, "", $3); print $3}' $b.log | sort -n | head -n 1)
  ue=$(grep -oE 'unevictable=[0-9.]+' $b.log | cut -d= -f2 | sort -n | head -n 1)
  say "$b: $(wc -l < $b.log) samples; least residency ${mn}; least unevictable ${ue:-?} GiB"
  sed -n '1p;$p' $b.log | cut -c1-260 | while read -r l; do say "  $b | $l"; done
}
fill() {  # fill <label>: the container filled to its limit (memfill.sh), the table sampled through it
  local L=$1 f0=$(finished) t0=$(date +%s)
  [ -f runs/nd/memfill.status ] && cp runs/nd/memfill.status "runs/nd/memfill.before-lock$N.status"
  watch_ple runs/nd/logs/lockchain-fill$N
  bash runs/nd/fix/memfill.sh 300
  local rc=$?
  stop_watch runs/nd/logs/lockchain-fill$N
  say "$L: memfill rc=$rc in $(( $(date +%s) - t0 )) s; requests $(( $(finished) - f0 ))"
  cut -c21- runs/nd/memfill.status | grep -E 'MEMFILL|read [0-9]+ weight|at the limit|after the cleanup|mem-[bc] \| (tiny|mid |long)' | cut -c1-250 | while read -r l; do say "  $L | $l"; done
  return $rc
}

case "$N" in
1)
  gate || say "WARNING: the server did not become idle in 30 min; going on (load $(load))"
  say "LOCKCHAIN1 START: $(state)"
  say "  PLE $(ple)"; say "  lock $(lockst)"; say "  mem $(memst)"
  battery lock-before
  probe lock-before
  systemctl daemon-reload
  systemctl start ple-lock.service
  for i in $(seq 1 90); do grep -q '^state=locked' runs/nd/ple-lock.status 2>/dev/null && break; sleep 2; done
  say "L1: the holder as a service: $(systemctl is-active ple-lock.service); $(lockst)"
  say "  PLE $(ple)"; say "  mem $(memst)"
  journalctl -u ple-lock.service --no-pager -n 6 -o cat | cut -c1-240 | while read -r l; do say "  L1 | $l"; done
  say "  HTTP $(health); load $(load)"
  fill "L2 (limit 78, locked)"
  say "  after L2: PLE $(ple); $(lockst)"
  say "LOCKCHAIN1 DONE: $(state)"
  ;;
2)
  gate || say "WARNING: the server did not become idle in 30 min; going on (load $(load))"
  say "LOCKCHAIN2 START: $(state)"
  say "  PLE $(ple)"; say "  lock $(lockst)"; say "  mem $(memst)"
  fill "L3 (limit 72, locked)"
  say "  after L3: PLE $(ple); $(lockst)"
  battery lock-after
  probe lock-after
  say "L5: services: ple-lock $(systemctl is-active ple-lock.service) / $(systemctl is-enabled ple-lock.service 2>&1); ple-autowarm $(systemctl is-active ple-autowarm.service)"
  tail -n 2 runs/ple-autowarm.log | cut -c1-200 | while read -r l; do say "  L5 | $l"; done
  say "LOCKCHAIN2 DONE: $(state)"
  ;;
*) echo "usage: lockchain.sh <1|2>" >&2; exit 2 ;;
esac
