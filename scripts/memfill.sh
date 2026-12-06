#!/bin/bash
# Repo copy of the rig's runs/nd/fix/memfill.sh (2026-12-06).
# memfill.sh - the container at its memory limit WITHOUT touching the limit:
# the night's slow server held 71.2 of 72 GiB (sysstat: 0.18 GiB free at
# 01:00Z); this reads weight shards (not the PLE ones) into the page cache
# until MemFree < X, with the cached-turn probe before, at the limit, a minute
# later, and after the cleanup. Detached. Status: runs/nd/memfill.status; the
# last line MEMFILL DONE.
cd /root/qwen38fn
. /root/.qwen38fn_env
S=runs/nd/memfill.status
exec >> runs/nd/logs/memfill.log 2>&1
say() { echo "$(date -u +%FT%TZ) $*" | tee -a $S; }
mem() { awk '/^MemTotal|^MemFree|^MemAvailable|^Cached|^Active\(file\)|^Inactive\(file\)|^Shmem:/ {printf "%s%.1f ", $1, $2/1048576}' /proc/meminfo; }
ple() { python3 tools/ple_resident.py 2>&1 | tail -n 1 | grep -o 'resident=[^(]*([0-9.]*%)'; }
apipid() { local p; for p in $(pgrep -f 'bin/vllm serve'); do tr '\0' ' ' < /proc/$p/cmdline 2>/dev/null | grep -qa '^/usr/bin/python3 /usr/local/bin/vllm serve' && { echo $p; return; }; done; }
faults() { awk '{print "minflt " $10 ", majflt " $12}' /proc/$1/stat; }
psim() { tr '\n' ' ' < /proc/pressure/memory | tr -s ' ' ' '; }
load() { curl -s -m 10 -H "Authorization: Bearer $QWEN38FN_API_KEY" http://127.0.0.1:8080/metrics | grep -E '^vllm:num_requests_(running|waiting)\{' | awk '{s+=$2} END {print s+0}'; }
probe() {  # probe <tag> [reps]: the cached-turn probe, with both processes' page faults over it
  local T=$1 a=$(apipid) e=$(engpid) af0 af1 ef0 ef1
  af0=$(faults $a); ef0=$(faults $e)
  python3 runs/nd/pub/used_probe.py "$T" ${2:-20} > runs/nd/logs/memfill-$T-probe.out 2>&1
  af1=$(faults $a); ef1=$(faults $e)
  say "probe $T rc=$? | page faults over the probe - API: $af0 -> $af1; engine: $ef0 -> $ef1 | psi mem: $(psim) | $(mem)GiB"
  grep '^UP |' runs/nd/logs/memfill-$T-probe.out | grep -E 'tiny|mid |long|tokenize' | cut -c6-250 | while read -r l; do say "  $T | $l"; done
}
fill() {  # fill <free-MiB>
  local n=0 f
  for f in /home/models/qwen38fn-awq-g32/*.safetensors; do
    case "$f" in *ple*) continue ;; esac
    [ "$(awk '/^MemFree/ {print int($2/1024)}' /proc/meminfo)" -lt "$1" ] && break
    cat "$f" > /dev/null; n=$((n + 1))
  done
  say "read $n weight shards; $(mem)GiB PLE $(ple)"
}
rm -f $S
say "MEMFILL START: $(docker inspect -f '{{.Config.Image}} started {{.State.StartedAt}} restarts {{.RestartCount}}' qwen-intel); load $(load); $(mem)GiB PLE $(ple)"
probe mem-a
fill 4000
say "part of the way: $(mem)GiB psi mem: $(psim)"
probe mem-m
fill ${1:-300}
say "at the limit: $(mem)GiB psi mem: $(psim)"
probe mem-b
python3 runs/nd/pub/dist_probe.py mem-b 100 30 2>&1 | grep '^DP |' | cut -c6-260 | while read -r l; do say "  mem-b | $l"; done
sleep 30
probe mem-c
python3 tools/ple_resident.py --drop-weights --warm > runs/nd/logs/memfill-ple.out 2>&1
say "after the cleanup (ple_resident.py --drop-weights --warm): rc=$? $(mem)GiB PLE $(ple) psi mem: $(psim)"
probe mem-d
python3 runs/nd/pub/dist_probe.py mem-d 100 30 2>&1 | grep '^DP |' | cut -c6-260 | while read -r l; do say "  mem-d | $l"; done
say "MEMFILL DONE: load $(load); HTTP $(curl -s -m 10 -o /dev/null -w '%{http_code}' -H "Authorization: Bearer $QWEN38FN_API_KEY" http://127.0.0.1:8080/v1/models)"
