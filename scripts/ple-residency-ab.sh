#!/bin/bash
# Repo copy of the rig's /root/qwen38fn/runs/nd/fix/pleab.sh (paths inside are the rig's).
# pleab.sh - does the PLE table's residency move the prefill lanes? The first
# full arm of 2026-12-06 read the cached-prefix ladder 7-27 % slower than the
# same tree on a fresh boot; the visible difference of that used server was
# PLE at 99.5 % after an hour of test traffic. This settles it on one boot:
#   ladder + cold prefill at PLE 100 %
#   weight shards read into the page cache until the container's limit makes
#   the kernel evict table pages (what the night's traffic did), the weight
#   pages dropped again, PLE printed - ladder + cold prefill
#   once more at a lower residency; then the table warmed back - ladder +
#   cold prefill again (also the control for time and GPU temperature)
# The server stays up; never leaves it degraded: the warm is the last step.
# Only the cold prefill and the 1-token resend compare across the arms: the
# ladder's grown prompts are the same each run and hit the prefix cache from
# the second arm on (2026-12-06: sections ladder + cold; use cold alone).
# Status: runs/nd/pleab.status (last line PLEAB DONE | PLEAB STOPPED)
set -u
cd /root/qwen38fn
. /root/.qwen38fn_env
S=runs/nd/pleab.status
exec >> runs/nd/logs/pleab.log 2>&1
say() { echo "$(date -u +%FT%TZ) $*" | tee -a $S; }
metrics() { curl -s -m 10 -H "Authorization: Bearer $QWEN38FN_API_KEY" http://127.0.0.1:8080/metrics; }
load() { metrics | grep -E '^vllm:num_requests_(running|waiting)\{' | awk '{s+=$2} END {print s+0}'; }
finished() { metrics | grep -E '^vllm:request_success_total\{' | awk '{s+=$2} END {printf "%d", s}'; }
health() { curl -s -m 10 -o /dev/null -w '%{http_code}' -H "Authorization: Bearer $QWEN38FN_API_KEY" http://127.0.0.1:8080/v1/models; }
ple() { python3 tools/ple_resident.py 2>&1 | tail -n 1 | grep -oE 'resident=[^(]*\([0-9.]*%\) least=[a-z0-9.-]* [0-9]*%'; }
pct() { python3 tools/ple_resident.py 2>&1 | tail -n 1 | grep -oE '\([0-9.]+%\)' | tr -d '()%'; }
mem() { awk '{printf "%.2f", $1/2^30}' /sys/fs/cgroup/memory.current; }
gpus() { nvidia-smi --query-gpu=index,temperature.gpu,clocks.sm --format=csv,noheader 2>/dev/null | tr -s ' ' | tr '\n' ';'; }
YML=/root/qwen38fn/configs/jump-1m-fp8-ssmbf16-mtp4-ngram.yml
SHARDS=/home/models/qwen38fn-awq-g32
arm() {  # arm <tag>: the ladder and the cold prefill, 5 reps
  local T=$1 f0=$(finished) t0=$(date +%s)
  timeout --foreground 1800 python3 tools/ab_batt.py "$T" --sections ladder,cold --reps 5 --yml $YML > runs/nd/logs/pleab-$T.out 2>&1
  say "arm $T: rc=$? in $(( $(date +%s) - t0 )) s; requests $(( $(finished) - f0 )); PLE $(pct) %; memory.current $(mem) GiB; GPUs $(gpus)"
}
list=($(ls $SHARDS/*.safetensors | grep -v 'official-fp8-ple'))
read_n=0
push() {  # push <percent>: read shards one by one until the table is below <percent>; then drop the weight pages
  local target=$1 p
  while [ $read_n -lt 14 ]; do
    cat "${list[$read_n]}" > /dev/null 2>&1
    read_n=$((read_n + 1))
    p=$(pct)
    [ -n "$p" ] || { say "  shard $read_n read; PLE reading empty"; continue; }
    say "  read shard $read_n of ${#list[@]}: PLE $p %; memory.current $(mem) GiB"
    awk -v a="$p" -v b="$target" 'BEGIN { exit !(a + 0 < b + 0) }' && break
  done
  python3 tools/ple_resident.py --drop-weights > /dev/null 2>&1
  say "  $read_n shards read, their pages dropped again: PLE $(pct) %; memory.current $(mem) GiB"
}
rm -f $S
[ "$(load)" = 0 ] || { say "PLEAB STOPPED: the rig is in use (load $(load))"; exit 1; }
say "PLE residency against the prefill lanes, one boot: $(docker inspect -f '{{.Config.Image}} started {{.State.StartedAt}}' qwen-intel); $(ple); memory.current $(mem) GiB; GPUs $(gpus)"
python3 tools/ple_resident.py --drop-weights --warm > /dev/null 2>&1
say "warm: $(ple); memory.current $(mem) GiB"
arm ple-a
say "== evict part of the table"
push 99.7
arm ple-b
P=$(pct)
if awk -v a="$P" 'BEGIN { exit !(a + 0 >= 99.0) }'; then
  say "== evict more"
  push 99.0
  arm ple-c
fi
say "== warm back"
python3 tools/ple_resident.py --drop-weights --warm > /dev/null 2>&1
say "warm: $(ple); memory.current $(mem) GiB"
arm ple-d
for t in ple-b ple-c ple-d; do
  [ -f runs/mnbt-ab/$t.json ] || continue
  python3 -I tools/ab_compare.py runs/mnbt-ab/ple-a.json runs/mnbt-ab/$t.json > runs/nd/logs/pleab-cmp-$t.out 2>&1
  say "compare ple-a | $t: $(grep -E '^ +0 \||^ +250 \||^  5184 \||^20736 \|' runs/nd/logs/pleab-cmp-$t.out | awk -F'|' '{printf "%s:%s ", $1, $5}') | $(grep -E 'fit' runs/nd/logs/pleab-cmp-$t.out | tr -s ' ' | tr '\n' ' ' | cut -c1-150)"
  say "  cold: $(awk '/^== COLD/{p=1} /^== /&&!/COLD/{p=0} p' runs/nd/logs/pleab-cmp-$t.out | grep -E '^ +[0-9]+ \|' | awk -F'|' '{printf "%s:%s ", $1, $NF}' | tr -s ' ')"
done
say "autowarm log during the run: $(awk -v a="$(date -u -d '-40 min' +%Y-%m-%dT%H:%M)" '$0 >= a' runs/ple-autowarm.log 2>/dev/null | grep -ci warm) warm lines"
say "end: $(docker inspect -f '{{.State.StartedAt}} restarts {{.RestartCount}}' qwen-intel); HTTP $(health); PLE $(ple); $(python3 -I runs/nd/idle_check.py | tail -1); memory.current $(mem) GiB; errors in the log $(docker logs qwen-intel 2>&1 | grep -ciE 'traceback|error:') PLEAB DONE"
