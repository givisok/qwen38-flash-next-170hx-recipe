#!/bin/bash
# w46-draws.sh <out directory> <K[:storm chars]>... - the py-spy draws of offer
# 46 on whichever stack serves (requests and py-spy --nonblocking, nothing
# else): one w46-mix.py draw a argument - K decoding streams, a 10 s window of
# pure decode with py-spy on the PP workers and the server's counters around
# it; with a storm size above 0, one long cold prompt beside the streams with
# py-spy through it. The draw's directory is <out>/d<K>; a draw is bounded at
# 240 s. py-spy is not free: the step times of record are the lane pass's,
# taken without it (README, scripts/pyspy_raw_top.py).
set -u
O=${1:?set the output directory}
shift
HERE=$(dirname "$(readlink -f "$0")")
source /root/.qwen38fn_env
export QWEN38FN_API_KEY
mkdir -p "$O"
LOG=$O/draws.log
say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }
[ -x /root/qwen38fn/runs/nd/py-spy ] || { say "ABORT: /root/qwen38fn/runs/nd/py-spy is missing"; exit 1; }
[ -s /root/qwen38fn/tools/corpora/corpus-code.txt ] || { say "ABORT: the code corpus is missing"; exit 1; }
[ "$(curl -s -m 10 -o /dev/null -w '%{http_code}' http://127.0.0.1:8080/health)" = 200 ] || { say "ABORT: nothing serves"; exit 1; }
say "stack: $(docker inspect -f '{{.Config.Image}} started {{.State.StartedAt}}' qwen-intel); py-spy $(/root/qwen38fn/runs/nd/py-spy --version 2>&1 | head -n 1)"
ps -eo pid,ppid,nlwp,pcpu,etime,args | /usr/bin/grep -E 'VLLM::' | /usr/bin/grep -v grep | cut -c1-200 \
  | /usr/bin/grep -viE 'api[_-]?key|secret|password|bearer' > "$O/procs.txt" || true
say "VLLM processes: $(wc -l < "$O/procs.txt") ($(awk '{for (i = 6; i <= NF; i++) if ($i ~ /^VLLM::/) {print $i; break}}' "$O/procs.txt" | sed -E 's/\(.*//' | sort | uniq -c | awk '{print $2" x"$1}' | tr '\n' ' '))"
for spec in "$@"; do
  IFS=: read -r k chars <<< "$spec"
  [[ "${k:-}" =~ ^[0-9]+$ ]] || { say "ABORT: '$spec' is not K[:storm chars]"; exit 1; }
  say "draw K=$k, storm chars ${chars:-0}"
  timeout 240 python3 "$HERE/w46-mix.py" "$O" "$k" "$k" "${chars:-0}" > "$O/draw-$k.out" 2>&1 < /dev/null
  rc=$?
  say "draw K=$k rc=$rc :: $(/usr/bin/grep -E 'decoders started|ctl window|storm:|decoders B_storm|py-spy|health after|Traceback|Error' "$O/draw-$k.out" | cut -c1-170 | tr '\n' ';')"
  say "  captures: $(ls "$O/d$k" 2>/dev/null | /usr/bin/grep -c '^raw_') raw files; workers: $(cat "$O/d$k/workers.txt" 2>/dev/null | cut -c1-120)"
done
say "health after: $(curl -s -m 10 -o /dev/null -w '%{http_code}' http://127.0.0.1:8080/health); done"
