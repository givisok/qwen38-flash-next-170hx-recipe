#!/bin/bash
# w49-trace.sh <out dir> [K] [modes...] - offer 49: the GPU profile of the
# stack that serves (w49-trace.py), then the traces copied out of the
# container. The serving config must carry the profiler-config block whose
# directory is PROF_DIR inside the container; the key lines of the container's
# log go beside (filtered). Nothing here touches the config, the container or
# the trees. A run is bounded at 700 s.
set -u
O=${1:?set the output directory}
K=${2:-6}
shift; [ $# -gt 0 ] && shift
HERE=$(dirname "$(readlink -f "$0")")
PROF_DIR=${PROF_DIR:-/root/prof-w49}
source "${ENV_FILE:-/root/.qwen38fn_env}"
export QWEN38FN_API_KEY
mkdir -p "$O"
LOG=$O/trace.log
say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }
filt() { /usr/bin/grep -viE 'api[_-]?key|secret|password|bearer' | /usr/bin/grep -viE '^[A-Za-z_][A-Za-z0-9_.-]*:[[:space:]]*[0-9A-Za-z._-]{40,}$'; }
[ "$(curl -s -m 10 -o /dev/null -w '%{http_code}' http://127.0.0.1:8080/health)" = 200 ] || { say "ABORT: nothing serves"; exit 1; }
Y=$(docker inspect -f '{{range .Mounts}}{{.Source}} {{.Destination}}{{println}}{{end}}' qwen-intel | awk '$2 ~ /stack\.yml$/ {print $1}' | head -n 1)
[ -n "$Y" ] && [ "$(grep -cE '^profiler-config:' "$Y")" = 1 ] || { say "ABORT: the mounted yml carries no profiler-config block: /start_profile would be refused"; exit 1; }
say "stack: $(docker inspect -f '{{.Config.Image}} started {{.State.StartedAt}}' qwen-intel); the yml mounted: $(basename "$Y") sha16 $(sha256sum "$Y" | cut -c1-16); py-spy-free"
say "key lines of the container's log:"
docker logs qwen-intel 2>&1 | grep -E 'PP transport|copy engines|Torch profiling|Profiler schedule|FN12|int8 handoff|batch queue|Capture cuda graph|cudagraph|CUDA graph' | filt | cut -c1-200 | sort | uniq -c | sort -rn | head -n 24 | while read -r l; do say "  $l"; done
timeout 700 python3 "$HERE/w49-trace.py" "$O" "$K" "$@" > "$O/trace.out" 2>&1 < /dev/null
rc=$?
say "w49-trace.py rc=$rc :: $(grep -E '^=== |decoders started|^decode:|^storm:|decoder errors|health after|Traceback|Error' "$O/trace.out" | filt | cut -c1-220 | tr '\n' ';')"
rm -rf "$O/prof"
docker cp "qwen-intel:$PROF_DIR" "$O/prof" > "$O/docker-cp.out" 2>&1
say "docker cp $PROF_DIR rc=$? :: $(find "$O/prof" -type f 2>/dev/null | wc -l) files, $(du -sh "$O/prof" 2>/dev/null | cut -f1): $(find "$O/prof" -type f -printf '%f %s\n' 2>/dev/null | sort | head -n 40 | tr '\n' ';' | cut -c1-1500)"
say "health after: $(curl -s -m 10 -o /dev/null -w '%{http_code}' http://127.0.0.1:8080/health); done"
exit $rc
