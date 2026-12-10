#!/bin/bash
# run_hc3.sh <tag> <image> <tree> - the HC bench of 2026-12-10 in a side container
# on GPU 1, beside production: the image's package with the tree's files over
# it, the way the serving launcher mounts it. Waits for idle GPUs first;
# HC_MS and HB_GPU come from the environment. The bench's output: /root/hb3/out/<tag>/
set -u
TAG=${1:?tag}; IMG=${2:?image}; TREE=${3:?tree}
GPU=${HB_GPU:-1}
B=/root/hb3
O=$B/out/$TAG
mkdir -p "$O"
say() { echo "$(date -u '+%F %T') UTC $*" | tee -a "$O/run.log"; }
[ -d "$TREE/vllm" ] || { say "ABORT: $TREE has no vllm/"; exit 2; }
[ "$(curl -s -m 10 -o /dev/null -w '%{http_code}' http://127.0.0.1:8080/health)" = 200 ] || { say "ABORT: production is not serving"; exit 2; }
[ "$(docker ps -q --filter name=hc3- | wc -l)" = 0 ] || { say "ABORT: another hc3 container runs"; exit 2; }
for i in $(seq 1 30); do
  MAX=$(nvidia-smi --query-gpu=power.draw --format=csv,noheader,nounits | sort -n | tail -n 1 | cut -d. -f1)
  [ "${MAX:-999}" -lt 70 ] && break
  say "GPUs busy (max ${MAX} W), waiting 20 s"; sleep 20
done
say "idle check: max power ${MAX} W; free/total MiB: $(nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader | tr '\n' ';')"
say "image $IMG; tree $TREE at $(git -C "$TREE" rev-parse --short=10 HEAD 2>/dev/null), branch $(git -C "$TREE" branch --show-current 2>/dev/null)"
( while :; do echo "$(date +%s) $(nvidia-smi --query-gpu=index,power.draw --format=csv,noheader,nounits | awk -F', ' -v g="$GPU" '$1 != g {printf "%s ", $2}')"; sleep 1; done ) > "$O/others.power" &
PW=$!
timeout --foreground 1500 docker run --rm --name "hc3-$TAG" --network none --memory 8g --memory-swap 8g --cpus 4 --gpus "device=$GPU" \
  -v "$B:/bench:ro" -v "$O:/out" -v "$TREE:/src:ro" \
  -e HC_OUT=/out/result.json -e HC_TAG="$TAG" -e HC_MS="${HC_MS:-1,5,10,16,20,25,31,32,35,40,45,64,80,512,2048,8192}" \
  -e HC_MEM_FRAC="${HC_MEM_FRAC:-0.035}" \
  -e TRITON_CACHE_DIR=/tmp/triton -e VLLM_CACHE_ROOT=/tmp/vllm-cache -e VLLM_LOGGING_LEVEL=WARNING \
  -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e VLLM_NO_USAGE_STATS=1 \
  --entrypoint bash "$IMG" -c '
    set -e
    P=$(python3 -c "import importlib.util as u; print(u.find_spec(\"vllm\").origin)")
    D=$(dirname "$P")
    mkdir -p /work && cp -a "$D" /work/
    tar -C /src/vllm --exclude=.git -cf - . | tar -C /work/vllm -xf -
    cd /work; export PYTHONPATH=/work
    python3 /bench/hb_hc3.py
  ' 2>&1 | tee -a "$O/run.log"
RC=${PIPESTATUS[0]}
kill "$PW" 2>/dev/null; wait "$PW" 2>/dev/null
say "the other two cards during the run: max $(awk '{if ($2+0 > m) m = $2+0; if ($3+0 > m) m = $3+0} END {print m}' "$O/others.power") W; samples over 90 W: $(awk '$2+0 > 90 || $3+0 > 90' "$O/others.power" | wc -l) of $(wc -l < "$O/others.power")"
say "rc=$RC; production after: health $(curl -s -m 10 -o /dev/null -w '%{http_code}' http://127.0.0.1:8080/health)"
exit $RC
