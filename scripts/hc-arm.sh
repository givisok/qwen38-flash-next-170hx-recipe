#!/bin/bash
# hc-arm.sh <tag> [needle] - one arm of the #70750-on-sm80 trial (the fused HC
# small-M kernel), runs INSIDE CT 101, detached, on the serving container:
#   pct exec 101 -- bash -c 'setsid nohup bash /root/qwen38fn/runs/nd/hc-arm.sh <tag> [needle] >/dev/null 2>&1 &'
# 1. marks: container start, the three HC binds, the develop worktree's commit,
#    KV pool, PLE residency; the server must be idle
# 2. 6 x sd_bench 1 4, each between two /metrics snapshots -> steps, ms per
#    verification step, mean acceptance length (qdm_metrics.py)
# 3. nd_probe --sets shape (prompt logprobs; prefill runs the op only in a last
#    chunk of <= 16 rows, so this gate is expected to stay bit-identical)
# 4. std_battery (solo TG, acceptance, N=6, cold prefill, needle 64k, greedy x2)
# 5. greedy texts of the battery's four tasks, saved for a text-level
#    comparison across builds (the op IS in the decode path)
# 6. with "needle": needle_1m
# Marks: /root/qwen38fn/runs/nd/<tag>.status (last line ARM DONE | ARM FAILED)
set -u
TAG=${1:?tag}; NEEDLE=${2:-}
R=/root/qwen38fn; S=$R/runs/nd; T=$R/tools; mkdir -p "$S"
ST=$S/$TAG.status; : > "$ST"
mark() { echo "$(date -u +%FT%TZ) $*" | tee -a "$ST"; }
# shellcheck disable=SC1091
source /root/.qwen38fn_env
cd "$R" || exit 1
Q=$S/qdm_metrics.py
mark "arm $TAG"
mark "container: $(docker inspect -f '{{.State.StartedAt}}' qwen-intel)"
mark "hc binds: $(docker inspect -f '{{range .Mounts}}{{.Source}} {{end}}' qwen-intel | grep -o '[^ ]*\(hyperconnection.py\|ops/hc.py\|hc_up_gate_mix_small_m.py\)' | tr '\n' ' ')"
mark "develop worktree: $(git -C /root/src/vllm-jump/develop log -1 --format='%h %s')"
mark "KV pool: $(docker logs qwen-intel 2>&1 | grep -o 'GPU KV cache size: [0-9,]* tokens' | tail -1)"
mark "PLE residency: $(tail -n 1 "$R/runs/tripwire.log" | grep -o 'PLE=[0-9.]*%')"
mark "running requests: $(python3 "$Q" running)"
python3 "$Q" snap "$S/$TAG.m0.json"; sleep 5
python3 "$Q" snap "$S/$TAG.m0b.json"
mark "idle check over 5 s: $(python3 "$Q" delta "$S/$TAG.m0.json" "$S/$TAG.m0b.json")"
for i in 1 2 3 4 5 6; do
  python3 "$Q" snap "$S/$TAG.pre$i.json"
  ( cd "$T" && python3 sd_bench.py 1 4 ) > "$S/$TAG.sdbench-$i.out" 2>&1
  rc=$?
  python3 "$Q" snap "$S/$TAG.post$i.json"
  mark "sd_bench $i rc=$rc N=1 medians tok/s (code prose structured): $(awk '/N=1:/{printf "%s ", $4}' "$S/$TAG.sdbench-$i.out")| $(python3 "$Q" delta "$S/$TAG.pre$i.json" "$S/$TAG.post$i.json")"
  sleep 3
done
( cd "$T" && python3 nd_probe.py "$TAG" --sets shape ) > "$S/$TAG.probe.out" 2>&1
mark "nd_probe rc=$? : $(grep -E 'differ' "$S/$TAG.probe.out" | tail -n 1 | cut -c1-200)"
python3 "$T/std_battery.py" > "$S/$TAG.battery.out" 2>&1
mark "std_battery rc=$? : $(grep -E 'battery acceptance|aggregate|TTFT|found=|byte-identical' "$S/$TAG.battery.out" | tr '\n' '|' | cut -c1-420)"
python3 - "$T/std_battery.py" > "$S/$TAG.greedy.out" 2>&1 <<'PY'
# the battery's four tasks, greedy, 400 tokens each: texts for a cross-build compare
import sys
src = open(sys.argv[1]).read()
exec(src.split('print("=== 1.')[0])  # definitions only (post_stream, TASKS); the key is in os.environ
for label, p in TASKS:
    _, _, n, txt = post_stream({"model": "qwen3.8", "prompt": p, "max_tokens": 400, "temperature": 0,
                                "stream": True, "stream_options": {"include_usage": True}})
    print(f"=== {label} ({n} tokens)\n{txt}\n")
PY
mark "greedy texts rc=$? : $(grep -c '^=== ' "$S/$TAG.greedy.out") tasks"
if [ "$NEEDLE" = needle ]; then
  ( cd "$T" && python3 needle_1m.py ) > "$S/$TAG.needle.out" 2>&1
  mark "needle_1m rc=$? : $(tail -n 2 "$S/$TAG.needle.out" | tr '\n' ' ' | cut -c1-200)"
fi
if grep -qE "rc=[1-9]|ARM FAILED" "$ST"; then mark "ARM FAILED"; else mark "ARM DONE"; fi
