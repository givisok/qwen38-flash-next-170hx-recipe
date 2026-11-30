#!/usr/bin/env bash
# nd-trace-arm.sh - one DIAGNOSTIC boot of the production stack with the per-op
# tracer (scripts/nd_trace/), to find the first op whose output changes between
# two identical forwards.
#
#  * config configs/nd-trace.yml: the production yml minus compilation-config
#    plus enforce-eager (no CUDA graphs, no torch.compile: inside those no op
#    reaches the dispatcher). Same key, same model, same everything else.
#  * launcher run-qwen38fn-jump-nd.sh: generated from run-qwen38fn-jump.sh with
#    a $ND_EXTRA_ARGS slot in the docker command and --restart no (a crash must
#    not loop). The production launcher is not touched.
#  * env: ND_TRACE=1, PYTHONPATH=/nd/site (sitecustomize -> nd_trace import
#    hook), ND_TRACE_DIR=/nd/trace.
#  Then: the untraced probe (is the noise there in eager mode?), three traced
#  requests of 128 tokens, and nd_diff.py per pipeline rank.
#
# Does NOT restore production: scripts/switch-config.sh afterwards.
# usage (on CT101): bash /root/qwen38fn/runs/nd/nd-trace-arm.sh   (detached is fine)
set -uo pipefail
S=/root/qwen38fn/runs/nd
ST=$S/trace-arm.status
TOOLS=/root/qwen38fn/tools
: > "$ST"
say() { echo "$(date -u +%H:%M:%SZ) $*" | tee -a "$ST"; }
cd /root/qwen38fn
export ND_EXTRA_ARGS="-v $S/site:/nd/site:ro -v $S/trace:/nd/trace -e PYTHONPATH=/nd/site -e ND_TRACE=1 -e ND_TRACE_DIR=/nd/trace"

say "1/6 configs"
python3 - <<'PY' 2>&1 | tee -a "$ST"
import os
src = open("/root/qwen38fn/configs/jump-1m-fp8-ssmbf16-mtp4-ngram.yml").read()
i = src.index("# compilation: full decode graphs")
j = src.index("enable-flashinfer-autotune")
yml = src[:i] + (
    "# diagnostic boot: no CUDA graphs and no torch.compile, so every op reaches the dispatcher\n"
    "enforce-eager: true\n"
) + src[j:]
assert "compilation-config" not in yml and "api-key" in yml and yml.count("enforce-eager") == 1
p = "/root/qwen38fn/configs/nd-trace.yml"
open(p, "w").write(yml)
os.chmod(p, 0o600)
l = open("/root/qwen38fn/run-qwen38fn-jump.sh").read()
a = '  --entrypoint vllm "$IMAGE" \\\n'
assert l.count(a) == 1 and l.count("--restart unless-stopped") == 1
l = l.replace(a, "  $ND_EXTRA_ARGS \\\n" + a).replace("--restart unless-stopped", "--restart no")
q = "/root/qwen38fn/run-qwen38fn-jump-nd.sh"
open(q, "w").write(l)
os.chmod(q, 0o755)
print("configs ok:", p, q)
PY
docker image inspect -f '{{range .Config.Env}}{{println .}}{{end}}' vllm-jump-test:70b67cf8 | grep -i -E '^PYTHON|^PATH' | tee -a "$ST"

say "2/6 stopping production, launching the diagnostic stack"
docker stop -t 30 qwen-intel >/dev/null 2>&1
rm -f "$S"/trace/*
T0=$(date +%s)
CONFIG=$PWD/configs/nd-trace.yml bash ./run-qwen38fn-jump-nd.sh 2>&1 | tee -a "$ST"

say "3/6 waiting for HTTP 200"
cat > "$S/wait.py" <<'PY'
import sys, urllib.request
sys.path.insert(0, "/root/qwen38fn/tools")
import ab_batt as m
try:
    r = urllib.request.urlopen(urllib.request.Request(m.BASE + "/v1/models", headers=m.hdr()), timeout=10)
    print(r.status)
except Exception as e:  # noqa: BLE001
    print("down", type(e).__name__)
PY
for i in $(seq 1 300); do
  st=$(docker inspect -f '{{.State.Status}}' qwen-intel 2>/dev/null || echo gone)
  [ "$st" != running ] && { say "container is $st after $(( $(date +%s) - T0 )) s"; break; }
  c=$(python3 "$S/wait.py" 2>/dev/null | tail -1)
  case "$c" in 200) say "HTTP 200 after $(( $(date +%s) - T0 )) s"; break;; esac
  sleep 5
done
docker logs qwen-intel 2>&1 | grep -E 'nd_trace|Traceback|ERROR' | head -20 | tee -a "$ST"
c=$(python3 "$S/wait.py" 2>/dev/null | tail -1)
[ "$c" = 200 ] || { say "ABORT: server not up ($c). Last log lines:"; docker logs --tail 40 qwen-intel 2>&1 | tee -a "$ST"; exit 1; }

say "4/6 untraced probe on the eager stack"
( cd "$TOOLS" && python3 nd_probe.py nd-eager-$(date -u +%Y%m%dT%H%M%SZ) --sets shape --prompts 3 --salts 3 ) 2>&1 | tee "$S/eager-probe.out" | tee -a "$ST"

say "5/6 three traced requests (128 tokens)"
python3 - <<'PY' 2>&1 | tee -a "$ST"
import os, sys, time
sys.path.insert(0, "/root/qwen38fn/tools")
import ab_batt as m
import nd_probe as p
import ssm_drift as sd
p.post = lambda body, timeout=900: (m.post("/v1/completions", body, timeout=timeout), 0.0)  # a dead worker must not hang the run
ids = m.tokenize_ids(sd.seed_text(*sd.STD_SEEDS[0]))[:128]
open("/root/qwen38fn/runs/nd/trace/armed", "w").close()
res = []
for k in range(3):
    lp, tp, u, wall = p.solo(ids, f"nd-trace-{k}-{time.time_ns()}")
    res.append((lp, tp))
    print(f"traced run {k}: {wall:.1f} s, cached {u['cached']}")
os.remove("/root/qwen38fn/runs/nd/trace/armed")
for a in range(3):
    for b in range(a + 1, 3):
        print(f"  run {a} vs {b}: {p.fmt(p.diff(res[a][0], res[b][0], res[a][1], res[b][1]))}")
PY
ls -la "$S/trace" | tee -a "$ST"

say "6/6 computational ops whose float output differs, in order (the first lines are where two identical forwards part)"
for r in 0 1 2; do
  f1=$S/trace/r${r}_0001.txt; f2=$S/trace/r${r}_0002.txt
  if [ -f "$f1" ] && [ -f "$f2" ]; then
    say "--- rank $r"
    python3 "$S/tools/nd_firstdiff.py" "$S/trace" "$(basename "$f1")" "$(basename "$f2")" 2>&1 | head -60 | tee -a "$ST"
  else
    say "rank $r: trace files missing"
  fi
done
say "TRACE DONE - the diagnostic stack is still serving in eager mode; restore production with switch-config.sh"
