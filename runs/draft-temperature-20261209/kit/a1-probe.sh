#!/bin/bash
# a1-probe.sh - the trial's sampled probe on the serving stack, detached:
# the lanes of draft_probe.py at N=1 (two passes) and N=8 (one pass) with the
# agents' sampling. Status runs/nd/dts/a1-probe.status, last line PROBE DONE.
# Started with: scripts/ct.sh launch /root/qwen38fn/runs/nd/dts/a1-probe.sh
cd /root/qwen38fn || exit 1
. /root/.qwen38fn_env
T=prod-a1-20261210
S=runs/nd/dts/a1-probe.status
: > "$S"
say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$S"; }
say "PROBE start: $(docker inspect -f '{{.Config.Image}} started {{.State.StartedAt}} restarts {{.RestartCount}}' qwen-intel); yml sha16 $(sha256sum configs/jump-1m-fp8-ssmbf16-mtp4-ngram.yml | cut -c1-16)"
for spec in n1:1:2 n8:8:1; do
  IFS=: read -r name n passes <<< "$spec"
  t0=$(date +%s)
  python3 runs/nd/dts/bin/draft_probe.py "runs/nd/dts/$T-probe-$name.json" "$n" "$passes" > "runs/nd/dts/$T-probe-$name.out" 2>&1
  say "step probe-$name: rc=$? in $(( $(date +%s) - t0 )) s; $(grep -E 'TOTAL' "runs/nd/dts/$T-probe-$name.out" | sed -E 's/^pass [0-9]+ //' | tr '\n' '|' | cut -c1-420)"
done
say "PROBE DONE; HTTP $(curl -s -m 10 -o /dev/null -w '%{http_code}' -H "Authorization: Bearer $QWEN38FN_API_KEY" http://127.0.0.1:8080/v1/models), restarts $(docker inspect -f '{{.RestartCount}}' qwen-intel)"
