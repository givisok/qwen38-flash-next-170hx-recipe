# PVE host side: wait for idle GPUs, run one arm in CT101, then check prod. usage: host_step.sh <backend> <tag> [gemm]
set -u
B=$1; TAG=$2; GEMM=${3:-}
for i in $(seq 1 30); do
  MAX=$(nvidia-smi --query-gpu=power.draw --format=csv,noheader,nounits | sort -n | tail -1 | cut -d. -f1)
  if [ "$MAX" -lt 70 ]; then break; fi
  echo "GPUs busy (max ${MAX} W), waiting 20 s"; sleep 20
done
echo "idle check: max power ${MAX} W"
pct exec 101 -- bash /root/hb/run_arm.sh "$B" "$TAG" $GEMM
echo "--- prod after: $(pct exec 101 -- curl -s -o /dev/null -w '%{http_code}' --max-time 8 http://127.0.0.1:8080/health) errors_total=$(pct exec 101 -- bash -c 'docker logs qwen-intel 2>&1 | grep -cE "ERROR|Traceback \(most recent call last\)"') restarts=$(pct exec 101 -- docker inspect qwen-intel --format '{{.RestartCount}}')"
