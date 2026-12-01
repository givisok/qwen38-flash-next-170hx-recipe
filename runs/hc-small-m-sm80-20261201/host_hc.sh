# PVE host: wait for idle GPUs, run the #70750 arm in CT101, check prod. usage: host_hc.sh <tag>
set -u
TAG=$1
for i in $(seq 1 30); do
  MAX=$(nvidia-smi --query-gpu=power.draw --format=csv,noheader,nounits | sort -n | tail -1 | cut -d. -f1)
  [ "$MAX" -lt 70 ] && break
  echo "GPUs busy (max ${MAX} W), waiting 20 s"; sleep 20
done
echo "idle check: max power ${MAX} W"
pct exec 101 -- bash /root/hb2/run_hc.sh "$TAG"
echo "--- prod after: $(pct exec 101 -- curl -s -o /dev/null -w '%{http_code}' --max-time 8 http://127.0.0.1:8080/health) errors=$(pct exec 101 -- bash -c 'docker logs qwen-intel 2>&1 | grep -cE "ERROR|Traceback \(most recent call last\)"') restarts=$(pct exec 101 -- docker inspect qwen-intel --format '{{.RestartCount}}')"
