#!/bin/bash
# CT101: 6 concurrent long requests, py-spy on the three PP workers for 22 s, metrics around the window. No restart.
set -u
PS=/root/qwen38fn/runs/nd/py-spy
OUT=/root/qwen38fn/runs/pyspy6-$(date -u +%Y%m%dT%H%M%SZ); mkdir -p "$OUT"
set -a; . /root/.qwen38fn_env; set +a
echo "=== $(date -u '+%F %T') UTC out=$OUT"
python3 /root/hb3/hb_metrics.py > "$OUT/m_start.json"
for i in 1 2 3 4 5 6; do python3 /root/hb3/qdm_load.py > "$OUT/load_$i.txt" 2>&1 & done
sleep 5
python3 /root/hb3/hb_metrics.py > "$OUT/m0.json"
T0=$(date +%s.%N)
for p in $(pgrep -f "VLLM::Worker_PP"); do
  name=$(tr '\0' ' ' < /proc/$p/cmdline | awk '{print $1}' | tr -d 'VLLM::')
  "$PS" record --nonblocking -r 100 -d 22 --threads --idle --format raw -p "$p" -o "$OUT/raw_${name}_$p.txt" > "$OUT/pyspy_${name}.log" 2>&1 &
done
wait
T1=$(date +%s.%N)
python3 /root/hb3/hb_metrics.py > "$OUT/m1.json"
echo "window $(echo "$T1 - $T0" | bc) s"
wait
python3 /root/hb3/hb_metrics.py > "$OUT/m_end.json"
echo "--- load results:"; for i in 1 2 3 4 5 6; do tail -n 1 "$OUT/load_$i.txt"; done
echo "--- pyspy logs:"; for f in "$OUT"/pyspy_*.log; do echo "$(basename $f): $(tail -n 1 $f)"; done
ls -la "$OUT" | head -20
echo "health after: $(curl -s -o /dev/null -w '%{http_code}' --max-time 8 http://127.0.0.1:8080/health) errors $(docker logs qwen-intel 2>&1 | grep -cE 'ERROR|Traceback \(most recent call last\)')"
echo "$OUT" > /root/hb3/last_out
