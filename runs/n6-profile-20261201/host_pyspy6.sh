set -u
for i in $(seq 1 30); do
  MAX=$(nvidia-smi --query-gpu=power.draw --format=csv,noheader,nounits | sort -n | tail -1 | cut -d. -f1)
  [ "$MAX" -lt 70 ] && break
  echo "GPUs busy (max ${MAX} W), waiting 20 s"; sleep 20
done
echo "idle check: max power ${MAX} W"
pct exec 101 -- bash /root/hb3/hb_pyspy6.sh
OUT=$(pct exec 101 -- cat /root/hb3/last_out)
echo "OUT=$OUT"
for f in m_start.json m0.json m1.json m_end.json; do pct pull 101 "$OUT/$f" "/tmp/hb3_$f"; done
for p in $(pct exec 101 -- bash -c "ls $OUT/raw_*.txt"); do pct pull 101 "$OUT/$p" "/tmp/hb3_$p"; done
ls -la /tmp/hb3_* | head -12
