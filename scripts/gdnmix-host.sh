#!/bin/bash
# PVE host: push the probe, wait for an idle rig, run it, pull the results, clean up.
set -u
pct exec 101 -- mkdir -p /tmp/gdnmix
pct push 101 /tmp/gdnmix-mix_run.py /tmp/gdnmix/mix_run.py
pct push 101 /tmp/gdnmix-ct.sh /tmp/gdnmix/ct.sh
for i in $(seq 1 20); do
  MAX=$(nvidia-smi --query-gpu=power.draw --format=csv,noheader,nounits | sort -n | tail -1 | cut -d. -f1)
  [ "$MAX" -lt 70 ] && break
  echo "GPUs busy (max ${MAX} W), waiting 15 s"; sleep 15
done
echo "idle check: max power ${MAX} W"
pct exec 101 -- bash /tmp/gdnmix/ct.sh
rc=$?
pct pull 101 /tmp/gdnmix-out.tgz /tmp/gdnmix-out.tgz
pct exec 101 -- rm -rf /tmp/gdnmix /tmp/gdnmix-out.tgz
rm -f /tmp/gdnmix-mix_run.py /tmp/gdnmix-ct.sh
echo "ct rc=$rc"
ls -la /tmp/gdnmix-out.tgz
