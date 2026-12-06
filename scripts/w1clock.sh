#!/bin/bash
# Repo copy of the rig's runs/nd/fix/w1clock.sh (2026-12-06).
# w1clock.sh - beside the chain: every 2 s the host's CPU load (permille of
# all threads), the clock of the cores (min, p25, median, p90, max MHz), the
# load average and the CPU pressure stall. Log: runs/nd/logs/w1-clock.log.
# Ends when runs/nd/w1-clock.stop exists, or after 3 h.
cd /root/qwen38fn
L=runs/nd/logs/w1-clock.log
echo "# $(date -u +%FT%TZ) start; governor: $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null || echo none); nproc $(nproc)" >> $L
read -r -a p < <(head -n 1 /proc/stat)
t0=$(date +%s)
while [ ! -e runs/nd/w1-clock.stop ] && [ $(( $(date +%s) - t0 )) -lt 10800 ]; do
  read -r -a c < <(head -n 1 /proc/stat)
  busy=0; tot=0
  for i in 1 2 3 4 5 6 7 8 9; do d=$(( ${c[$i]} - ${p[$i]} )); tot=$((tot + d)); [ $i -ne 4 ] && [ $i -ne 5 ] && busy=$((busy + d)); done
  mapfile -t mhz < <(grep MHz /proc/cpuinfo | awk '{printf "%.0f\n", $4}' | sort -n)
  n=${#mhz[@]}
  echo "$(date -u +%T) busy $(( busy * 1000 / (tot > 0 ? tot : 1) )) permille; mhz min ${mhz[0]} p25 ${mhz[n/4]} med ${mhz[n/2]} p90 ${mhz[n*9/10]} max ${mhz[n-1]}; loadavg $(cut -d' ' -f1-3 /proc/loadavg); psi-cpu $(grep -oE 'some avg10=[0-9.]+' /proc/pressure/cpu)" >> $L
  p=("${c[@]}")
  sleep 2
done
echo "# $(date -u +%FT%TZ) end" >> $L
