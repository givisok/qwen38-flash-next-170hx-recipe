#!/bin/bash
# a monitor beside the suites (it stops nothing): production's health, the PLE table, anon pages, once a minute
D=/root/qwen38fn/runs/nd/trial-a796-69899
M=$D/monitor-suites.log
while [ -e "$D/monitor.on" ]; do
  ple=$(timeout 20 python3 /root/qwen38fn/tools/ple_lock.py 2>/dev/null | /usr/bin/grep -oE 'table resident [0-9.]+/[0-9.]+ GiB \([0-9.]+%\)' | head -n 1)
  echo "$(date -u +%T) health $(curl -s -m 5 -o /dev/null -w '%{http_code}' http://127.0.0.1:8080/health) anon $(awk '/^AnonPages:/{printf "%.2f", $2/1048576}' /proc/meminfo)GiB $ple suite-containers $(docker ps --format '{{.Names}}' | /usr/bin/grep -vc qwen-intel)" >> "$M"
  sleep 60
done
