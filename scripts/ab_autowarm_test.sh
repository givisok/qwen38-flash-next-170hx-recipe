#!/bin/bash
# Test drive for ple-autowarm.sh against the LIVE server (no restart, nothing
# deployed). Installs nothing. Run inside CT 101:
#   pct exec 101 -- bash /root/qwen38fn/tools/ab_autowarm_test.sh
set -u
T=/root/qwen38fn/tools
R=/root/qwen38fn/runs
M=/home/models/qwen38fn-awq-g32
res() { python3 "$T/ple_resident.py" | cut -c1-150; }
idle() { python3 "$T/ab_idle.py"; }
dropple() {  # test only: forget the PLE pages, like right after a reboot
  python3 - <<'PY'
import glob, os
for p in sorted(glob.glob("/home/models/qwen38fn-awq-g32/official-fp8-ple-model-*-of-00131.safetensors")):
    fd = os.open(p, os.O_RDONLY)
    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    os.close(fd)
PY
}

echo "### start $(date -u +%T)  $(idle)"
echo "### T1  --once on an already warm server"
"$T/ple-autowarm.sh" --once

echo "### T2  post-boot cache simulated: PLE pages dropped, ~41 GiB of weight shards read in"
dropple
cat "$M"/f1-layer-*.safetensors > /dev/null
res
t0=$(date +%s)
"$T/ple-autowarm.sh" --once
echo "T2 took $(( $(date +%s) - t0 ))s"
res
idle

echo "### T3  --watch with a 60 s check; PLE pages dropped at +20 s (periodic re-warm must fire)"
: > "$R/ple-autowarm.log"
PLE_AUTOWARM_CHECK_S=60 setsid nohup "$T/ple-autowarm.sh" --watch >/dev/null 2>&1 < /dev/null &
sleep 20
dropple
echo "after the drop: $(res)"
sleep 115
pkill -f 'ple-autowarm.sh --watch'
sleep 1
echo "--- watcher log ---"
cat "$R/ple-autowarm.log"
echo "--- state ---"
res
idle
echo "### end $(date -u +%T)"
