#!/bin/bash
# CT101: the #71495 mixed-step probe, two draws, on the running server. No restart.
set -u
OUT=/root/qwen38fn/runs/gdnmix-$(date -u +%Y%m%dT%H%M%SZ)
mkdir -p "$OUT"
find /root/qwen38fn/runs -maxdepth 1 -type d -name 'gdnmix-*' -empty -delete
set -a; . /root/.qwen38fn_env; set +a
echo "=== $(date -u '+%F %T') UTC out=$OUT"
docker inspect qwen-intel --format 'before: started={{.State.StartedAt}} restarts={{.RestartCount}}'
python3 /tmp/gdnmix/mix_run.py "$OUT" 1 2>&1
sleep 6
python3 /tmp/gdnmix/mix_run.py "$OUT" 2 2>&1
echo "health after: $(curl -s -o /dev/null -w '%{http_code}' --max-time 8 http://127.0.0.1:8080/health)"
docker inspect qwen-intel --format 'after: restarts={{.RestartCount}}'
ls -la "$OUT" | sed 's/^/  /'
tar czf /tmp/gdnmix-out.tgz -C "$(dirname "$OUT")" "$(basename "$OUT")"
ls -la /tmp/gdnmix-out.tgz
