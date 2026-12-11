#!/bin/bash
# prod54-control.sh - offer 54: the control of greedy-under-load.py on the
# production that is back after window B (it serves meanwhile). The first
# version of the script stays beside as it ran; this one is the corrected.
# The key comes from the env file and is used by the battery's module in the
# Authorization header only; nothing of it reaches the output.
W=/root/qwen38fn/runs/nd/trial-a796-69899/w46
. /root/.qwen38fn_env
O=$W/prod54-under-load.out
rm -f "$W/prod54-under-load.done"
{
  echo "## $(date -u +%FT%TZ) production under load: image $(docker inspect -f '{{.Config.Image}}' qwen-intel) started $(docker inspect -f '{{.State.StartedAt}}' qwen-intel) restarts $(docker inspect -f '{{.RestartCount}}' qwen-intel); health $(curl -s -m 10 -o /dev/null -w '%{http_code}' http://127.0.0.1:8080/health)"
  echo "## script sha16 $(sha256sum "$W/greedy-under-load.py" | cut -c1-16); $(grep -c . "$W/greedy-under-load.py") lines"
  timeout 420 python3 -I "$W/greedy-under-load.py" 6 3000 10 4
  echo "## rc=$? at $(date -u +%FT%TZ); health after $(curl -s -m 10 -o /dev/null -w '%{http_code}' http://127.0.0.1:8080/health)"
} > "$O" 2>&1
touch "$W/prod54-under-load.done"
