#!/bin/bash
# switch-config.sh <config.yml> - relaunch the serving container of the NEW
# stack with another stack yml (same image, same fork tree), wait until it
# serves, and fall back to the production config if it does not.
# Inside CT 101, detached (it must outlive the ssh it started from):
#   pct exec 101 -- bash -c 'setsid nohup bash /root/qwen38fn/runs/ssm-ab/switch-config.sh /root/qwen38fn/configs/<exp>.yml >/dev/null 2>&1 &'
#   ... or with no argument: the production config (plain run-qwen38fn-jump.sh).
# BOOT_TIMEOUT (default 1500 s) is the budget per boot. The key never appears
# on a command line: /v1/models is polled through python with the env key.
# Verdict: /root/qwen38fn/runs/ssm-ab/switch-<stamp>.status; the last line is
# SWITCHED to <config> in N s | BACK TO PROD in N s | DOWN | ABORT.
set -u
EXP=${1:-}
RUN=/root/qwen38fn
S=$RUN/runs/ssm-ab; mkdir -p "$S"
ST=$S/switch-$(date -u +%Y%m%dT%H%M%SZ).status
BOOT_TIMEOUT=${BOOT_TIMEOUT:-1500}
# shellcheck disable=SC1091
source /root/.qwen38fn_env
code() { python3 -c "
import os, urllib.request
r = urllib.request.Request('http://127.0.0.1:8080/v1/models', headers={'Authorization': 'Bearer ' + os.environ['QWEN38FN_API_KEY']})
try:
    with urllib.request.urlopen(r, timeout=10) as x: print(x.status)
except Exception: print('000')
"; }
mark() { echo "$(date -u +%FT%TZ) $*" | tee -a "$ST"; }
try() {  # $1 = CONFIG value ('' = the launcher's default), $2 = label
  local T0=$(date +%s) dead=0
  ( cd "$RUN" && CONFIG="$1" bash run-qwen38fn-jump.sh ) > "$S/switch-$$.launch.out" 2>&1 || mark "$2: launch rc=$?"
  while [ $(( $(date +%s) - T0 )) -lt "$BOOT_TIMEOUT" ]; do
    if [ "$(code)" = 200 ]; then
      mark "$2: HTTP 200 after $(( $(date +%s) - T0 )) s"
      return 0
    fi
    case "$(docker inspect -f '{{.State.Status}}' qwen-intel 2>/dev/null)" in
      running) dead=0 ;;
      *) dead=$((dead + 1)); [ "$dead" -ge 12 ] && break ;;
    esac
    sleep 5
  done
  mark "$2: not serving after $(( $(date +%s) - T0 )) s"
  return 1
}
[ -n "$EXP" ] && [ ! -f "$EXP" ] && { mark "ABORT: missing $EXP"; exit 2; }
docker logs qwen-intel > "$S/switch-$$.before.dockerlog" 2>&1
mark "before: $(docker inspect -f '{{.State.StartedAt}}' qwen-intel 2>/dev/null), /v1/models $(code)"
T0=$(date +%s)
docker stop -t 30 qwen-intel
mark "stopped the serving container"
if [ -z "$EXP" ]; then
  try "" prod && { mark "SWITCHED to prod config in $(( $(date +%s) - T0 )) s"; exit 0; }
  mark "DOWN: the production config does not serve - needs a hand"; exit 1
fi
if try "$EXP" experiment; then
  mark "SWITCHED to $EXP in $(( $(date +%s) - T0 )) s"
  exit 0
fi
docker logs qwen-intel > "$S/switch-$$.failed.dockerlog" 2>&1
mark "the experiment config does not serve - falling back to the production config"
if try "" prod; then mark "BACK TO PROD in $(( $(date +%s) - T0 )) s"; exit 1; fi
mark "DOWN: neither config serves - needs a hand"
exit 1
