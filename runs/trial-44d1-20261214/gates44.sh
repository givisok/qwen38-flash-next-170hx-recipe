#!/bin/bash
# gates44.sh - the two gates of the trial beside the serving production (base-trial.sh GATES_ONLY=1):
# the config check with its layer-type gate, the target and the draft model built without weights - on the
# candidate's image, tree and the very yml. Before the guard starts (the gates write the trial's status file).
RUN=/root/qwen38fn
D=$RUN/runs/nd/trial-44d1-20261214
LOG=$D/gates44.log
say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }
cd "$RUN" || exit 1
NEW_BASE=44d15cc43dd72c1ef9eca8e37ff08704897eb7b8 NEW_IMAGE=vllm-jump-test:44d15cc4 \
  NEW_FORK=/root/src/vllm-jump/watch-20261214-fork STOCK=/root/src/vllm-jump/watch-20261214-stock \
  YML=$RUN/configs/jump-1m-fp8-ssmbf16-mtp4-ngram-a1-rnull-idx.yml GATES_ONLY=1 \
  timeout 1500 bash "$D/bin/base-trial.sh" > "$D/gates44-driver.out" 2>&1
rc=$?
say "gates rc=$rc"
/usr/bin/grep -E 'gate (config|model) rc=|gates:|GATES' "$D/gates44-driver.out" | /usr/bin/grep -viE 'api[_-]?key|secret|password|bearer' | cut -c1-400 | while read -r l; do say "  $l"; done
say "health $(curl -s -m 10 -o /dev/null -w '%{http_code}' http://127.0.0.1:8080/health); containers: $(docker ps --format '{{.Names}}' | tr '\n' ' ')"
