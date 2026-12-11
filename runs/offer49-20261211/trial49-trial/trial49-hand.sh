#!/bin/bash
# trial49-hand.sh - 2026-12-11, by hand: the work the watcher and the probes
# wrapper of this trial should have done on the kept candidate. Both left
# without it: each matched the bare word KEPT at the start of the trial's
# status line, and the driver writes a UTC stamp before every mark (the
# lesson of 2026-12-10, repeated - runs/trial49-20261211.txt). The storm
# draws first, then the four probes; never together, the probes would
# lengthen the draws' TTFTs. It stops nothing and restores nothing.
RUN=/root/qwen38fn
D=$RUN/runs/nd/trial-a796-69899
W=$D/w46
O=$D/trial49
LOG=$D/trial49-hand.log
YML=$RUN/configs/jump-1m-fp8-ssmbf16-mtp4-ngram-a1-rnull-idx.yml
say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }
[ "$(docker inspect -f '{{.Config.Image}}' qwen-intel 2>/dev/null)" = vllm-jump-test:a7969e71 ] || { say "not the candidate that serves: nothing taken"; exit 1; }
[ "$(curl -s -m 10 -o /dev/null -w '%{http_code}' http://127.0.0.1:8080/health)" = 200 ] || { say "nothing serves: nothing taken"; exit 1; }
rm -f "$O/hand.done"
say "the storm draws at K = 4, 6, 8 on the kept candidate"
timeout 600 bash "$W/w46-draws.sh" "$O/draws" 4 6:540000 8:540000 >> "$LOG" 2>&1; say "the draws rc=$?"
say "the four probes on the kept candidate"
( cd "$RUN" && PROD_IMAGE=vllm-jump-test:a7969e71 BUDGET=300 timeout 420 bash "$W/prod-refs.sh" "$O/probes" "$YML" ) >> "$LOG" 2>&1; say "the probes rc=$?"
say "done: health $(curl -s -m 10 -o /dev/null -w '%{http_code}' http://127.0.0.1:8080/health)"
touch "$O/hand.done"
