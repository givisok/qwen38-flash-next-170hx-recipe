#!/bin/bash
# probes44.sh - the server-down trial of 2026-12-14: on the candidate the
# trial KEEPS serving (KEEP_NEW=1), after kept44.sh has taken its storm draws
# and while the guard's grace runs: the window's four probes (retention, the
# Hermes probe through the parser, interleave, Hermes raw - prod-refs.sh with
# the candidate's image; their references are taken on production after the
# restore), then bi_probe.py (offer 56: a greedy request alone and beside
# decoders; a cold prompt's logprobs whole and beside another prefill).
# It stops nothing and restores nothing: the guard brings production back
# when its grace is over.
# Order by the word: guard44.sh, trial44.sh, kept44.sh, this one,
# deadline44.sh (all detached, scripts/ct.sh launch).
# It acts on the watcher's lines only: the draws' line ("the draws rc="), or
# one that says the candidate was not kept - then it leaves without a probe.
# A step that must not be skipped fails loudly: an rc of a run that took a
# few seconds, or a missing output, is written as FAILED (and a file
# probes.failed is left), never as done.
# Knobs for the mock test (tests/trial44-probes-mock-test.sh): RUN, D, O,
# IMG, YML, PROBES, BI, BI_ARGS, WATCH, REF, WAIT, POLL, BUDGET, MIN_PROBE_S,
# HEALTHY_CMD, IMG_CMD.
set -u
RUN=${RUN:-/root/qwen38fn}
D=${D:-$RUN/runs/nd/trial-44d1-20261214}
O=${O:-$D/trial44}
IMG=${IMG:-vllm-jump-test:44d15cc4}
YML=${YML:-$RUN/configs/jump-1m-fp8-ssmbf16-mtp4-ngram-a1-rnull-idx.yml}
PROBES=${PROBES:-$D/bin2/prod-refs.sh}
BI=${BI:-$RUN/runs/nd/pub/bi_probe.py}
BI_ARGS=${BI_ARGS:-cand-44d1}   # both sets are the default of bi_probe.py (--sets takes decode, split or decode,split - "both" is not a value)
WATCH=${WATCH:-$D/trial49-kept.log}   # kept44.sh's log
REF=${REF:-$D/probes44.start}
WAIT=${WAIT:-9000}            # the phases before the draws: gates 2 + GPU 18 + boot 6 + the arm 33 min
POLL=${POLL:-10}
BUDGET=${BUDGET:-300}         # prod-refs.sh's own: the later probes are skipped after it
MIN_PROBE_S=${MIN_PROBE_S:-5}
LOG=$D/probes44.log
F='api[_-]?key|secret|password|bearer'
say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }
healthy() {
  if [ -n "${HEALTHY_CMD:-}" ]; then ( eval "$HEALTHY_CMD" )
  else [ "$(curl -s -m 10 -o /dev/null -w '%{http_code}' http://127.0.0.1:8080/health)" = 200 ]; fi
}
image() {
  if [ -n "${IMG_CMD:-}" ]; then ( eval "$IMG_CMD" )
  else docker inspect -f '{{.Config.Image}}' qwen-intel 2>/dev/null; fi
}
# the key for the probes, from the rig's env file: into the environment only
# shellcheck disable=SC1091
[ -f /root/.qwen38fn_env ] && . /root/.qwen38fn_env
export QWEN38FN_API_KEY=${QWEN38FN_API_KEY:-}
: > "$REF"
say "waiting for the draws of kept44.sh (the lines of $WATCH after this start), at most $WAIT s"
t0=$(date +%s); l=""
while :; do
  if [ "$WATCH" -nt "$REF" ] 2>/dev/null; then
    l=$(/usr/bin/grep -E 'the draws rc=|the trial ended without keeping|driver is gone and the candidate is not kept|not the candidate that serves|nothing serves: no draws|the trial.s guard is not running' "$WATCH" 2>/dev/null | tail -n 1)
  fi
  [ -n "$l" ] && break
  [ $(( $(date +%s) - t0 )) -lt "$WAIT" ] || { say "no word from the watcher after $WAIT s: no probes, nothing touched"; exit 0; }
  sleep "$POLL"
done
say "the watcher: $(echo "$l" | cut -c1-200)"
case "$l" in *"the draws rc="*) ;; *) say "no kept candidate to probe: this one leaves"; exit 0 ;; esac
[ "$(image)" = "$IMG" ] || { say "not the candidate that serves ($(image)): no probes"; exit 0; }
healthy || { say "nothing serves: no probes"; exit 0; }
mkdir -p "$O/probes" || { say "FAILED: cannot make $O/probes - the four probes are not taken"; : > "$O/probes.failed"; exit 0; }
t=$(date +%s)
( cd "$RUN" && PROD_IMAGE="$IMG" BUDGET="$BUDGET" timeout 480 bash "$PROBES" "$O/probes" "$YML" ) >> "$LOG" 2>&1
rc=$?; el=$(( $(date +%s) - t ))
n=$(ls "$O/probes"/prod-*.out 2>/dev/null | wc -l)
say "the four probes rc=$rc in $el s, $n output file(s)"
if [ "$rc" != 0 ] || [ "$el" -lt "$MIN_PROBE_S" ] || [ "$n" -lt 4 ]; then
  say "FAILED: the four probes did not all run (rc=$rc, $el s, $n of 4 files)"; : > "$O/probes.failed"
fi
if [ -f "$BI" ]; then
  t=$(date +%s)
  ( cd "$RUN" && timeout 900 python3 "$BI" $BI_ARGS --out "$O/bi" ) > "$O/bi-probe.out" 2>&1
  rc=$?
  say "bi_probe rc=$rc in $(( $(date +%s) - t )) s :: $(tail -n 1 "$O/bi-probe.out" | grep -viE "$F" | cut -c1-300)"
else
  say "bi_probe.py is not at $BI: not run"
fi
say "probes done: health $(healthy && echo 200 || echo down)"
