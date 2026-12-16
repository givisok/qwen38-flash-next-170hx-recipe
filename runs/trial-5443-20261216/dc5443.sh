#!/bin/bash
# dc5443.sh - the server-down trial of 2026-12-17 (the candidate 5443de9e +
# the hand port of the fork): on the candidate the trial KEEPS serving, after
# probes44.sh has written its "probes done" and while the guard's grace still
# runs: scripts/probes/decode-consistency.sh once for every salt whose
# reference night5443.sh took on production before the arm (the file
# dc.salts; a fresh boot's cache is empty, so production's salts are new to
# the candidate). Every prompt is read with a salt of its own
# (DC_SALT_ROWS=1): a cold first ask on every boot - the kept boot has asked
# the Hermes prompt many times before this reading runs. What it reads: what the candidate computes in decode and in
# the short prefill steps after a cached prefix, against production's reading
# of the same prompts - the short steps are where the candidate of 12-15 left
# production's function (runs/diag-65-20261215.txt).
# It stops nothing and restores nothing: the guard brings production back
# when its grace is over. It acts on the watcher's lines only - probes44.sh's
# done line, or one that says no candidate was kept - and leaves without a
# reading on anything else. A run that fails, takes a few seconds or leaves
# no data file is written FAILED, never as done.
# Knobs for the mock test (tests/dc5443-mock-test.sh): RUN, D, O, IMG, TAG,
# SALTS_FILE, DC, WATCH, REF, WAIT, POLL, MIN_RUN_S, OUTDIR, HEALTHY_CMD,
# IMG_CMD, DC_SALT_ROWS.
set -u
RUN=${RUN:-/root/qwen38fn}
D=${D:-$RUN/runs/nd/trial-44d1-20261214}
O=${O:-$D/night5443}
IMG=${IMG:-vllm-jump-test:5443de9e}
TAG=${TAG:-trial5443}
SALTS_FILE=${SALTS_FILE:-$O/dc.salts}
DC=${DC:-$RUN/runs/jump-next/scripts/probes/decode-consistency.sh}
WATCH=${WATCH:-$D/probes44.log}
REF=${REF:-$D/dc5443.start}
WAIT=${WAIT:-9000}          # the phases before the probes: gates, the GPU suites, the boot, the arm, the draws
POLL=${POLL:-10}
MIN_RUN_S=${MIN_RUN_S:-5}
ROWS=${DC_SALT_ROWS:-1}         # the rows read on a salted prompt too (the probe's knob)
OUTDIR=${OUTDIR:-$RUN/runs/jump-next}
LOG=$D/dc5443.log
F='api[_-]?key|secret|password|bearer'
say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }
# the knob commands run in subshells: whatever they leave behind ends there
healthy() {
  if [ -n "${HEALTHY_CMD:-}" ]; then ( eval "$HEALTHY_CMD" )
  else [ "$(curl -s -m 10 -o /dev/null -w '%{http_code}' http://127.0.0.1:8080/health)" = 200 ]; fi
}
image() {
  if [ -n "${IMG_CMD:-}" ]; then ( eval "$IMG_CMD" )
  else docker inspect -f '{{.Config.Image}}' qwen-intel 2>/dev/null; fi
}
: > "$REF"
say "waiting for the done line of probes44.sh (the lines of $WATCH after this start), at most $WAIT s"
t0=$(date +%s); l=""
while :; do
  if [ "$WATCH" -nt "$REF" ] 2>/dev/null; then
    l=$(/usr/bin/grep -E 'probes done:|no kept candidate to probe|not the candidate that serves|nothing serves: no probes|no word from the watcher after' "$WATCH" 2>/dev/null | tail -n 1)
  fi
  [ -n "$l" ] && break
  [ $(( $(date +%s) - t0 )) -lt "$WAIT" ] || { say "no word from probes44.sh after $WAIT s: no readings, nothing touched"; exit 0; }
  sleep "$POLL"
done
say "the watcher: $(echo "$l" | cut -c1-200)"
case "$l" in *"probes done:"*) ;; *) say "no kept candidate to read: this one leaves"; exit 0 ;; esac
[ "$(image)" = "$IMG" ] || { say "not the candidate that serves ($(image)): no readings"; exit 0; }
healthy || { say "nothing serves: no readings"; exit 0; }
salts=$(tr '\n' ' ' < "$SALTS_FILE" 2>/dev/null)
[ -n "${salts// /}" ] || { say "no salt with a reference on production ($SALTS_FILE): the short steps are not read"; exit 0; }
i=0; bad=0
for s in $salts; do
  case "$s" in ''|*[!0-9]*) say "FAILED: '$s' is not a salt"; bad=$((bad + 1)); continue ;; esac
  i=$((i + 1))
  suf=$(printf '\\%03o' $((96 + i)))
  suf=$(printf "$suf")
  t=$(date +%s)
  ( cd "$RUN" && DC_SALT="$s" DC_SALT_ROWS="$ROWS" timeout 600 bash "$DC" "$TAG-$suf" 150 ) 2>&1 | /usr/bin/grep -viE "$F" >> "$LOG"
  rc=${PIPESTATUS[0]}
  el=$(( $(date +%s) - t ))
  have=no; [ -f "$OUTDIR/dc-$TAG-$suf.json" ] && have=yes
  say "dc $suf (salt $s) rc=$rc in $el s, the data file $have"
  if [ "$rc" != 0 ] || [ "$el" -lt "$MIN_RUN_S" ] || [ "$have" != yes ]; then bad=$((bad + 1)); fi
done
say "dc done: $i reading(s), $bad failed; health $(healthy && echo 200 || echo down)"
[ "$bad" = 0 ]
