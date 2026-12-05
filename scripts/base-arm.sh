#!/bin/bash
# base-arm.sh <tag> [reps] - the whole measurement set on whichever stack is
# serving, inside CT 101. Both stacks of a base move get the same one, so the
# two tags compare:
#   ab_run.sh        the A/B kit's arm: ladder, parallel turns, cold prefill,
#                    logprob gate, contention (reps), then std_battery,
#                    sd_bench 1 4 and needle_1m
#   ab_turns.py      a 6-turn conversation
#   ab_recall.py     recall-your-own-reply
#   sd_bench.py 8    the concurrency aggregate at N=8 (the battery's own is N=6)
#   jump-deepcheck.sh  tool calls, tools-less guard, /v1/messages, n-gram copy,
#                    speculation and speed at depth, cache turnaround; then
#                    needle 120k, resume-decode, 4-agent stress, sd_bench x2,
#                    std_battery, retokenization
#   deep-logprob.sh  teacher-forced logprobs by band: code twice (the stack's
#                    own noise), prose, Russian
# Detached use: it must outlive the ssh it started from.
#   pct exec 101 -- bash -c 'setsid nohup bash /root/qwen38fn/runs/jump-next/scripts/base-arm.sh <tag> >/dev/null 2>&1 < /dev/null &'
# runs/jump-next/<tag>.status: one line per step; the last is
# ARM done <health> | ARM stopped: the stack is not serving.
set -u
TAG=${1:?tag}
REPS=${2:-5}
RUN=/root/qwen38fn
J=$RUN/runs/jump-next
T=$RUN/tools
S=$RUN/runs/jump/scripts
DEEP=$RUN/runs/jump/deep
OUT=$RUN/runs/mnbt-ab
YML=$RUN/configs/jump-1m-fp8-ssmbf16-mtp4-ngram.yml
mkdir -p "$J"
ST=$J/$TAG.status
# shellcheck disable=SC1091
source /root/.qwen38fn_env
export QWEN38FN_API_KEY

say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$ST"; }
health() { curl -s -m 10 -o /dev/null -w '%{http_code}' http://127.0.0.1:8080/health; }
tail_say() { tail -n "$1" "$2" | cut -c1-200 | while read -r l; do say "  $l"; done; }

say "arm $TAG on $(docker inspect -f '{{.Config.Image}} started {{.State.StartedAt}}' qwen-intel)"
[ "$(health)" = 200 ] || { say "ARM stopped: the stack is not serving"; exit 1; }

t0=$(date +%s)
timeout --foreground 3600 bash "$T/ab_run.sh" "$TAG" "$YML" "ladder,conc,cold,logprob,contention" "$REPS"
say "ab_run rc=$? in $(( ($(date +%s) - t0) / 60 )) min"
grep -nE '^== battery|^rc=|needle|PASS|FAIL|tok/s|resident=' "$OUT/$TAG.log" 2>/dev/null \
  | cut -c1-200 | tail -n 40 | while read -r l; do say "  $l"; done

t0=$(date +%s)
timeout --foreground 900 python3 "$T/ab_turns.py" "$TAG-turns" 40000 600 > "$J/$TAG-turns.out" 2>&1
say "turns rc=$? in $(( $(date +%s) - t0 )) s"; tail_say 14 "$J/$TAG-turns.out"

t0=$(date +%s)
timeout --foreground 1500 python3 "$T/ab_recall.py" "$TAG-recall" > "$J/$TAG-recall.out" 2>&1
say "recall rc=$? in $(( $(date +%s) - t0 )) s"; tail_say 14 "$J/$TAG-recall.out"

t0=$(date +%s)
timeout --foreground 1200 python3 "$T/sd_bench.py" 8 > "$J/$TAG-sd8.out" 2>&1
say "sd_bench 8 rc=$? in $(( $(date +%s) - t0 )) s"; tail_say 16 "$J/$TAG-sd8.out"

t0=$(date +%s)
timeout --foreground 2400 bash "$S/jump-deepcheck.sh" "$TAG-deep" > "$J/$TAG-deepcheck.out" 2>&1
say "deepcheck rc=$? in $(( ($(date +%s) - t0) / 60 )) min"
grep -E 'rc=' "$DEEP/$TAG-deep/summary.txt" 2>/dev/null | cut -c1-120 | while read -r l; do say "  $l"; done

t0=$(date +%s)
timeout --foreground 2400 bash "$S/deep-logprob.sh" "$TAG-lp" 2 > "$J/$TAG-logprob.out" 2>&1
say "deep logprobs rc=$? in $(( $(date +%s) - t0 )) s"
grep -E 'rc=' "$DEEP/$TAG-lp/logprob-summary.txt" 2>/dev/null | cut -c1-120 | while read -r l; do say "  $l"; done

say "ARM done: health $(health)"
