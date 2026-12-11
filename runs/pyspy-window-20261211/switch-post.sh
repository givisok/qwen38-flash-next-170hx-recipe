#!/bin/bash
# switch-post.sh - the usual set on a production that was just switched to
# another base (2026-12-11: a7969e711d + the hand-off fix). It serves
# meanwhile; nothing here touches the config, the container or the trees.
#   1. the stack by its marks and the teacher-forced logprobs of this boot
#      against the CANDIDATE's arm (after.sh's variant that lives in the
#      switch's directory: the same image, tree and config as the trial ran,
#      so the bins must be bit for bit the trial's)
#   2. the four probes (prod-refs.sh; PROD_IMAGE is the new image; the new
#      config goes to the retention probe)
#   3. the step time against N (w46-lane.sh)
#   4. the storm draws at K = 4, 6, 8 (w46-draws.sh)
# Started detached (scripts/ct.sh launch) once the switch has written its
# SWITCHED line. Knobs for the mock test (tests/switch-post-mock-test.sh):
# RUN, D, W, HERE, PROD_IMAGE, YML, LOG, IMG_CMD, HEALTHY_CMD, AFTER_CMD,
# REFS_CMD, LANE_CMD, DRAW_CMD.
set -u
RUN=${RUN:-/root/qwen38fn}
D=${D:-/root/qwen38fn/runs/nd/trial-a796-69899/a796}
W=${W:-$(dirname "$D")/w46}
HERE=${HERE:-$(dirname "$(readlink -f "$0")")}   # the kit: prod-refs.sh, w46-lane.sh, w46-draws.sh
PROD_IMAGE=${PROD_IMAGE:-vllm-jump-test:a7969e71}
YML=${YML:-$RUN/configs/jump-1m-fp8-ssmbf16-mtp4-ngram-a1-rnull-idx.yml}
LOG=${LOG:-$D/post.log}
say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }
# the knob commands run in subshells: whatever they leave behind ends there
healthy() {
  if [ -n "${HEALTHY_CMD:-}" ]; then ( eval "$HEALTHY_CMD" )
  else [ "$(curl -s -m 10 -o /dev/null -w '%{http_code}' http://127.0.0.1:8080/health)" = 200 ]; fi
}
img() {
  if [ -n "${IMG_CMD:-}" ]; then ( eval "$IMG_CMD" )
  else docker inspect -f '{{.Config.Image}}' qwen-intel 2>/dev/null; fi
}
run() {  # $1 = what, $2 = the command
  local what=$1 cmd=$2 t rc
  t=$(date +%s)
  ( eval "$cmd" ) >> "$LOG" 2>&1   # a subshell: the command's exit is read here
  rc=$?
  say "$what rc=$rc in $(( $(date +%s) - t )) s"
  return "$rc"
}
mkdir -p "$D/probes" "$D/lane" "$D/draws"
healthy || { say "ABORT: nothing serves: the post checks are not run"; exit 1; }
[ "$(img)" = "$PROD_IMAGE" ] || { say "ABORT: the serving container is on $(img), not on $PROD_IMAGE"; exit 1; }
say "post: image $PROD_IMAGE$( [ -n "${IMG_CMD:-}" ] || echo ", $(docker inspect -f 'started {{.State.StartedAt}} restarts {{.RestartCount}}' qwen-intel)")"
say "1/4 the stack by its marks; the logprobs of this boot against the candidate's arm"
run "after.sh" "( cd $RUN && bash $D/after.sh )" || true
say "2/4 the four probes"
run "prod-refs" "( cd $RUN && PROD_IMAGE=$PROD_IMAGE bash $HERE/prod-refs.sh $D/probes $YML )" || true
say "3/4 the step time against N"
run "the lane pass" "timeout 900 bash $HERE/w46-lane.sh $D/lane" || true
say "4/4 the storm draws at K = 4, 6, 8"
run "the draws" "timeout 600 bash $HERE/w46-draws.sh $D/draws 4 6:540000 8:540000" || true
say "post done: health $(healthy && echo 200 || echo down); the draws: $(grep -h 'storm: prompt' "$D/draws"/draw-*.out 2>/dev/null | /usr/bin/grep -oE 'prompt_tokens=[0-9]+ ttft=[0-9.]+ s' | tr '\n' ';')"
say "the logprobs: $(grep -hE 'baseline -> this boot' "$D/after.log" 2>/dev/null | sed -E 's/.*code1 \(code\)/code1/; s/.*code2 \(code\)/code2/; s/.*prose \(prose\)/prose/; s/.*ru \(ru\)/ru/' | cut -c1-150 | tr '\n' '|')"
