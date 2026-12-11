#!/bin/bash
# w49.sh check|gates|go - offer 49 (2026-12-11, on the user's «Делай до 9 утра
# можешь не спрашивать делай все.»): why the stages of the pipeline wait on the
# candidate a7969e711d - the GPU profile of the stack (torch profiler through
# /start_profile) in pure decode and in the mixed step, a cold prompt beside
# six decoders. Reading the two trees first found the code of the hand-off
# equal (the fork's increment is the same on both bases; pp_transport,
# gpu_worker, model_runner, parallel_state, the scheduler and the engine core
# differ in nothing that orders a step), so the window looks at the GPU.
#   check   the preconditions and the plan of scripts/second-boot.sh (DRY=1):
#           nothing touched
#   gates   base-trial.sh's phase 0 on the candidate's image, tree and the very
#           yml, beside the serving stack: jump-config-check.py and
#           jump-modelcheck.py (two side containers, one at a time, ~2 min);
#           the mark w46/gates.done carries the yml's sha16
#   before  the before pass is w46.sh's own: w46-before.sh (detached)
#   go      the word: the guard, then scripts/second-boot.sh (both detached)
#           with the candidate's config - stop, boot, the GPU profile (3 s in
#           pure decode, 3 s in the mixed step, the traces copied out of the
#           container) and the draws at K = 4, 6, 8 (py-spy, the clean storms),
#           restore; after the restore second-boot.sh runs w49-post.sh (the
#           references, the logprobs of the boot against the baseline arm's,
#           the lane pass and one draw on production).
# go needs three things: the mark w46/w49-ready (w49-go.sh makes it), the before
# pass done on the boot that serves (w46/before.done), and the gates passed on
# the very yml (its sha16 in w46/gates.done).
# Knobs: YML2 (the candidate's config; default: the gated one of the next trial
# plus the profiler-config block, made by w49-yml.sh), FORK49 and HEAD49 (the
# tree and its commit; default: the candidate's), GUARD_GRACE (3600 s from the
# candidate's KEPT to the guard's own restore), BOOT_TIMEOUT (600), PROBE_BUDGET
# (1200), PROBES49 (the probes of the second boot, one shell line each); a
# file w49.env beside this script sets any of them for the window at hand
# (read before the defaults are resolved from them).
# POST49 (what runs on production after the restore: the default is
#           w49-post.sh, the whole post pass; `true` when another window
#           follows at once and the last boot gets the pass - offer 54)
set -u
RUN=/root/qwen38fn
D=$RUN/runs/nd/trial-a796-69899
J=$RUN/runs/jump-next
W=$D/w46
HERE=$(dirname "$(readlink -f "$0")")
# w49.env beside this script (KEY=VALUE lines): the knobs of the window at
# hand - FORK49, HEAD49, YML2, PROBES49. Read BEFORE the defaults below are
# resolved from them (the first gates of the fix window of 2026-12-11 ran on
# the candidate's tree: the file was read after the tree was chosen). Never
# written by a script: made by hand before the word, printed by check.
[ -f "$W/w49.env" ] && . "$W/w49.env"
FORK=${FORK49:-/root/src/vllm-jump/trial-a796-69899}
FORK_HEAD=${HEAD49:-9ce787768d}
BASE=a7969e711d0c399ab6e652d833873969d54ad5e4
IMAGE=vllm-jump-test:a7969e71
PROD_IMAGE=vllm-jump-test:f8d35134
YML2=${YML2:-$RUN/configs/jump-1m-fp8-ssmbf16-mtp4-ngram-a1-rnull-idx-prof.yml}
RESTORE="bash runs/jump-next/scripts/switch-to.sh run-qwen38fn-jump.sh runs/nd/dts/run-qwen38fn-jump.a1-back.sh"
GUARD_GRACE=${GUARD_GRACE:-3600}
BOOT_TIMEOUT=${BOOT_TIMEOUT:-600}
PROBE_BUDGET=${PROBE_BUDGET:-1200}
PROBES49=${PROBES49:-"timeout 700 bash $W/w49-trace.sh $W/cand49 6"$'\n'"timeout 900 bash $W/w46-draws.sh $W/cand49/draws 4 6:540000 8:540000"}
mkdir -p "$W"
LOG=$W/w49.log
say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }
fail() { say "ABORT: $*"; exit 1; }
health() { curl -s -m 10 -o /dev/null -w '%{http_code}' http://127.0.0.1:8080/health; }
image() { docker inspect -f '{{.Config.Image}}' qwen-intel 2>/dev/null; }
busy() {  # the drivers and watchers that must not run beside this one
  pgrep -f "base-trial\.sh|base-arm\.sh|ab_run\.sh|switch-to\.sh|deep-logprob|jump-deepcheck|trial-guard\.sh|trial-window\.sh|second-boot\.sh|prod-refs\.sh|w46-lane\.sh|w46-draws\.sh|w46-post\.sh|w46-mix\.py|lane_probe\.py|w49-trace\.sh|w49-trace\.py|w49-post\.sh" \
    | while read -r p; do [ "$p" != "$$" ] && [ "$p" != "${PPID:-0}" ] && echo "$p"; done | /usr/bin/grep -c .
}
preconditions() {
  [ -f "$HERE/w46-lane.sh" ] && [ -f "$HERE/w46-lane-table.py" ] && [ -f "$HERE/lane_probe.py" ] && [ -f "$HERE/w46-draws.sh" ] \
    && [ -f "$HERE/w46-mix.py" ] && [ -f "$HERE/w46-post.sh" ] && [ -f "$HERE/prod-refs.sh" ] || fail "the kit is not whole in $HERE"
  [ -f "$HERE/w49-trace.sh" ] && [ -f "$HERE/w49-trace.py" ] && [ -f "$HERE/w49-post.sh" ] || fail "the kit of offer 49 is not whole in $HERE"
  [ -x "$RUN/run-qwen38fn-jump.sh" ] || fail "the launcher is missing"
  [ -f "$D/bin2/second-boot.sh" ] && [ -f "$D/bin2/trial-guard.sh" ] || fail "bin2 has no second-boot.sh / trial-guard.sh"   # both run by bash
  [ -x "$D/bin/base-trial.sh" ] || fail "bin has no base-trial.sh"
  [ -x /root/qwen38fn/runs/nd/py-spy ] || fail "py-spy is missing"
  [ -s /root/qwen38fn/tools/corpora/corpus-code.txt ] || fail "the code corpus is missing"
  [ -s /root/qwen38fn/tools/sd_bench.py ] || fail "sd_bench.py is missing"
  [ "$(health)" = 200 ] || fail "nothing serves"
  [ "$(image)" = "$PROD_IMAGE" ] || fail "the serving container is on $(image), not on $PROD_IMAGE"
  [ "$(docker ps -q | wc -l)" = 1 ] || fail "another container runs: $(docker ps --format '{{.Names}}' | tr '\n' ' ')"
  [ "$(busy)" = 0 ] || fail "$(busy) drivers or watchers run"
  [ -z "$(git -C "$FORK" status --porcelain)" ] || fail "the candidate tree is dirty"
  [ "$(git -C "$FORK" rev-parse --short=10 HEAD)" = "$FORK_HEAD" ] || fail "the candidate tree is at $(git -C "$FORK" rev-parse --short=10 HEAD), not at $FORK_HEAD"
  docker image inspect "$IMAGE" > /dev/null 2>&1 || fail "the image $IMAGE is missing"
  [ -f "$YML2" ] || fail "the candidate's config $YML2 is missing"
  YML_SHA=$(sha256sum "$YML2" | cut -c1-16)
  PROF=$(grep -cE '^profiler-config:' "$YML2" || true)
  for f in "$D/bin/jump-config-check.py" "$D/bin/jump-modelcheck.py"; do [ -f "$f" ] || fail "bin has no $(basename "$f") (the gates need it)"; done
  [ "$(iptables -t nat -S DOCKER 2>/dev/null | /usr/bin/grep -c .)" -ge 1 ] || fail "the nat DOCKER chain is gone: docker publishes no port after a restart"
  [ -s "$D/baseline.tag" ] || fail "baseline.tag is missing"
  [ -x "$J/scripts/switch-to.sh" ] || fail "the switch is missing"
}
# The mark carries the yml's sha16 AND the tree's commit: w49.sh's tree is a
# knob (w46.sh's was a constant), so a mark made for another tree must not open.
gated() { [ "$(cat "$W/gates.done" 2>/dev/null)" = "$YML_SHA $FORK_HEAD" ]; }
gates() {  # base-trial.sh's phase 0, on this candidate's image, tree and the very yml
  local stamp env a b
  stamp=$(date -u +%Y%m%dT%H%M%SZ); env=$W/gates-$stamp.env
  docker inspect -f '{{range .Config.Env}}{{println .}}{{end}}' qwen-intel 2>/dev/null \
    | grep -E '^VLLM_[A-Z0-9_]+=' | grep -vE '^VLLM_(ENABLE_CUDA|CUDA_|BUILD_|IMAGE_TAG|USAGE)' \
    | awk 'length($0) < 120' > "$env"
  chmod 600 "$env"
  gate() {  # $1 = name, $2 = the script in bin/, $3 = the container's memory: the image's package with the tree's files over it
    local rc
    timeout --foreground 900 docker run --rm --gpus "device=${SELF_GPU:-1}" --network none \
      --memory "$3" --cpus 8 --env-file "$env" \
      -v "$FORK:/src:ro" -v "${MODELS_DIR:-/home/models}:/models:ro" \
      -v "$YML2:/extra/stack.yml:ro" -v "$D/bin/$2:/extra/$2:ro" \
      -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e VLLM_NO_USAGE_STATS=1 \
      -e TRITON_CACHE_DIR=/tmp/triton -e VLLM_CACHE_ROOT=/tmp/vllm-cache \
      --entrypoint bash "$IMAGE" -c '
        set -e
        P=$(python3 -c "import importlib.util as u; print(u.find_spec(\"vllm\").origin)")
        D=$(dirname "$P")
        mkdir -p /work && cp -a "$D" /work/
        tar -C /src/vllm --exclude=.git -cf - . | tar -C /work/vllm -xf -
        cd /work; export PYTHONPATH=/work
        python3 /extra/'"$2"' /extra/stack.yml
      ' > "$W/gate-$1-$stamp.log" 2>&1 < /dev/null
    rc=$?
    chmod 600 "$W/gate-$1-$stamp.log"
    say "gate $1 rc=$rc :: $(grep -E 'layer types|LAYER-TYPE|MODEL BUILT|Error|error|must be' "$W/gate-$1-$stamp.log" | grep -viE 'api[_-]?key|secret|password|bearer' | cut -c1-200 | tail -n 6 | tr '\n' ';')"
    return $rc
  }
  say "gates on $(basename "$YML2") (sha16 $YML_SHA), image $IMAGE, the tree $FORK at $(git -C "$FORK" rev-parse --short=10 HEAD) on $(git -C "$FORK" branch --show-current), beside $(image)"
  gate config jump-config-check.py 4g; a=$?
  gate model jump-modelcheck.py 6g; b=$?
  rm -f "$env"
  if [ "$a" = 0 ] && [ "$b" = 0 ]; then
    echo "$YML_SHA $FORK_HEAD" > "$W/gates.done"
    say "gates: config rc=0, model rc=0 - passed on sha16 $YML_SHA, the tree $FORK_HEAD"
  else
    rm -f "$W/gates.done"
    fail "gates: config rc=$a, model rc=$b - not passed, the window will not start on this yml"
  fi
}
archive() {  # the marks and logs of an earlier second boot go aside, not away
  for f in guard49.on guard49.restored guard49.log second-boot.status second-boot.log; do
    [ -e "$D/$f" ] && mv -f "$D/$f" "$D/$f.$(date -u +%Y%m%dT%H%M%SZ).prev"
  done
  return 0
}
case "${1:-}" in
  check)
    preconditions
    say "check: the preconditions hold; PLE $(timeout 30 python3 /root/qwen38fn/tools/ple_lock.py 2>/dev/null | /usr/bin/grep -oE 'table resident [0-9.]+/[0-9.]+ GiB \([0-9.]+%\)' | head -n 1); free $(free -g | awk 'NR == 2 {print $7 " GiB available"}')"
    say "the candidate's config: $(basename "$YML2"), sha16 $YML_SHA, profiler-config blocks: $PROF; the tree $FORK at $FORK_HEAD"
    say "the gates: $(gated && echo "passed on this very file and tree (mark: $(cat "$W/gates.done"))" || echo "NOT passed on this file and tree (mark: $(cat "$W/gates.done" 2>/dev/null || echo none)) - run: w49.sh gates")"
    [ -f "$W/w49.env" ] && say "w49.env: $(grep -vE '^\s*(#|$)' "$W/w49.env" | cut -c1-220 | tr '\n' ';')"
    say "the before pass: $([ -f "$W/before.done" ] && echo "done $(date -u -r "$W/before.done" +%FT%TZ) on $(head -n 1 "$W/before/draws.log" 2>/dev/null | grep -oE 'vllm-jump-test:[a-z0-9]+ started [0-9T:-]+')" || echo NOT done - run w46-before.sh)"
    say "plan: go = the guard (grace $GUARD_GRACE s) + second-boot.sh: stop, $(basename "$YML2") on $IMAGE, the tree $FORK_HEAD at $FORK, then the probes:"
    echo "$PROBES49" | while read -r l; do say "  $l"; done
    archive
    say "the DRY plan of second-boot.sh:"
    ( cd "$RUN" && env D="$D" NEW_BASE="$BASE" NEW_IMAGE="$IMAGE" NEW_FORK="$FORK" YML2="$YML2" PROD_IMAGE="$PROD_IMAGE" NEG_YML= \
        PROBES="$PROBES49" PROBE_BUDGET="$PROBE_BUDGET" BOOT_TIMEOUT="$BOOT_TIMEOUT" BASE_TRIAL="$D/bin/base-trial.sh" \
        PROD_REFS="${POST49-bash $W/w49-post.sh}" DRY=1 bash "$D/bin2/second-boot.sh" ) 2>&1 | cut -c1-220
    ;;
  gates)
    preconditions
    gates
    ;;
  before)
    # the pass takes ~10 min and runs beside production: detached, never in a session that can be cut
    echo "run it detached: scripts/ct.sh launch $HERE/w46-before.sh (then: $HERE/w49.sh check)" >&2
    exit 2
    ;;
  go)
    preconditions
    [ -f "$W/w49-ready" ] || fail "the ready mark is not there (w49-go.sh makes it)"
    [ -f "$W/before.done" ] || fail "the before pass is not done"
    gated || fail "the gates have not passed on $(basename "$YML2") as it is now (sha16 $YML_SHA): run w49.sh gates"
    t0=$(date +%s)
    while :; do  # no request of a user is cut by the stop: wait for an idle server, two minutes at most
      n=$(curl -s -m 10 http://127.0.0.1:8080/metrics 2>/dev/null | /usr/bin/grep -E '^vllm:num_requests_running\{' | awk '{s += $NF} END {print s + 0}')
      [ "$n" = 0 ] || [ $(( $(date +%s) - t0 )) -ge 120 ] && break
      say "$n request(s) running: waiting"; sleep 10
    done
    say "go: the requests running now $n"
    archive
    mkdir -p "$D/w46/keep"
    for f in "$D"/prod-*.out "$D/prod-refs.log" "$D"/post-compare-*.txt "$D/after.log" "$D/post.tag" "$D/post.dockerlog" "$D/post-logprob.out"; do
      [ -e "$f" ] && cp -p "$f" "$D/w46/keep/"
    done
    say "starting the guard of the window (grace $GUARD_GRACE s)"
    ( cd "$RUN" && env D="$D" ST="$D/second-boot.status" ON="$D/guard49.on" GL="$D/guard49.log" MARK="$D/guard49.restored" \
        PROD_IMAGE="$PROD_IMAGE" RESTORE_CMD="$RESTORE" GUARD_GRACE="$GUARD_GRACE" \
        DRIVER_CMD="pgrep -f '$D/bin2/[s]econd-boot.sh' > /dev/null" \
        setsid nohup bash "$D/bin2/trial-guard.sh" > "$D/guard49-driver.out" 2>&1 < /dev/null & )
    for i in 1 2 3 4 5; do [ -e "$D/guard49.on" ] && break; sleep 1; done
    { [ -e "$D/guard49.on" ] && pgrep -f "trial-guard.sh" > /dev/null; } || fail "the guard did not start"
    say "guard: $(tail -n 1 "$D/guard49.log" | cut -c1-200)"
    say "starting the window: $(basename "$YML2") on $IMAGE, the tree at $FORK_HEAD"
    ( cd "$RUN" && env D="$D" NEW_BASE="$BASE" NEW_IMAGE="$IMAGE" NEW_FORK="$FORK" YML2="$YML2" PROD_IMAGE="$PROD_IMAGE" NEG_YML= \
        PROBES="$PROBES49" PROBE_BUDGET="$PROBE_BUDGET" BOOT_TIMEOUT="$BOOT_TIMEOUT" BASE_TRIAL="$D/bin/base-trial.sh" \
        PROD_REFS="${POST49-bash $W/w49-post.sh}" \
        setsid nohup bash "$D/bin2/second-boot.sh" > "$D/w49-driver.out" 2>&1 < /dev/null & )
    for i in 1 2 3 4 5 6; do pgrep -f "$D/bin2/[s]econd-boot.sh" > /dev/null && break; sleep 1; done
    pgrep -f "$D/bin2/[s]econd-boot.sh" > /dev/null || fail "the window did not start: $(tail -n 3 "$D/w49-driver.out" | cut -c1-200)"
    say "started: guard $(pgrep -fc "$D/bin2/[t]rial-guard.sh"), second-boot $(pgrep -fc "$D/bin2/[s]econd-boot.sh")"
    ;;
  *)
    echo "usage: w49.sh check|gates|before|go" >&2; exit 2 ;;
esac
