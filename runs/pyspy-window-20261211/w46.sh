#!/bin/bash
# w46.sh check|gates|before|go - offer 46: the py-spy window on the candidate
# a7969e711d (2026-12-11, on the user's «Да давай»). Where the parallel loss
# of the base move sits: the step time against N and py-spy on the PP workers
# at K = 1, 2, 4, 6, 8 on both stacks.
#   check   the preconditions and the plan of scripts/second-boot.sh (DRY=1):
#           nothing touched
#   gates   base-trial.sh's phase 0 on the candidate's image, tree and the very
#           yml, beside the serving stack: jump-config-check.py and
#           jump-modelcheck.py (two side containers, one at a time, ~2 min);
#           the mark w46/gates.done carries the yml's sha16
#   before  on the production that serves (requests and py-spy
#           --nonblocking, nothing else): the lane pass, then the draws
#           -> w46/before/; ends with the mark w46/before.done
#   go      the word: the guard, then scripts/second-boot.sh (both detached)
#           with the candidate's config of the next trial - stop, boot, the
#           lane pass and the draws on the candidate, restore; after the
#           restore second-boot.sh runs w46-post.sh (the references, the
#           logprobs of the boot against the baseline arm's, the lane pass
#           and one draw on production).
# go needs three things: the mark w46/w46-ready (w46-go.sh makes it), the before
# pass done on the boot that serves, and the gates passed on the very yml (its
# sha16 in w46/gates.done). The first window of 2026-12-11 00:17 MSK was lost
# to a yml that was never gated: production's yml with the bridge alone keeps
# retention 17280, which the new base refuses for a Mamba hybrid.
# Knobs: YML2 (the candidate's config; default: the dense-retention one that
# booted twice on 2026-12-10), GUARD_GRACE (3600 s from the candidate's KEPT to
# the guard's own restore), BOOT_TIMEOUT (600), PROBE_BUDGET (1800).
set -u
RUN=/root/qwen38fn
D=$RUN/runs/nd/trial-a796-69899
J=$RUN/runs/jump-next
W=$D/w46
HERE=$(dirname "$(readlink -f "$0")")
FORK=/root/src/vllm-jump/trial-a796-69899
FORK_HEAD=9ce787768d
BASE=a7969e711d0c399ab6e652d833873969d54ad5e4
IMAGE=vllm-jump-test:a7969e71
PROD_IMAGE=vllm-jump-test:f8d35134
YML2=${YML2:-$RUN/configs/jump-1m-fp8-ssmbf16-mtp4-ngram-a1-rnull-idx.yml}
RESTORE="bash runs/jump-next/scripts/switch-to.sh run-qwen38fn-jump.sh runs/nd/dts/run-qwen38fn-jump.a1-back.sh"
GUARD_GRACE=${GUARD_GRACE:-3600}
BOOT_TIMEOUT=${BOOT_TIMEOUT:-600}
PROBE_BUDGET=${PROBE_BUDGET:-1800}
DRAWS="1 2 4 6:540000 8:540000"
PROBES="timeout 900 bash $W/w46-lane.sh $W/cand/lane"$'\n'"timeout 1200 bash $W/w46-draws.sh $W/cand $DRAWS"
mkdir -p "$W"
LOG=$W/w46.log
say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }
fail() { say "ABORT: $*"; exit 1; }
health() { curl -s -m 10 -o /dev/null -w '%{http_code}' http://127.0.0.1:8080/health; }
image() { docker inspect -f '{{.Config.Image}}' qwen-intel 2>/dev/null; }
busy() {  # the drivers and watchers that must not run beside this one
  pgrep -f "base-trial\.sh|base-arm\.sh|ab_run\.sh|switch-to\.sh|deep-logprob|jump-deepcheck|trial-guard\.sh|trial-window\.sh|second-boot\.sh|prod-refs\.sh|w46-lane\.sh|w46-draws\.sh|w46-post\.sh|w46-mix\.py|lane_probe\.py" \
    | while read -r p; do [ "$p" != "$$" ] && [ "$p" != "${PPID:-0}" ] && echo "$p"; done | /usr/bin/grep -c .
}
preconditions() {
  [ -f "$HERE/w46-lane.sh" ] && [ -f "$HERE/w46-lane-table.py" ] && [ -f "$HERE/lane_probe.py" ] && [ -f "$HERE/w46-draws.sh" ] \
    && [ -f "$HERE/w46-mix.py" ] && [ -f "$HERE/w46-post.sh" ] && [ -f "$HERE/prod-refs.sh" ] || fail "the kit is not whole in $HERE"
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
  for f in "$D/bin/jump-config-check.py" "$D/bin/jump-modelcheck.py"; do [ -f "$f" ] || fail "bin has no $(basename "$f") (the gates need it)"; done
  [ "$(iptables -t nat -S DOCKER 2>/dev/null | /usr/bin/grep -c .)" -ge 1 ] || fail "the nat DOCKER chain is gone: docker publishes no port after a restart"
  [ -s "$D/baseline.tag" ] || fail "baseline.tag is missing"
  [ -x "$J/scripts/switch-to.sh" ] || fail "the switch is missing"
}
gated() { [ "$(cat "$W/gates.done" 2>/dev/null)" = "$YML_SHA" ]; }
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
  say "gates on $(basename "$YML2") (sha16 $YML_SHA), image $IMAGE, tree $FORK_HEAD, beside $(image)"
  gate config jump-config-check.py 4g; a=$?
  gate model jump-modelcheck.py 6g; b=$?
  rm -f "$env"
  if [ "$a" = 0 ] && [ "$b" = 0 ]; then
    echo "$YML_SHA" > "$W/gates.done"
    say "gates: config rc=0, model rc=0 - passed on sha16 $YML_SHA"
  else
    rm -f "$W/gates.done"
    fail "gates: config rc=$a, model rc=$b - not passed, the window will not start on this yml"
  fi
}
archive() {  # the marks and logs of an earlier second boot go aside, not away
  for f in guard46.on guard46.restored guard46.log second-boot.status second-boot.log; do
    [ -e "$D/$f" ] && mv -f "$D/$f" "$D/$f.$(date -u +%Y%m%dT%H%M%SZ).prev"
  done
  return 0
}
case "${1:-}" in
  check)
    preconditions
    say "check: the preconditions hold; PLE $(timeout 30 python3 /root/qwen38fn/tools/ple_lock.py 2>/dev/null | /usr/bin/grep -oE 'table resident [0-9.]+/[0-9.]+ GiB \([0-9.]+%\)' | head -n 1); free $(free -g | awk 'NR == 2 {print $7 " GiB available"}')"
    say "the candidate's config: $(basename "$YML2"), sha16 $YML_SHA; the gates: $(gated && echo passed on this very file || echo NOT passed on this file - run: w46.sh gates)"
    say "plan: before = the lane pass and the draws ($DRAWS) on production; go = the guard (grace $GUARD_GRACE s) + second-boot.sh: stop, $(basename "$YML2") on $IMAGE, the lane pass and the draws on the candidate, restore, w46-post.sh"
    archive
    say "the DRY plan of second-boot.sh:"
    ( cd "$RUN" && env D="$D" NEW_BASE="$BASE" NEW_IMAGE="$IMAGE" NEW_FORK="$FORK" YML2="$YML2" PROD_IMAGE="$PROD_IMAGE" NEG_YML= \
        PROBES="$PROBES" PROBE_BUDGET="$PROBE_BUDGET" BOOT_TIMEOUT="$BOOT_TIMEOUT" BASE_TRIAL="$D/bin/base-trial.sh" \
        PROD_REFS="bash $W/w46-post.sh" DRY=1 bash "$D/bin2/second-boot.sh" ) 2>&1 | cut -c1-220
    ;;
  gates)
    preconditions
    gates
    ;;
  before)
    preconditions
    rm -f "$W/before.done"
    [ -d "$W/before" ] && mv -f "$W/before" "$W/before.$(date -u +%Y%m%dT%H%M%SZ)"
    say "before: the lane pass and the draws on production, $(image)"
    timeout 1200 bash "$HERE/w46-lane.sh" "$W/before/lane" >> "$W/before.out" 2>&1; say "the lane pass rc=$?"
    timeout 1500 bash "$HERE/w46-draws.sh" "$W/before" $DRAWS >> "$W/before.out" 2>&1; say "the draws rc=$?"
    say "before done: health $(health)"
    touch "$W/before.done"
    ;;
  go)
    preconditions
    [ -f "$W/w46-ready" ] || fail "the ready mark is not there (w46-go.sh makes it)"
    [ -f "$W/before.done" ] || fail "the before pass is not done"
    gated || fail "the gates have not passed on $(basename "$YML2") as it is now (sha16 $YML_SHA): run w46.sh gates"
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
    ( cd "$RUN" && env D="$D" ST="$D/second-boot.status" ON="$D/guard46.on" GL="$D/guard46.log" MARK="$D/guard46.restored" \
        PROD_IMAGE="$PROD_IMAGE" RESTORE_CMD="$RESTORE" GUARD_GRACE="$GUARD_GRACE" \
        DRIVER_CMD="pgrep -f '$D/bin2/[s]econd-boot.sh' > /dev/null" \
        setsid nohup bash "$D/bin2/trial-guard.sh" > "$D/guard46-driver.out" 2>&1 < /dev/null & )
    for i in 1 2 3 4 5; do [ -e "$D/guard46.on" ] && break; sleep 1; done
    { [ -e "$D/guard46.on" ] && pgrep -f "trial-guard.sh" > /dev/null; } || fail "the guard did not start"
    say "guard: $(tail -n 1 "$D/guard46.log" | cut -c1-200)"
    say "starting the window: $(basename "$YML2") on $IMAGE, the tree at $FORK_HEAD"
    ( cd "$RUN" && env D="$D" NEW_BASE="$BASE" NEW_IMAGE="$IMAGE" NEW_FORK="$FORK" YML2="$YML2" PROD_IMAGE="$PROD_IMAGE" NEG_YML= \
        PROBES="$PROBES" PROBE_BUDGET="$PROBE_BUDGET" BOOT_TIMEOUT="$BOOT_TIMEOUT" BASE_TRIAL="$D/bin/base-trial.sh" \
        PROD_REFS="bash $W/w46-post.sh" \
        setsid nohup bash "$D/bin2/second-boot.sh" > "$D/w46-driver.out" 2>&1 < /dev/null & )
    for i in 1 2 3 4 5 6; do pgrep -f "$D/bin2/[s]econd-boot.sh" > /dev/null && break; sleep 1; done
    pgrep -f "$D/bin2/[s]econd-boot.sh" > /dev/null || fail "the window did not start: $(tail -n 3 "$D/w46-driver.out" | cut -c1-200)"
    say "started: guard $(pgrep -fc "$D/bin2/[t]rial-guard.sh"), second-boot $(pgrep -fc "$D/bin2/[s]econd-boot.sh")"
    ;;
  *)
    echo "usage: w46.sh check|gates|before|go" >&2; exit 2 ;;
esac
