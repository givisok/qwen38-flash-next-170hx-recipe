#!/bin/bash
# w62.sh check|gates|go - the window of the night of 2026-12-15 (on the user's
# «можешь делать дальше что надо ... использовать на максимум сервер т.к.
# ночью нет нагрузки»): which upstream change carries the likelihood loss
# that every new base has shown since 2026-12-10 (offer 62).
# Read first, without a GPU: the fork's increment carries the same changed
# lines on production's base and on the candidate's in 53 of 58 files; the
# three runtime files that differ are the hyperconnection's small-M arm
# (decode-sized batches), the draft head's loading and a docstring. So the
# loss is upstream's. Between the bases upstream rewrote hc_combine_norm
# (f279912524, PR #72079, 2026-12-05): the sum of squares went from tiles of
# 512 with a two-level sum to one tile per stream - another order of the
# same reduction at every position. The window boots the candidate with
# that one commit reverted (the tree of w62.env) and reads the corpora.
#   check   the preconditions, the marks and the DRY plan of second-boot.sh
#   gates   base-trial.sh's phase 0 on this window's image, tree and the very
#           yml, beside the serving stack (~2 min); the mark w62/gates.done
#           carries the yml's sha16 and the tree's commit
#   go      the word: the guard, then scripts/second-boot.sh (both detached):
#           stop, boot, the probes, restore; after the restore the whole post
#           pass (post44.sh) on the production that is back
# go needs three things: the mark w62/w62-ready (w62-go.sh makes it), the
# post pass done on the boot that serves (w46/post44.log newer than the
# container, no step failed) and the gates passed on the very yml and tree.
# Knobs: a file w62.env beside this script (KEY=VALUE lines, sourced), read
# before the defaults: FORK62 and HEAD62 (the tree and its commit), BASE62,
# IMAGE62, PROBES62 (the probes of the boot, one shell line each) - all five
# required; YML2 (default: the gated config of the 12-14 trial), GUARD_GRACE
# (1800 s from the boot's KEPT to the guard's own restore), BOOT_TIMEOUT
# (600), PROBE_BUDGET (900), POST62 (what runs on production after the
# restore; the default is the whole post pass; `true` when another window
# follows at once).
# Modelled on w49.sh (runs/pyspy-window-20261211/), which ran live on
# 2026-12-11: the same guard (bin2/trial-guard.sh, the fixed one), the same
# scripts/second-boot.sh (bin2), the same gates. For the mock test
# (tests/w62-mock-test.sh) also RUN, D, J.
set -u
RUN=${RUN:-/root/qwen38fn}
D=${D:-$RUN/runs/nd/trial-44d1-20261214}
J=${J:-$RUN/runs/jump-next}
W=$D/w62
HERE=$(dirname "$(readlink -f "$0")")
# w62.env beside this script (KEY=VALUE lines): the knobs of the window at
# hand - FORK62, HEAD62, BASE62, IMAGE62, PROBES62, and any of the optional
# ones. Read BEFORE the defaults below are resolved. Never written by a
# script: made by hand before the word, printed by check.
[ -f "$HERE/w62.env" ] && . "$HERE/w62.env"
FORK=${FORK62:?set FORK62 to the tree of this window}
FORK_HEAD=${HEAD62:?set HEAD62 to the commit of that tree (short, 10 characters)}
BASE=${BASE62:?set BASE62 to the base commit of the image}
IMAGE=${IMAGE62:?set IMAGE62 to the image of the candidate}
PROBES62=${PROBES62:?set PROBES62 to the probes of the boot (one shell line each)}
PROD_IMAGE=vllm-jump-test:f8d35134
YML2=${YML2:-$RUN/configs/jump-1m-fp8-ssmbf16-mtp4-ngram-a1-rnull-idx.yml}
RESTORE="bash runs/jump-next/scripts/switch-to.sh run-qwen38fn-jump.sh runs/nd/dts/run-qwen38fn-jump.a1-back.sh"
GUARD_GRACE=${GUARD_GRACE:-1800}
BOOT_TIMEOUT=${BOOT_TIMEOUT:-600}
PROBE_BUDGET=${PROBE_BUDGET:-900}
mkdir -p "$W"
LOG=$W/w62.log
say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }
fail() { say "ABORT: $*"; exit 1; }
health() { curl -s -m 10 -o /dev/null -w '%{http_code}' http://127.0.0.1:8080/health; }
image() { docker inspect -f '{{.Config.Image}}' qwen-intel 2>/dev/null; }
busy() {  # the drivers and watchers that must not run beside this one
  pgrep -f "base-trial\.sh|base-arm\.sh|ab_run\.sh|switch-to\.sh|deep-logprob|deep_logprob|jump-deepcheck|trial-guard\.sh|trial-window\.sh|second-boot\.sh|prod-refs\.sh|w46-lane\.sh|w46-draws\.sh|w46-post\.sh|post44\.sh|postwait|bi_probe|corpusd\.py|probes44|kept44|deadline44|guard44|trial44|upstream-prep\.sh" \
    | while read -r p; do [ "$p" != "$$" ] && [ "$p" != "${PPID:-0}" ] && echo "$p"; done | /usr/bin/grep -c .
}
preconditions() {
  [ -f "$D/bin2/second-boot.sh" ] && [ "$(sha256sum "$D/bin2/second-boot.sh" | cut -c1-16)" = c6ac8f24ef3e0839 ] || fail "bin2/second-boot.sh is not the copy that ran on 2026-12-11 (sha16 c6ac8f24ef3e0839)"
  [ -f "$D/bin2/trial-guard.sh" ] && [ "$(sha256sum "$D/bin2/trial-guard.sh" | cut -c1-16)" = 4c1682a87b01f5ae ] || fail "bin2/trial-guard.sh is not the fixed guard (sha16 4c1682a87b01f5ae)"
  [ -x "$D/bin/base-trial.sh" ] || fail "bin has no base-trial.sh"
  [ -f "$D/bin2/prod-refs.sh" ] || fail "bin2 has no prod-refs.sh"
  for f in jump-config-check.py jump-modelcheck.py deep-logprob.sh; do [ -f "$D/bin/$f" ] || fail "bin has no $f"; done
  [ -x "$RUN/run-qwen38fn-jump.sh" ] || fail "the launcher is missing"
  [ -x "$J/scripts/switch-to.sh" ] || fail "the switch is missing"
  [ -x "$RUN/runs/nd/dts/run-qwen38fn-jump.a1-back.sh" ] || fail "the a1 launcher of the restore command is missing"
  [ -s "$RUN/tools/corpora/corpus-code.txt" ] || fail "the code corpus is missing"
  [ "$(health)" = 200 ] || fail "nothing serves"
  [ "$(image)" = "$PROD_IMAGE" ] || fail "the serving container is on $(image), not on $PROD_IMAGE"
  [ "$(docker ps -q | wc -l)" = 1 ] || fail "another container runs: $(docker ps --format '{{.Names}}' | tr '\n' ' ')"
  [ "$(busy)" = 0 ] || fail "$(busy) drivers or watchers run"
  [ -z "$(git -C "$FORK" status --porcelain)" ] || fail "the tree is dirty"
  [ "$(git -C "$FORK" rev-parse --short=10 HEAD)" = "$FORK_HEAD" ] || fail "the tree is at $(git -C "$FORK" rev-parse --short=10 HEAD), not at $FORK_HEAD"
  docker image inspect "$IMAGE" > /dev/null 2>&1 || fail "the image $IMAGE is missing"
  [ -f "$YML2" ] || fail "the config $YML2 is missing"
  YML_SHA=$(sha256sum "$YML2" | cut -c1-16)
  [ "$(iptables -t nat -S DOCKER 2>/dev/null | /usr/bin/grep -c .)" -ge 1 ] || fail "the nat DOCKER chain is gone: docker publishes no port after a restart"
  [ -s "$D/baseline.tag" ] || fail "baseline.tag is missing"
}
# The mark carries the yml's sha16 AND the tree's commit: a mark made for
# another tree must not open.
gated() { [ "$(cat "$W/gates.done" 2>/dev/null)" = "$YML_SHA $FORK_HEAD" ]; }
posted() {  # the post pass ran on the boot that serves: its log is not older than the container and its LAST line is a "post done" with no step failed (a pass still running ends with another line)
  local s
  s=$(date -d "$(docker inspect -f '{{.State.StartedAt}}' qwen-intel 2>/dev/null)" +%s 2>/dev/null) || return 1
  [ -n "$s" ] && [ "$(stat -c %Y "$D/w46/post44.log" 2>/dev/null || echo 0)" -ge "$s" ] || return 1
  tail -n 1 "$D/w46/post44.log" 2>/dev/null | /usr/bin/grep -qE 'post done: health 200; steps failed or not run: 0;'
}
gates() {  # base-trial.sh's phase 0, on this window's image, tree and the very yml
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
  local f
  for f in guard62.on guard62.restored guard62.log second-boot.status second-boot.log; do
    [ -e "$D/$f" ] && mv -f "$D/$f" "$D/$f.$(date -u +%Y%m%dT%H%M%SZ).prev"
  done
  return 0
}
case "${1:-}" in
  check)
    preconditions
    say "check: the preconditions hold; PLE $(timeout 30 python3 /root/qwen38fn/tools/ple_lock.py 2>/dev/null | /usr/bin/grep -oE 'table resident [0-9.]+/[0-9.]+ GiB \([0-9.]+%\)' | head -n 1); free $(free -g | awk 'NR == 2 {print $7 " GiB available"}')"
    say "the config: $(basename "$YML2"), sha16 $YML_SHA; the tree $FORK at $FORK_HEAD on $(git -C "$FORK" branch --show-current), parent $(git -C "$FORK" rev-parse --short=10 HEAD~1); the image $IMAGE"
    say "the gates: $(gated && echo "passed on this very file and tree (mark: $(cat "$W/gates.done"))" || echo "NOT passed on this file and tree (mark: $(cat "$W/gates.done" 2>/dev/null || echo none)) - run: w62.sh gates")"
    say "the post pass on the boot that serves: $(posted && echo done || echo NOT done)"
    [ -f "$HERE/w62.env" ] && say "w62.env: $(grep -vE '^\s*(#|$)' "$HERE/w62.env" | grep -viE 'api[_-]?key|secret|password|bearer' | cut -c1-220 | tr '\n' ';')"
    say "plan: go = the guard (grace $GUARD_GRACE s) + second-boot.sh: stop, $(basename "$YML2") on $IMAGE, the tree $FORK_HEAD at $FORK, then the probes:"
    echo "$PROBES62" | while read -r l; do say "  $l"; done
    archive
    say "the DRY plan of second-boot.sh:"
    ( cd "$RUN" && env D="$D" NEW_BASE="$BASE" NEW_IMAGE="$IMAGE" NEW_FORK="$FORK" YML2="$YML2" PROD_IMAGE="$PROD_IMAGE" NEG_YML= \
        PROBES="$PROBES62" PROBE_BUDGET="$PROBE_BUDGET" BOOT_TIMEOUT="$BOOT_TIMEOUT" BASE_TRIAL="$D/bin/base-trial.sh" \
        PROD_REFS="${POST62-bash $D/post44.sh}" DRY=1 bash "$D/bin2/second-boot.sh" ) 2>&1 | cut -c1-220
    ;;
  gates)
    preconditions
    gates
    ;;
  go)
    preconditions
    [ -f "$W/w62-ready" ] || fail "the ready mark is not there (w62-go.sh makes it)"
    posted || fail "the post pass is not done on the boot that serves (w46/post44.log)"
    gated || fail "the gates have not passed on $(basename "$YML2") as it is now (sha16 $YML_SHA): run w62.sh gates"
    [ -f "$D/post44.sh" ] || fail "the post pass is missing: $D/post44.sh"
    t0=$(date +%s)
    while :; do  # no request of a user is cut by the stop: wait for an idle server, two minutes at most
      n=$(curl -s -m 10 http://127.0.0.1:8080/metrics 2>/dev/null | /usr/bin/grep -E '^vllm:num_requests_running\{' | awk '{s += $NF} END {print s + 0}')
      [ "$n" = 0 ] || [ $(( $(date +%s) - t0 )) -ge 120 ] && break
      say "$n request(s) running: waiting"; sleep 10
    done
    say "go: the requests running now $n"
    archive
    say "starting the guard of the window (grace $GUARD_GRACE s)"
    ( cd "$RUN" && env D="$D" ST="$D/second-boot.status" ON="$D/guard62.on" GL="$D/guard62.log" MARK="$D/guard62.restored" \
        PROD_IMAGE="$PROD_IMAGE" RESTORE_CMD="$RESTORE" GUARD_GRACE="$GUARD_GRACE" \
        DRIVER_CMD="pgrep -f '$D/bin2/[s]econd-boot.sh' > /dev/null" \
        setsid nohup bash "$D/bin2/trial-guard.sh" > "$D/guard62-driver.out" 2>&1 < /dev/null & )
    for i in 1 2 3 4 5; do [ -e "$D/guard62.on" ] && break; sleep 1; done
    { [ -e "$D/guard62.on" ] && pgrep -f "trial-guard.sh" > /dev/null; } || fail "the guard did not start"
    say "guard: $(tail -n 1 "$D/guard62.log" | cut -c1-200)"
    say "starting the window: $(basename "$YML2") on $IMAGE, the tree at $FORK_HEAD"
    ( cd "$RUN" && env D="$D" NEW_BASE="$BASE" NEW_IMAGE="$IMAGE" NEW_FORK="$FORK" YML2="$YML2" PROD_IMAGE="$PROD_IMAGE" NEG_YML= \
        PROBES="$PROBES62" PROBE_BUDGET="$PROBE_BUDGET" BOOT_TIMEOUT="$BOOT_TIMEOUT" BASE_TRIAL="$D/bin/base-trial.sh" \
        PROD_REFS="${POST62-bash $D/post44.sh}" \
        setsid nohup bash "$D/bin2/second-boot.sh" > "$D/w62-driver.out" 2>&1 < /dev/null & )
    for i in 1 2 3 4 5 6; do pgrep -f "$D/bin2/[s]econd-boot.sh" > /dev/null && break; sleep 1; done
    pgrep -f "$D/bin2/[s]econd-boot.sh" > /dev/null || fail "the window did not start: $(tail -n 3 "$D/w62-driver.out" | cut -c1-200)"
    say "started: guard $(pgrep -fc "$D/bin2/[t]rial-guard.sh"), second-boot $(pgrep -fc "$D/bin2/[s]econd-boot.sh")"
    ;;
  *)
    echo "usage: w62.sh check|gates|go" >&2; exit 2 ;;
esac
