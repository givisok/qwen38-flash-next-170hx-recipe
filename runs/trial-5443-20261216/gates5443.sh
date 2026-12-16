#!/bin/bash
# gates5443.sh - the pre-flight of the trial of 2026-12-17 beside the serving
# production: phase 0 of base-trial.sh - the config gate
# (scripts/jump-config-check.py, 4g) and the model gate
# (scripts/jump-modelcheck.py, 6g) - on this trial's image, tree and the very
# gated config, on GPU 1, one container at a time. It is the gates() of the
# window kit of 2026-12-15 (runs/diag-65-20261215/w62.sh), the same lines
# with this trial's names (one text: what does not start). Read here first,
# so that a gate that does not pass is known by day, not at night after the
# stop. The trial's driver runs its own phase 0 again before it stops
# anything: the mark made here opens nothing (gates5443/gates.done = the
# config's sha16 and the tree's commit). The tree is read-only here; nothing
# is stopped or switched. One memory-heavy container at a time: it refuses
# beside any other container, driver or watcher.
# Knobs for the mock test (tests/gates5443-mock-test.sh): RUN, D, W, FORK,
# FORK_HEAD, IMAGE, YML2, SELF_GPU, MODELS_DIR.
set -u
RUN=${RUN:-/root/qwen38fn}
D=${D:-$RUN/runs/nd/trial-44d1-20261214}            # the kit's bin/: the two gate scripts, as it ran
W=${W:-$RUN/runs/nd/trial-5443-20261216/gates5443}   # the marks of this pre-flight
FORK=${FORK:-/root/src/vllm-jump/watch-20261215-fork}
FORK_HEAD=${FORK_HEAD:-29319c7f57}
IMAGE=${IMAGE:-vllm-jump-test:5443de9e}
YML2=${YML2:-$RUN/configs/jump-1m-fp8-ssmbf16-mtp4-ngram-a1-rnull-idx.yml}
mkdir -p "$W"
LOG=$W/gates5443.log
say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }
fail() { say "ABORT: $*"; exit 1; }
health() { curl -s -m 10 -o /dev/null -w '%{http_code}' http://127.0.0.1:8080/health; }
image() { docker inspect -f '{{.Config.Image}}' qwen-intel 2>/dev/null; }
preconditions() {
  local n
  for f in jump-config-check.py jump-modelcheck.py; do [ -f "$D/bin/$f" ] || fail "bin has no $f"; done
  [ "$(health)" = 200 ] || fail "nothing serves"
  [ "$(image)" = vllm-jump-test:f8d35134 ] || fail "the serving container is on $(image), not on production's image"
  [ "$(docker ps -q | wc -l)" = 1 ] || fail "another container runs: one memory-heavy container at a time"
  n=$(pgrep -fc "base-trial\.sh|base-arm\.sh|ab_run\.sh|switch-to\.sh|deep-logprob|deep_logprob|jump-deepcheck|trial-guard\.sh|trial-window\.sh|second-boot\.sh|prod-refs\.sh|w46-lane\.sh|w46-draws\.sh|post44\.sh|postwait|bi_probe|probes44|kept44|deadline44|guard44|trial44|upstream-prep\.sh|sd_bench|bench_hold" || true)
  [ "$n" = 0 ] || fail "$n driver(s) or watcher(s) of a trial, a window or the watch run"
  [ -z "$(git -C "$FORK" status --porcelain)" ] || fail "the tree is dirty"
  [ "$(git -C "$FORK" rev-parse --short=10 HEAD)" = "$FORK_HEAD" ] || fail "the tree is at $(git -C "$FORK" rev-parse --short=10 HEAD), not at $FORK_HEAD"
  docker image inspect "$IMAGE" > /dev/null 2>&1 || fail "the image $IMAGE is missing"
  [ -f "$YML2" ] || fail "the config $YML2 is missing"
  YML_SHA=$(sha256sum "$YML2" | cut -c1-16)
}
gates() {  # base-trial.sh's phase 0, on this trial's image, tree and the very yml (w62.sh's gates(), the same lines)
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
    fail "gates: config rc=$a, model rc=$b - not passed, the trial must not start tonight on this yml"
  fi
}
preconditions
gates
