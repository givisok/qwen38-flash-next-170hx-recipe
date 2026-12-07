#!/bin/bash
# qsa_warmcheck.sh <tree> [gpu] - warm the QSA split-K kernel the way the
# boot does, for each Q dtype the layer can have (FP8-e4m3, BF16, the
# cache's own), from a fork tree, in the test image beside the serving
# container - through tree_run.sh, so the tree is what gets imported. The
# answer is one line per dtype and WARMCHECK OK | FAIL: a tree that cannot
# boot with one value of VLLM_QWEN4_QSA_FP8_Q fails here in half a minute
# instead of in a switch (2026-12-07 01:09 MSK: the rig down 18 min 41 s,
# runs/qsa-bf16-q-sm80-20261206.txt section 6). A tree without the switch
# is warmed once, as its own boot does. Lives beside tree_run.sh.
# CACHE = fp8 (default: the raw e4m3 bytes of kv-cache-dtype fp8_e4m3) | bf16
# (kv-cache-dtype auto): the cache the kernel is warmed with.
# Not while a measurement runs: it takes GPU time on the given GPU.
# MODELS = the model dir (default /home/models/qwen38fn-awq-g32), only its
# config.json is read; X = the directory bound at /extra (default
# /root/qwen38fn/runs/nd/qsa-warmcheck); LOGDIR as in tree_run.sh.
# On CT 101.
set -u
TREE=${1:?fork tree}; GPU=${2:-1}; CACHE=${CACHE:-fp8}
S=$(dirname "$(readlink -f "$0")")
X=${X:-/root/qwen38fn/runs/nd/qsa-warmcheck}; mkdir -p "$X"
cp "$S/qsa_warmcheck.py" "$X/"
cp "${MODELS:-/home/models/qwen38fn-awq-g32}/config.json" "$X/"
TAG="qsa-warmcheck-$(git -C "$TREE" log -1 --format=%h)-$CACHE"
LOGDIR=${LOGDIR:-/root/qwen38fn/runs/nd/logs} EXTRA="$X" \
  bash "$S/tree_run.sh" "$TAG" "$TREE" "$GPU" "python3 /extra/qsa_warmcheck.py --cache $CACHE"
rc=$?
echo "tree $TREE ($TAG):"
grep -E "^qsa module|^capability|^knob|^q_dtype|^WARMCHECK" \
  "${LOGDIR:-/root/qwen38fn/runs/nd/logs}/$TAG.log" | cut -c1-400
exit $rc
