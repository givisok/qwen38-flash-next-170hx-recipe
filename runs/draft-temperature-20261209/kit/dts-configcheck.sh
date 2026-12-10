#!/bin/bash
# dts-configcheck.sh - on CT 101: each arm's yml against the tree that will
# serve it, in the test image, CPU only, no network (the way upstream-prep.sh
# runs jump-config-check.py): the parser accepts every key, the engine config
# builds, and the speculative config resolves as the arm means it. The last
# check is a scale on the production tree, which must not resolve to a scale.
# The output is masked and filtered before it is written: a refusal may echo
# its input.
set -u
D=/root/qwen38fn/runs/nd/dts
IMG=${IMG:-vllm-jump-test:f8d35134}
CAP=${CAP:-6g}
T0=$(date +%s)
envf=$(mktemp); chmod 600 "$envf"
docker inspect -f '{{range .Config.Env}}{{println .}}{{end}}' qwen-intel 2>/dev/null \
  | grep -E '^VLLM_[A-Z0-9_]+=' | awk 'length($0) < 120' > "$envf"
check() {  # <tag> <yml> <tree>
  local tag yml tree out raw rc
  tag=$1 yml=$2 tree=$3
  out=$D/configcheck-$tag.out
  raw=$(mktemp); chmod 600 "$raw"
  timeout 900 docker run --rm --network none --memory "$CAP" --cpus 4 --env-file "$envf" \
    -v "$tree:/src:ro" -v /home/models:/models:ro -v "$yml:/extra/stack.yml:ro" \
    -v "$D/bin/dts_spec_check.py:/extra/dts_spec_check.py:ro" \
    -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e VLLM_NO_USAGE_STATS=1 \
    -e VLLM_TARGET_DEVICE=cpu -e CUDA_VISIBLE_DEVICES= \
    -e TRITON_CACHE_DIR=/tmp/triton -e VLLM_CACHE_ROOT=/tmp/vllm-cache \
    --entrypoint bash "$IMG" -c '
      set -e
      cp -a /src /work
      D=$(dirname "$(python3 -c "import vllm; print(vllm.__file__)" 2>/dev/null | tail -1)")
      (cd "$D" && find . -name "*.so") | while read -r f; do
        mkdir -p "/work/vllm/$(dirname "$f")"; cp "$D/$f" "/work/vllm/$f"
      done
      cp "$D/_version.py" /work/vllm/_version.py
      cd /work; export PYTHONPATH=/work
      python3 /extra/dts_spec_check.py /extra/stack.yml
    ' > "$raw" 2>&1 < /dev/null
  rc=$?
  sed -E 's/[0-9A-Za-z._-]{40,}/<token>/g' "$raw" \
    | grep -viE 'api[_-]?key|secret|password|bearer' | cut -c1-240 | tail -n 12 > "$out"
  rm -f "$raw"
  echo "== $tag: rc=$rc, tree $(git -C "$tree" log -1 --format=%h)"
  sed 's/^/   /' "$out"
}
check p1 "$D/stack-p1.yml" /root/src/vllm-jump/develop-next
check s05 "$D/stack-s05.yml" /root/src/vllm-jump/feat-draft-temp
check s02 "$D/stack-s02.yml" /root/src/vllm-jump/feat-draft-temp
check s05-on-prod-tree "$D/stack-s05.yml" /root/src/vllm-jump/develop-next
rm -f "$envf"
echo "config checks in $(( $(date +%s) - T0 )) s"
