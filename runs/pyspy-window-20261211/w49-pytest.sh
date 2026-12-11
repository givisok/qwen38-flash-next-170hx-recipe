#!/bin/bash
# w49-pytest.sh - the tests of the PP sampled-token ring on the candidate's
# tree and on the fix tree, each in its own side container beside production
# (one at a time, CPU only, the image's package with the tree's files over it):
#   1. upstream's tests on the candidate's tree           - all pass there
#   2. the patched tests on the candidate's tree          - the three cases
#      that now assert the posting at once FAIL without the fix
#   3. the patched tests on the fix tree                   - all pass
# The gate of each run is pytest's own last line (README, scripts/jump-test.sh).
# (tests/v1/worker/cpu/test_cpu_pp_utils.py is the CPU runner's own handler, a
# module of its own: not touched.)
# Run it after the before pass: the containers take CPU from the lanes.
set -u
IMG=${IMG:-vllm-jump-test:a7969e71}
C=/root/src/vllm-jump/trial-a796-69899
X=/root/src/vllm-jump/fix49-post-at-once
bad=0
run() {  # $1 = label, $2 = the tree with vllm/, $3 = the test file on the host, $4 = what pytest's last line must say (an extended regex)
  local rc out
  echo "=== $1"
  out=$(timeout --foreground 600 docker run --rm --network none --memory 8g --cpus 6 \
    -v "$2:/src:ro" -v "$3:/thetest/test_pp_utils.py:ro" \
    -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e VLLM_NO_USAGE_STATS=1 \
    -e TRITON_CACHE_DIR=/tmp/triton -e VLLM_CACHE_ROOT=/tmp/vllm-cache \
    --entrypoint bash "$IMG" -c '
      P=$(python3 -c "import importlib.util as u; print(u.find_spec(\"vllm\").origin)")
      D=$(dirname "$P"); mkdir -p /work && cp -a "$D" /work/
      tar -C /src/vllm --exclude=.git -cf - . | tar -C /work/vllm -xf -
      cd /work; export PYTHONPATH=/work
      python3 -m pytest --noconftest -p no:cacheprovider -q -W ignore /thetest/test_pp_utils.py 2>&1 | tail -n 14
    ' 2>&1)
  rc=$?
  echo "$out" | cut -c1-170
  last=$(echo "$out" | /usr/bin/grep -E '^[0-9]+ (passed|failed)|^[0-9]+ failed, [0-9]+ passed|^[0-9]+ passed, [0-9]+ failed' | tail -n 1 | sed -E 's/ in [0-9.]+s$//')
  # the gate is pytest's own last line: a run that collected nothing or died says no such line
  if [ "$rc" = 0 ] && [ -n "$last" ] && echo "$last" | /usr/bin/grep -qE "$4"; then echo "   as wanted: $last"; else echo "   NOT as wanted: rc=$rc, last line '$last' (wanted /$4/)"; bad=$((bad + 1)); fi
}
run "1 upstream's tests on the candidate's tree" "$C" "$C/tests/v1/worker/test_pp_utils.py" '^[0-9]+ passed$'
run "2 the patched tests on the candidate's tree (without the fix)" "$C" "$X/tests/v1/worker/test_pp_utils.py" '^3 failed, [0-9]+ passed$'
run "3 the patched tests on the fix tree" "$X" "$X/tests/v1/worker/test_pp_utils.py" '^[0-9]+ passed$'
echo "w49-pytest: $([ "$bad" = 0 ] && echo all three as wanted || echo "$bad NOT as wanted")"
[ "$bad" = 0 ]
