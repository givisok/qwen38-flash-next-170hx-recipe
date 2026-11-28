#!/bin/bash
# Unit tests of the decode-boundary-states patch in a throwaway container
# (same image as production, no GPU, fork tree mounted read-only). Runs INSIDE
# CT 101 and never touches the serving container.
#
# usage: run_tests.sh old|new [pytest path or -k expression ...]
#   old = the fork tree as it is in production
#   new = the two patched files overlaid (the test file is mounted in both)
set -u
ARM=${1:?old|new}
shift
SRC=/root/src/vllm-sm80
D=/root/ab-decode
# The fork tree is mounted read-only, so a mount point cannot be created
# inside it: mount a directory copy (the stand's files + the new test file)
# over the existing test directory instead of a single file.
M=(-v "$D/tests/v1/core/prefix_cache:/src/tests/v1/core/prefix_cache:ro")
if [ "$ARM" = new ]; then
  M+=(
    -v "$D/new/kv_cache_coordinator.py:/src/vllm/v1/core/kv_cache_coordinator.py:ro"
    -v "$D/new/single_type_kv_cache_manager.py:/src/vllm/v1/core/single_type_kv_cache_manager.py:ro"
  )
fi
TARGET=${*:-tests/v1/core/prefix_cache}
docker run --rm --entrypoint bash "${M[@]}" \
  -v "$SRC:/src:ro" -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -w /src \
  vllm-sm80:q38fn -c \
  "python3 -m pytest -p no:cacheprovider --noconftest $TARGET -q --no-header -rfEs" \
  > "$D/last-$ARM.log" 2>&1
grep -E "^[0-9]+ (passed|failed)|^=+ [0-9]+ " "$D/last-$ARM.log" | tail -n 1
grep -E "^(FAILED|ERROR) " "$D/last-$ARM.log" | cut -c1-200
grep -cE "^E  " "$D/last-$ARM.log" > /dev/null; tail -n 40 "$D/last-$ARM.log" | grep -E "^E  " | sort | uniq -c | sort -rn | head -n 5
