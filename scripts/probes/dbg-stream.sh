#!/bin/bash
# dbg-stream.sh <tree> <chunks.json> [mode] - the serving parser chain
# (ParserManager: the reasoning pass + the tool pass) run on the text chunks a
# streamed request brought, inside the test image, CPU only, beside the
# serving server. Capture the chunks with ptrace2.sh first. Mode:
#   replay        (default) the captured runs, the arguments of each printed
#                 against the forced body
#   "replay cross"  the captured chunk boundaries applied to the other bodies
#   trace         replay + every converter, flush and tool-end call of the
#                 engine
#   matrix        the built-in bodies token by token and in 7-char pieces
#   splits        every cut of the token sequence into single tokens and one
#                 tail chunk of 2..k tokens
#   tokens        the last tokens of the built-in bodies
#   body          one model output, env BODY (the whole output), token by token
#   bench         host cost of the chain per delta on four built-in bodies (run it
#                 on the tree before a parser change and on the one after)
#   corpus        the model's own raw continuations (a hermes-raw-<tag>.json
#                 of hermes-lp.sh as the second argument) through the chain three
#                 ways: every body that is not the same complete call each
#                 way is printed, then the counts by shape
# env STOCK=1 runs the image's stock vLLM instead of the tree.
# env TRACE=1 prints the engine's converter calls in a replay.
# The tree is copied to a writable layer and imported through
# PYTHONPATH=/work: a script outside the tree would import dist-packages, the
# image's stock package.
set -u
TREE=$(realpath "${1:?tree}") || exit 2
CHUNKS=$(realpath "${2:?chunks.json}") || exit 2
MODE=${3:-replay}
timeout 900 docker run --rm --network none --cpus 4 \
  -v "$TREE:/src:ro" -v "$(dirname "$(readlink -f "$0")")/dbg-stream.py:/dbg.py:ro" \
  -v "$CHUNKS:/chunks.json:ro" -v /home/models:/models:ro \
  -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e VLLM_NO_USAGE_STATS=1 \
  -e VLLM_TARGET_DEVICE=cpu -e CUDA_VISIBLE_DEVICES= -e PYTHONPATH=/work \
  -e MODE="$MODE" -e TRACE=${TRACE:-0} -e STOCK=${STOCK:-0} -e BODY="${BODY:-}" \
  -e TRITON_CACHE_DIR=/tmp/triton -e VLLM_CACHE_ROOT=/tmp/vllm-cache \
  --entrypoint bash "vllm-jump-test:${IMGTAG:-f8d35134}" -c '
    set -e
    cp -a /src /work
    D=$(dirname "$(PYTHONPATH= python3 -c "import vllm; print(vllm.__file__)" 2>/dev/null | tail -1)")
    (cd "$D" && find . -name "*.so") | while read -r f; do
      mkdir -p "/work/vllm/$(dirname "$f")"; cp "$D/$f" "/work/vllm/$f"
    done
    cp "$D/_version.py" /work/vllm/_version.py
    if [ "${STOCK:-0}" = 1 ]; then unset PYTHONPATH; fi
    cd /work
    # $MODE unquoted: "replay cross" is two arguments
    # shellcheck disable=SC2086
    python3 /dbg.py $MODE 2>&1 | grep -vE "^WARNING|^\s*$|cpp_extension" | cut -c1-240
'
