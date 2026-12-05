#!/bin/bash
# tree-suites.sh <tag> <tree A> <tree B> - the parser suite and the fork's own
# CPU tests on two fork trees, side by side in CPU containers (they run beside
# the serving server; nothing is stopped), and the failing test ids compared:
# tree B must not fail anything that tree A does not fail. Used before a parser
# change goes anywhere near production (2026-12-05, the {"<tool>": {...}}
# rule: A = the production tree, B = the feature branch).
#   inside CT 101, detached:
#     pct exec 101 -- bash -c 'setsid nohup bash /root/qwen38fn/runs/jump-next/scripts/tree-suites.sh <tag> <A> <B> >/dev/null 2>&1 </dev/null &'
# Logs: runs/jump-next/suites/<tag>-{a,b}-{parser,fork}.log (jump-test.sh's
# whole output), the summary and the comparison in <tag>-compare.txt; the
# status file <tag>.status ends with "over".
# env: IMG (default vllm-jump-test:f8d35134), CPUS per container (default 6),
#      TMO seconds per suite (default 2400)
set -u
TAG=${1:?tag}
A=$(realpath "${2:?tree A}") || exit 2
B=$(realpath "${3:?tree B}") || exit 2
RUN=/root/qwen38fn
S=$(dirname "$(readlink -f "$0")")
L=$RUN/runs/jump-next/suites
mkdir -p "$L"
ST=$L/$TAG.status
FORK_CPU="tests/parser/test_parser_canaries.py tests/parser/test_tools_less_request.py tests/v1/core/prefix_cache/test_block_pool_promotion_guard.py tests/v1/core/prefix_cache/test_decode_resume_fine_hash_unit.py tests/v1/core/test_scheduler_mixed_prefill_chunk.py tests/models/qwen4_exp/test_precision.py tests/models/qwen4_exp/test_pp_hop.py tests/models/qwen4_exp/test_mtp_draft_weight_names.py tests/models/qwen4_exp/test_draft_head.py tests/models/qwen4_exp/test_marlin_moe_token_order.py tests/v1/spec_decode/test_ngram_mtp_config.py tests/models/qwen4_exp/test_ple.py"

one() {  # $1 = side, $2 = tree, $3 = suite, rest = pytest targets
  local side=$1 tree=$2 name=$3; shift 3
  # shellcheck disable=SC2086
  IMG=${IMG:-vllm-jump-test:f8d35134} CPUS=${CPUS:-6} TMO=${TMO:-2400} \
    HF_CACHE=$RUN/runs/jump/hf-cache MODELS_DIR=/home/models FAILS=80 \
    bash "$S/jump-test.sh" "$tree" "$L/$TAG-$side-$name.log" "$@" \
    > "$L/$TAG-$side-$name.out" 2>&1
  echo "$side $name rc=$? :: $(tail -n 1 "$L/$TAG-$side-$name.log" | cut -c1-120)" >> "$ST"
}

echo "tree-suites $TAG: A = $A, B = $B, $(date -u +%FT%TZ)" > "$ST"
( one a "$A" parser tests/parser --ignore=tests/parser/mistral ) &
( one a "$A" fork $FORK_CPU ) &
( one b "$B" parser tests/parser --ignore=tests/parser/mistral ) &
( one b "$B" fork $FORK_CPU ) &
wait

python3 - "$L" "$TAG" <<'PY' > "$L/$TAG-compare.txt" 2>&1
import re, sys
from pathlib import Path

L, tag = Path(sys.argv[1]), sys.argv[2]


def ids(side, name):
    failed = set()
    path = L / f"{tag}-{side}-{name}.log"
    if path.exists():
        for line in path.read_text(errors="replace").splitlines():
            m = re.match(r"^(FAILED|ERROR) (\S+)", line)
            if m:
                failed.add(m.group(2).rstrip(" -"))
    return failed


def last(side, name):
    path = L / f"{tag}-{side}-{name}.log"
    if path.exists() and path.stat().st_size:
        return path.read_text(errors="replace").splitlines()[-1][:120]
    return "(no log)"


total = 0
for name in ("parser", "fork"):
    a, b = ids("a", name), ids("b", name)
    new = sorted(b - a)
    total += len(new)
    print(f"== {name}\n   A: {last('a', name)}\n   B: {last('b', name)}")
    print(f"   failing ids only on B: {len(new)}; only on A: {len(a - b)}")
    for i in new[:40]:
        print(f"     NEW {i}")
print(f"TOTAL failing ids only on B: {total}")
PY

sed 's/^/  /' "$L/$TAG-compare.txt" >> "$ST"
echo "over $(date -u +%FT%TZ)" >> "$ST"
cat "$ST"
