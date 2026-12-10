#!/bin/bash
# dts-suites.sh - on CT 101, beside the serving stack, one container at a
# time: the CPU suites that hold what #72219 changes (spec, config, the
# fork's own tests) on the candidate tree, and the PR's own tests of
# tests/test_config.py; then the failing test ids against this morning's
# logs of the production tree (the PP-hop trial's run of 2026-12-09, the
# same image and the same suite arguments): an id that fails on the candidate
# and not on production is the verdict.
# Logs runs/nd/dts/suites/, status runs/nd/dts/suites.status; the last line
# DTS SUITES DONE ... | DTS SUITES STOPPED <why>.
set -u
D=/root/qwen38fn/runs/nd/dts
T=/root/src/vllm-jump/feat-draft-temp
J=/root/qwen38fn/runs/nd/pphop/bin/jump-test.sh
REF=/root/qwen38fn/runs/nd/pphop/jump-next/suites
REFSTAMP=20261209T050511Z
L=$D/suites; mkdir -p "$L"
STAMP=$(date -u +%Y%m%dT%H%M%SZ)
S=$D/suites.status
MEM=${MEM:-4g}
say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$S"; }
# the fork's own tests that need no GPU, as scripts/base-trial.sh lists them
FORK_CPU="tests/parser/test_parser_canaries.py tests/parser/test_tools_less_request.py tests/v1/core/prefix_cache/test_block_pool_promotion_guard.py tests/v1/core/prefix_cache/test_decode_resume_fine_hash_unit.py tests/v1/core/test_scheduler_mixed_prefill_chunk.py tests/models/qwen4_exp/test_precision.py tests/models/qwen4_exp/test_pp_hop.py tests/models/qwen4_exp/test_mtp_draft_weight_names.py tests/models/qwen4_exp/test_draft_head.py tests/models/qwen4_exp/test_marlin_moe_token_order.py tests/v1/spec_decode/test_ngram_mtp_config.py tests/models/qwen4_exp/test_ple.py"
BROKEN_RE='^(=+ )?no tests ran|Interrupted:|INTERNALERROR|ImportError while loading test module|ERROR: (file or directory )?not found'
run() {  # <suite> <pytest args...>
  local name rc
  name=$1; shift
  # shellcheck disable=SC2086
  IMG=vllm-jump-test:f8d35134 CPUS=6 TMO=3000 HF_CACHE=/root/qwen38fn/runs/jump/hf-cache \
    MODELS_DIR=/home/models MEM=$MEM bash "$J" "$T" "$L/fork-dts-$STAMP-$name.log" "$@" \
    > "$L/fork-dts-$STAMP-$name.out" 2>&1
  rc=$?
  say "suites $name rc=$rc :: $(tail -n 1 "$L/fork-dts-$STAMP-$name.log" 2>/dev/null | cut -c1-140)"
  grep -qE "$BROKEN_RE" "$L/fork-dts-$STAMP-$name.log" && say "suites $name: the log says the suite did not really run"
  sleep 3
}
rm -f "$S"
for f in "$J" "$T/vllm/config/speculative.py" "$REF/fork-$REFSTAMP-spec.log" "$REF/fork-$REFSTAMP-config.log" \
         "$REF/fork-$REFSTAMP-fork.log"; do
  [ -e "$f" ] || { echo "DTS SUITES STOPPED: missing $f" | tee "$S"; exit 1; }
done
say "DTS SUITES start: the tree $T ($(git -C "$T" log -1 --format=%h)), mem $MEM, one container at a time; PLE $(python3 /root/qwen38fn/tools/ple_resident.py 2>&1 | tail -n 1 | grep -o 'resident=[^(]*([0-9.]*%)')"
T0=$(date +%s)
run pr-config tests/test_config.py -k draft_temperature
# shellcheck disable=SC2086
run spec tests/v1/spec_decode --ignore=tests/v1/spec_decode/test_max_len.py
run config tests/compile/test_config.py tests/models/test_qwen3_5_mtp_config.py
# shellcheck disable=SC2086
run fork $FORK_CPU
say "suites run in $(( ($(date +%s) - T0) / 60 )) min; PLE $(python3 /root/qwen38fn/tools/ple_resident.py 2>&1 | tail -n 1 | grep -o 'resident=[^(]*([0-9.]*%)')"
python3 -I - "$L" "$STAMP" "$REF" "$REFSTAMP" <<'PY' | tee -a "$S"
import re, sys
from pathlib import Path
L, stamp, ref, rs = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]), sys.argv[4]
def ids(path):
    out = set()
    if path.exists():
        for line in path.read_text(errors="replace").splitlines():
            m = re.match(r"^(FAILED|ERROR) (\S+)", line)
            if m:
                out.add(m.group(2).rstrip(" -"))
    return out
def last(path):
    return path.read_text(errors="replace").splitlines()[-1][:110] if path.exists() and path.stat().st_size else "(no log)"
p = L / f"fork-dts-{stamp}-pr-config.log"
print(f"== the PR's own tests (tests/test_config.py -k draft_temperature): {last(p)}")
new_total = 0
for n in ("spec", "config", "fork"):
    a, b = ids(ref / f"fork-{rs}-{n}.log"), ids(L / f"fork-dts-{stamp}-{n}.log")
    only = sorted(b - a)
    new_total += len(only)
    print(f"== {n}\n   production tree: {last(ref / f'fork-{rs}-{n}.log')}\n   candidate      : {last(L / f'fork-dts-{stamp}-{n}.log')}")
    print(f"   failing ids only on the candidate: {len(only)}; fixed by it: {len(a - b)}")
    for i in only[:40]:
        print(f"     NEW {i}")
print(f"TOTAL failing ids only on the candidate: {new_total}")
PY
grep -qE '^[0-9]+ passed(, [0-9]+ (skipped|deselected|xfailed|xpassed))* in [0-9.]+s$' "$L/fork-dts-$STAMP-pr-config.log" \
  || say "the PR's own tests did not pass on the candidate: $(tail -n 1 "$L/fork-dts-$STAMP-pr-config.log" | cut -c1-120)"
if [ "$(grep -c '^TOTAL failing ids only on the candidate: 0$' "$S")" = 1 ] \
   && grep -qE '^[0-9]+ passed(, [0-9]+ (skipped|deselected|xfailed|xpassed))* in [0-9.]+s$' "$L/fork-dts-$STAMP-pr-config.log" \
   && ! grep -q 'did not really run' "$S"; then
  say "DTS SUITES DONE: the PR's own tests pass, no failing test id only on the candidate"
else
  say "DTS SUITES STOPPED: see the lines above"
fi
