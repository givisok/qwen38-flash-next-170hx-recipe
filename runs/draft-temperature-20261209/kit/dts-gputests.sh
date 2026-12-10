#!/bin/bash
# dts-gputests.sh - on CT 101, on GPU 1 beside the serving container, one
# container at a time: the test files of #72219 that run their kernels (the
# rejection sampler's, the DFlash input preparation's), on the production
# tree and on the candidate tree, in the test image on the CUDA platform
# (hc-gputest.sh). The failing test ids are compared, never the counts.
# Status runs/nd/dts/gputests.status; the last line DTS GPUTESTS DONE ... |
# DTS GPUTESTS STOPPED <why>.
set -u
D=/root/qwen38fn/runs/nd/dts
G=$D/bin/hc-gputest.sh
P=/root/src/vllm-jump/develop-next
T=/root/src/vllm-jump/feat-draft-temp
L=/root/qwen38fn/runs/nd/logs; mkdir -p "$L"
S=$D/gputests.status
say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$S"; }
TESTS="tests/v1/spec_decode/test_rejection_sampler_utils.py tests/v1/spec_decode/test_dflash_prepare_inputs.py"
rm -f "$S"
[ -f "$G" ] || { echo "DTS GPUTESTS STOPPED: missing $G" | tee "$S"; exit 1; }
say "DTS GPUTESTS start: GPU ${HB_GPU:-1}, image vllm-jump-test:f8d35134, one container at a time; PLE $(python3 /root/qwen38fn/tools/ple_resident.py 2>&1 | tail -n 1 | grep -o 'resident=[^(]*([0-9.]*%)')"
for t in $TESTS; do
  n=$(basename "$t" .py)
  for side in prod cand; do
    tree=$P
    [ "$side" = cand ] && tree=$T
    bash "$G" "$tree" "dts-$side-$n" "$t" > "$D/gputest-$side-$n.out" 2>&1
    say "$side $n: $(grep -E '^cuda |passed|failed|no tests ran' "$L/dts-$side-$n.log" 2>/dev/null | tail -n 2 | tr '\n' '|' | cut -c1-280)"
    sleep 3
  done
done
say "PLE after the GPU tests $(python3 /root/qwen38fn/tools/ple_resident.py 2>&1 | tail -n 1 | grep -o 'resident=[^(]*([0-9.]*%)')"
python3 -I - "$L" <<'PY' | tee -a "$S"
import re, sys
from pathlib import Path
L = Path(sys.argv[1])
def ids(path):
    out = set()
    if path.exists():
        for line in path.read_text(errors="replace").splitlines():
            m = re.match(r"^(FAILED|ERROR) (\S+)", line)
            if m:
                out.add(m.group(2).rstrip(" -"))
    return out
def ran(path):
    return path.exists() and bool(re.search(r"[0-9]+ (passed|failed|skipped).* in [0-9.]+s", path.read_text(errors="replace")))
total, broken = 0, 0
for n in ("test_rejection_sampler_utils", "test_dflash_prepare_inputs"):
    a, b = L / f"dts-prod-{n}.log", L / f"dts-cand-{n}.log"
    if not (ran(a) and ran(b)):
        broken += 1
        print(f"== {n}: a log does not end in pytest's summary line (prod {ran(a)}, candidate {ran(b)})")
        continue
    x, y = ids(a), ids(b)
    only = sorted(y - x)
    total += len(only)
    print(f"== {n}: failing ids on production {len(x)}, on the candidate {len(y)}; only on the candidate {len(only)}; fixed by it {len(x - y)}")
    for i in only[:30]:
        print(f"     NEW {i}")
print(f"TOTAL failing ids only on the candidate: {total}; logs without a summary line: {broken}")
PY
if [ "$(grep -c '^TOTAL failing ids only on the candidate: 0; logs without a summary line: 0$' "$S")" = 1 ]; then
  say "DTS GPUTESTS DONE: no failing test id only on the candidate"
else
  say "DTS GPUTESTS STOPPED: see the lines above"
fi
