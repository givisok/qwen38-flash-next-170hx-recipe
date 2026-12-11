#!/usr/bin/env bash
# selftest.sh <clean pristine work tree at the nightly> <fork base commit>
#
# Proves the three checks of this directory go red on a change that is wrong
# in a known way, and stay quiet on the clean tree. The probe is staged in the
# work tree and removed again (git reset --hard + git clean): the tree must be
# clean before, a tree with work in it is refused.
#
#   selftest.sh /path/wt-check-<sha> <prod base sha>
set -euo pipefail

W=$(realpath "${1:?usage: selftest.sh <clean pristine work tree> <fork base commit>}")
BASE=${2:?usage: selftest.sh <clean pristine work tree> <fork base commit>}
HERE=$(cd "$(dirname "$0")" && pwd)

[ -z "$(git -C "$W" status --porcelain)" ] || { echo "REFUSED: $W is not clean"; exit 2; }
cleanup() { git -C "$W" reset -q --hard; git -C "$W" clean -fdq; }
trap cleanup EXIT

fails=0
checks=0
has() {  # has <title> <text> <needle> [<needle>...]
    local title=$1 text=$2
    shift 2
    for needle in "$@"; do
        checks=$((checks + 1))
        if ! grep -qF -- "$needle" <<<"$text"; then
            fails=$((fails + 1))
            echo "  FAIL  $title: not found: $needle"
        fi
    done
}
lacks() {  # lacks <title> <text> <needle>
    checks=$((checks + 1))
    if grep -qF -- "$3" <<<"$2"; then
        fails=$((fails + 1))
        echo "  FAIL  $1: found what must be absent: $3"
    fi
}

# ---- the premises the probe stands on ----
premise() {
    checks=$((checks + 1))
    if ! "$@" >/dev/null 2>&1; then
        fails=$((fails + 1))
        echo "  FAIL  premise: $*"
    fi
}
premise git -C "$W" cat-file -e "$BASE:vllm/envs.py"
base_envs=$(git -C "$W" show "$BASE:vllm/envs.py") || { echo "REFUSED: cannot read $BASE:vllm/envs.py"; exit 2; }
premise grep -q VLLM_LOOPBACK_IP <<<"$base_envs"
premise grep -qv VLLM_LOOPBACK_IP "$W/vllm/envs.py"
premise grep -q "^class GemmaRMSNorm" "$W/vllm/model_executor/layers/layernorm.py"
premise grep -qF "        materialized: bool = False," "$W/vllm/v1/core/block_pool.py"
premise grep -qF "    def new_step_starts(self) -> None:" "$W/vllm/v1/core/block_pool.py"
echo "premises: $checks checks, $fails failed"

# ---- the clean tree: everything quiet ----
out=$(python3 -I "$HERE/port-names-check.py" "$W" "$BASE" 2>&1) || { fails=$((fails + 1)); echo "  FAIL  names check on the clean tree: rc $?"; }
has "clean/names" "$out" "files 0; names checked 0; problems 0"
out=$(python3 -I "$HERE/port-signatures-check.py" "$W" 2>&1) || { fails=$((fails + 1)); echo "  FAIL  signature check on the clean tree: rc $?"; }
has "clean/signatures" "$out" "python files in the staged diff: 0" "suspects 0"
out=$(python3 -I "$HERE/port-changed-signatures.py" "$W" "$BASE" 2>&1) || { fails=$((fails + 1)); echo "  FAIL  changed-signatures on the clean tree: rc $?"; }
has "clean/changed" "$out" "files modified 0; signatures changed 0; definitions removed 0"

# ---- the probe ----
cat >"$W/zz_port_probe.py" <<'EOF'
"""Deliberately wrong in a known way: the checks of the port must go red."""
import os

from vllm import envs
from vllm.model_executor.layers.layernorm import GemmaRMSNorm
from vllm.v1.core.block_pool import BlockPool, no_such_name_here

X = envs.VLLM_LOOPBACK_IP
Y = os.environ.get("VLLM_LOOPBACK_IP", "0")
Z = os.environ.get("VLLM_MY_OWN_KNOB", "0")
GemmaRMSNorm()
BlockPool(1, True, 16, True, nope=1)


class Probe(GemmaRMSNorm):
    def __init__(self, a):
        super().__init__()

    def forward_native(self, x):
        return x
EOF
python3 -I - "$W/vllm/v1/core/block_pool.py" <<'EOF'
import sys
p = sys.argv[1]
s = open(p).read()
old = "        materialized: bool = False,\n"
assert s.count(old) == 1, "the probe's premise: cache_full_blocks(materialized=False)"
s = s.replace(old, "        materialized_renamed: bool = False,\n", 1)
old = (
    "    def new_step_starts(self) -> None:\n"
    '        """Mark all blocks cached in prior steps as materialized on device."""\n'
    "        self._unmaterialized_block_ids.clear()\n"
)
assert s.count(old) == 1, "the probe's premise: new_step_starts"
s = s.replace(old, "", 1)
open(p, "w").write(s)
EOF
git -C "$W" add -A

rc=0
out=$(python3 -I "$HERE/port-names-check.py" "$W" "$BASE" 2>&1) || rc=$?
checks=$((checks + 1)); [ "$rc" = 1 ] || { fails=$((fails + 1)); echo "  FAIL  names check: rc $rc, expected 1"; }
has "probe/names" "$out" "MISSING NAME    zz_port_probe.py:" "no_such_name_here in vllm.v1.core.block_pool" \
    "MISSING ENV     zz_port_probe.py:" "envs.VLLM_LOOPBACK_IP" \
    "GONE  VLLM_LOOPBACK_IP" "read by the port itself" "own   VLLM_MY_OWN_KNOB"

out=$(python3 -I "$HERE/port-signatures-check.py" "$W" 2>&1) || { fails=$((fails + 1)); echo "  FAIL  signature check: rc $?"; }
has "probe/signatures" "$out" "no such keyword: nope" "not given: hidden_size" "does not accept: residual" \
    "super().__init__(...)" "Probe.forward_native(x)" "suspects 1"
checks=$((checks + 1))
[ "$(grep -c "not given: hidden_size" <<<"$out")" = 2 ] || { fails=$((fails + 1)); echo "  FAIL  signature check: hidden_size expected twice (the call and the super() call)"; }
lacks "probe/signatures: a call that is right is not listed" "$out" "Request("

out=$(python3 -I "$HERE/port-changed-signatures.py" "$W" "$BASE" 2>&1) || { fails=$((fails + 1)); echo "  FAIL  changed-signatures: rc $?"; }
has "probe/changed" "$out" "CHANGED  vllm/v1/core/block_pool.py  BlockPool.cache_full_blocks" "materialized_renamed=False" \
    "REMOVED  vllm/v1/core/block_pool.py  BlockPool.new_step_starts" \
    "call line(s) of new_step_starts(" "signatures changed 1; definitions removed 1"

echo "SELFCHECK: $checks checks, $fails failed"
[ "$fails" = 0 ]
