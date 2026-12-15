#!/usr/bin/env python3
"""chunk_plan_rule.py - how the scheduler cuts a lone request's prompt into
prefill steps on the qwen38fn stack (base f8d35134), and which of those steps
the canonical token order of the Marlin MoE used to skip.

  chunk_plan_rule.py <prompt tokens ...>      the plan of each prompt length
  chunk_plan_rule.py --share <from> <to>      how many lengths of a range
                                              passed the old guard
  chunk_plan_rule.py --check <lp_map.py output files ...>
                                              the prediction against what
                                              a probe measured (the files
                                              must be from a stack WITHOUT
                                              the fix of 2026-12-06)

The plan (_mamba_block_aligned_split): cp = the last position a Mamba
checkpoint covers, 16 * ((n - 1) // 16); when cp is a multiple of 64 the final
step is the whole prompt and writes the checkpoint itself; otherwise the
prompt stops at the last 1,728 boundary and at cp, and the remaining 1-16
tokens run in a second step that is replayed from a CUDA graph. A step takes
at most 8,192 tokens, cut back to a multiple of 1,728 unless it ends at one
of the two stops.

The old guard of canonical_token_order (2026-11-30 to 2026-12-05): the order
was made only when the buffer of sorted ids had a length that is a multiple
of the block size. The buffer is num_tokens * topk + num_experts * (block -
1), min(numel * block, that) while numel < num_experts; with 512 experts and
top-10 that is a multiple of the block when M % 4 == 0 (block 8), M % 8 == 0
(16), M % 16 == 0 (32), M % 24 == 8 (48), M % 32 == 0 (64). A step that
skipped the order kept the atomic arrival order, and its logprobs differed
from run to run (runs/marlin-canonical-all-lengths-20261206.txt)."""
import re
import sys

KV, MAXT, TOPK, E = 1728, 8192, 10, 512


def plan(n):
    """The eager steps of a prompt of n tokens; the graph step as a tuple."""
    cp = 16 * ((n - 1) // 16)
    internal = cp % 64 == 0
    lcp = 0 if internal else KV * ((n - 1) // KV)
    out, pos = [], 0
    while pos < cp:
        cap = min(pos + MAXT, cp)
        if pos < lcp:
            cap = min(cap, lcp)
        if cap >= cp:
            end = n if internal else cp
        else:
            end = cap // KV * KV
        out.append(end - pos)
        pos = end
    if n > cp and not internal:
        # The one-step plan (internal) covered the whole prompt above; only a
        # prompt that stopped at cp has a tail.
        out.append(("graph", n - cp))
    return out


def block(m):
    """The block size the Marlin MoE takes for m tokens (fused_marlin_moe)."""
    for b in (8, 16, 32, 48, 64):
        if m * TOPK / E / b < 0.9:
            return b
    return 64


def old_guard(m):
    """(the buffer is a multiple of the block, the block) for m tokens."""
    b = block(m)
    numel = m * TOPK
    length = numel + E * (b - 1)
    if numel < E:
        length = min(numel * b, length)
    return length % b == 0, b


def passed(n):
    return all(old_guard(c)[0] for c in plan(n) if not isinstance(c, tuple))


def main(argv):
    if argv and argv[0] == "--share":
        lo, hi = int(argv[1]), int(argv[2])
        good = sum(passed(n) for n in range(lo, hi + 1))
        print(f"{lo}-{hi}: reproducible {good} of {hi - lo + 1} = {100 * good / (hi - lo + 1):.1f} %")
        return 0
    if argv and argv[0] == "--check":
        ok = bad = 0
        for f in argv[1:]:
            with open(f) as fh:
                for line in fh:
                    m = re.search(r"prompt\s+(\d+) last chunk\s+\d+.*: \d+ runs (?:-> \d+ )?(IDENTICAL|DISTINCT)", line)
                    if not m:
                        continue
                    n = int(m.group(1))
                    measured = m.group(2) == "IDENTICAL"
                    good = passed(n) == measured
                    ok += good
                    bad += not good
                    if not good:
                        print(f"{f}: prompt {n}: plan {plan(n)}, measured {m.group(2)}   <<<< MISMATCH")
        print(f"agree {ok}, mismatch {bad}")
        return int(bad > 0)
    for a in argv:
        n = int(a)
        p = plan(n)
        eager = [c for c in p if not isinstance(c, tuple)]
        print(
            f"prompt {n:6d}: {p}; "
            + " ".join(f"{c}:{'order' if old_guard(c)[0] else 'ARRIVAL'}(b{old_guard(c)[1]})" for c in eager)
            + (" -> reproducible" if passed(n) else " -> NOT reproducible")
        )
    return 0


sys.exit(main(sys.argv[1:]))
