#!/usr/bin/env python3
"""Compare prompt-logprob row sets. usage: python3 -I lp_cmp.py <a.json> <b.json> [tag]

Each file is either an ab_batt arm JSON (uses res["logprob"][n]["rows"]) or a
*-logprob-control.json (uses res[n]["same"] and res[n]["shift"], the latter
re-aligned by shift_by). Prints mean |dlogprob|, percentiles, top-1 flips.
"""
import json
import statistics
import sys


def load(path):
    d = json.load(open(path, encoding="utf-8"))
    out = {}
    for n, v in d.get("logprob", {}).items():
        out[(n, "run")] = v["rows"]
    for n, v in d.items():
        if isinstance(v, dict) and "same" in v:
            out[(n, "same")] = v["same"]
            k = v.get("shift_by") or 0
            # shifted text = k prefix tokens + the original ids: its row i + k
            # predicts original token i, so drop the first k rows to line up
            out[(n, "shift")] = [[r[0] - k] + r[1:] for r in v["shift"]][k:]
    return out


def cmp(ra, rb, la, lb):
    n = min(len(ra), len(rb))
    pairs = [(a, b) for a, b in zip(ra[:n], rb[:n]) if a[1] == b[1] and a[2] is not None and b[2] is not None]
    d = sorted(abs(a[2] - b[2]) for a, b in pairs)
    flips = sum(1 for a, b in pairs if a[3] != b[3])
    ma, mb = statistics.mean(a[2] for a, _ in pairs), statistics.mean(b[2] for _, b in pairs)
    q = lambda p: d[min(len(d) - 1, int(p * len(d)))] if d else 0
    print(
        f"  ~{la[0]:>5} {la[1]:>5} vs {lb[1]:<5}: compared={len(pairs):6d} | mean logprob {ma:.4f} vs {mb:.4f} "
        f"(d={mb - ma:+.4f}) | |d| mean={statistics.mean(d):.4f} p50={q(0.5):.4f} p90={q(0.9):.3f} p99={q(0.99):.3f} "
        f"max={max(d):.2f} | >0.1: {100 * sum(1 for x in d if x > 0.1) / len(d):.1f}%  >1.0: {100 * sum(1 for x in d if x > 1.0) / len(d):.2f}% "
        f"| top-1 flips {100 * flips / len(pairs):.1f}%"
    )


A, B = load(sys.argv[1]), load(sys.argv[2])
tag = sys.argv[3] if len(sys.argv) > 3 else ""
print(f"== {tag or sys.argv[1] + ' vs ' + sys.argv[2]}")
keys_a = sorted({k[0] for k in A}, key=int)
keys_b = sorted({k[0] for k in B}, key=int)
for n in keys_a:
    for la in ("run", "same", "shift"):
        if (n, la) not in A:
            continue
        for lb in ("run", "same", "shift"):
            if (n, lb) in B and (la, lb) != ("same", "same") and (la, lb) != ("shift", "shift"):
                cmp(A[(n, la)], B[(n, lb)], (n, la), (n, lb))
