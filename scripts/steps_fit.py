#!/usr/bin/env python3
"""Replay the fork scheduler's chunking on the ladder records and fit
ttft = a + b*new_tokens + c*(steps-1).  usage: python3 -I steps_fit.py <arm.json>

Chunking per the fork's _mamba_block_aligned_split (solo request, block-aligned
start at the cached prefix): a non-final chunk end is floored to the block, and
no chunk runs past the last cacheable boundary (one block below the prompt's
last full block, the MTP block-drop back-off).
"""
import json
import statistics
import sys

B = 1728


def chunks(L, start, budget):
    out = []
    while start < L:
        end = min(start + budget, L)
        if end < L:
            ae = end // B * B
            if ae > start or B <= budget:
                end = ae
        last_cache = (L // B - 1) * B
        if start < last_cache < end:
            end = last_cache
        if end <= start:
            break
        out.append(end - start)
        start = end
    return out


d = json.load(open(sys.argv[1], encoding="utf-8"))
budget = int(sys.argv[2]) if len(sys.argv) > 2 else d.get("yml_max_num_batched_tokens")
rows = []
for r in d.get("ladder", []):
    if r["rep"] < 0 or r["kind"] != "grown" or not r["ttft"]:
        continue
    new = r["prompt_tokens"] - (r.get("cached_tokens") or 0)
    if new < 500:
        continue
    ch = chunks(r["prompt_tokens"], r["cached_tokens"] or 0, budget)
    rows.append((r["n"], new, len(ch), r["ttft"], ch))
by = {}
for n, new, s, t, ch in rows:
    by.setdefault((n, s), []).append((new, t, ch))
print(f"budget={budget}   n~ | steps | reps | new tok med | ttft med | chunking example")
for (n, s), v in sorted(by.items()):
    print(f"{n:6d} | {s} | {len(v)} | {statistics.median(x[0] for x in v):7.0f} | {statistics.median(x[1] for x in v):6.3f} | {v[0][2]}")

# least squares on [1, new, steps-1]
X = [[1.0, new, s - 1] for _, new, s, _, _ in rows]
y = [t for _, _, _, t, _ in rows]


def solve(A, b):
    n = len(A[0])
    M = [[sum(A[k][i] * A[k][j] for k in range(len(A))) for j in range(n)] + [sum(A[k][i] * b[k] for k in range(len(A)))] for i in range(n)]
    for i in range(n):
        p = max(range(i, n), key=lambda r: abs(M[r][i]))
        M[i], M[p] = M[p], M[i]
        for r in range(n):
            if r != i:
                f = M[r][i] / M[i][i]
                M[r] = [a - f * c for a, c in zip(M[r], M[i])]
    return [M[i][n] / M[i][i] for i in range(n)]


c = solve(X, y)
res = [yy - sum(a * b for a, b in zip(c, xx)) for xx, yy in zip(X, y)]
print(f"\nfit ttft = {c[0]:.3f}s + {1000 * c[1]:.3f} ms/token + {1000 * c[2]:.0f} ms per extra step   (rms {1000 * (sum(r * r for r in res) / len(res)) ** 0.5:.0f} ms, n={len(y)})")
c2 = solve([x[:2] for x in X], y)
res2 = [yy - sum(a * b for a, b in zip(c2, xx)) for xx, yy in zip([x[:2] for x in X], y)]
print(f"fit ttft = {c2[0]:.3f}s + {1000 * c2[1]:.3f} ms/token                         (rms {1000 * (sum(r * r for r in res2) / len(res2)) ** 0.5:.0f} ms)")
