#!/usr/bin/env python3
"""Bit compare of two prompt-logprob references (scripts/logprob_ref.py outputs).
usage: logprob_ref_compare.py <a.json> <b.json>"""
import json
import sys

a = json.load(open(sys.argv[1]))["prompt_logprobs"]
b = json.load(open(sys.argv[2]))["prompt_logprobs"]
print(f"positions {len(a)} vs {len(b)}")
same_keys = same_lp = 0
first = None
worst = (0.0, None)
for i, (x, y) in enumerate(zip(a, b)):
    if x is None or y is None:
        continue
    kx, ky = sorted(x), sorted(y)
    if kx == ky:
        same_keys += 1
    dx = max(abs(x[k] - y[k]) for k in kx if k in y) if kx and all(k in y for k in kx) else float("inf")
    if kx == ky and all(x[k] == y[k] for k in kx):
        same_lp += 1
    else:
        first = first if first is not None else (i, kx[:2], ky[:2], {k: (x[k], y.get(k)) for k in kx[:2]})
        if dx != float("inf") and dx > worst[0]:
            worst = (dx, i)
n = sum(1 for x, y in zip(a, b) if x is not None and y is not None)
print(f"compared {n} positions: same top-1 token {same_keys}, bit-identical logprobs {same_lp}, differing {n - same_lp}")
print(f"first difference: {first}")
print(f"largest |d| {worst[0]:.6g} at {worst[1]}")
