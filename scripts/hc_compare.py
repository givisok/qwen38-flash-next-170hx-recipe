#!/usr/bin/env python3
"""The two arms of the #70750-on-sm80 trial side by side, beyond qdm_compare.py:
the greedy texts of the battery's tasks across the two builds (first divergence,
shared prefix, lengths) and the battery lines. Inside CT 101:

  hc_compare.py <base tag> <trial tag>
"""
import re
import sys

ND = "/root/qwen38fn/runs/nd"


def texts(tag):
    out = {}
    cur = None
    for line in open(f"{ND}/{tag}.greedy.out", errors="replace"):
        m = re.match(r"^=== (\w+) \((\d+) tokens\)", line)
        if m:
            cur = m.group(1)
            out[cur] = [int(m.group(2)), []]
            continue
        if cur:
            out[cur][1].append(line)
    return {k: (v[0], "".join(v[1])) for k, v in out.items()}


def main():
    a, b = texts(sys.argv[1]), texts(sys.argv[2])
    print(f"greedy texts, {sys.argv[1]} vs {sys.argv[2]}:")
    for k in a:
        if k not in b:
            continue
        (na, ta), (nb, tb) = a[k], b[k]
        i = 0
        while i < min(len(ta), len(tb)) and ta[i] == tb[i]:
            i += 1
        same = ta == tb
        verdict = "IDENTICAL" if same else (
            f"diverge at char {i} of {len(ta)}/{len(tb)} "
            f"({100 * i / max(len(ta), 1):.1f} % of the base text shared)"
        )
        print(f"  {k:5s} tokens {na} vs {nb} | {verdict}")
    for tag in (sys.argv[1], sys.argv[2]):
        for line in open(f"{ND}/{tag}.status"):
            if "std_battery" in line or "nd_probe" in line or "needle_1m" in line or "KV pool" in line:
                print(f"  [{tag}] {line.strip()[:400]}")


if __name__ == "__main__":
    main()
