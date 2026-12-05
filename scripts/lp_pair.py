#!/usr/bin/env python3
"""lp_pair.py <a.bin> <b.bin> [<c.bin> <d.bin> ...] - pairs of stored
deep-logprob runs: identical, or how many positions differ from which one."""
import array, sys

def load(path):
    with open(path, "rb") as f:
        head = array.array("i"); head.fromfile(f, 1); n = head[0]
        ids, lps, top1 = array.array("i"), array.array("f"), array.array("i")
        ids.fromfile(f, n); lps.fromfile(f, n); top1.fromfile(f, n)
    return lps

for a, b in zip(sys.argv[1::2], sys.argv[2::2]):
    la, lb = load(a), load(b)
    if len(la) != len(lb):
        print(f"  {a.split('/')[-1]} vs {b.split('/')[-1]}: different lengths")
        continue
    d = [i for i in range(len(la)) if la[i] == la[i] and lb[i] == lb[i] and la[i] != lb[i]]
    where = "identical" if not d else f"differ {len(d)} from position {d[0]}"
    print(f"  {a.split('/')[-1][:34]:<34} vs {b.split('/')[-1][:34]:<34} {where}")
