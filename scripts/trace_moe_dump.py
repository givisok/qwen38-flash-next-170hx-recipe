#!/usr/bin/env python3
"""moe_dump.py <a.jsonl> <b.jsonl> [k] - the k-th nested MoE region (default 0)
of two traces side by side: every operation with its tensors (shape, checksum,
read stride); a '*' marks a tensor whose checksum differs between the traces."""
import json
import sys


def load(path):
    with open(path) as f:
        lines = f.read().splitlines()
    return [json.loads(l) for l in lines[1:]]


def regions(O):
    out, cur = [], None
    for i, o in enumerate(O):
        if o[0] == "enter":
            cur = i
        elif o[0] == "exit" and cur is not None:
            out.append((cur, i))
            cur = None
    return out


def ck(t):
    return "-" if str(t[2]).startswith("ERR") else str(t[2])


def main():
    A, B = load(sys.argv[1]), load(sys.argv[2])
    k = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    ra, rb = regions(A)[k], regions(B)[k]
    print(f"A ops {len(A)} regions {len(regions(A))}; region {k}: {ra}; B: {rb}")
    for i in range(ra[0], ra[1] + 1):
        a, b = A[i], B[i]
        same = (a[0], a[1], a[2]) == (b[0], b[1], b[2])
        print(f"{i} {a[0]} {a[1]} {a[2]} {'' if same else '   <<< NAME/EXTRA DIFFERS: ' + b[0] + ' ' + b[1] + ' ' + b[2]}")
        if len(a) > 5 and a[5]:
            print(f"      site {a[5]}")
        for j, t in enumerate(a[3]):
            tb = b[3][j] if j < len(b[3]) else None
            if tb is None or t[:3] != tb[:3] or t[4:] != tb[4:]:
                d = "" if tb is None or ck(t) == ck(tb) else "   *"
                print(f"      {t[0]} {t[1]} {ck(t)} s{t[3]} off {t[5]}" + d + ("" if tb is None else f"   | B {tb[0]} {tb[1]} {ck(tb)} s{tb[3]} off {tb[5]}"))


main()
