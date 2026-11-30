#!/usr/bin/env python3
"""Compare two traces of nd_trace.py (two identical forwards).

A line of a trace is  `<i> <op> | in <before> | out <args after> -> <returned>`.
The first op whose inputs agree while its outputs do not is the source; ops
after it only inherit. Triton launches are recorded with their arguments
after the launch, in the "out" field.

usage: python3 nd_diff.py <trace A> <trace B> [--all]
"""
import re
import sys


PTR = re.compile(r"@[0-9a-f]+=")


def load(path):
    """digest tokens carry the tensor address (@hex); it differs between two
    processes by nature and is dropped here (nd_fpdiff.py uses it)"""
    rows = []
    for line in open(path, encoding="utf-8", errors="replace"):
        if line.startswith("#"):
            continue
        try:
            h, rest = line.split(" | in ", 1)
            ins, outs = rest.split(" | out ", 1)
            i, name = h.split(" ", 1)
            rows.append((int(i), name.strip(), PTR.sub("=", ins.strip()), PTR.sub("=", outs.strip())))
        except ValueError:
            continue
    return rows


def main():
    a_path, b_path = sys.argv[1], sys.argv[2]
    show_all = "--all" in sys.argv
    a, b = load(a_path), load(b_path)
    print(f"A {a_path}: {len(a)} ops\nB {b_path}: {len(b)} ops")
    n = min(len(a), len(b))
    mis = [i for i in range(n) if a[i][1] != b[i][1]]
    if mis:
        print(f"op sequences part at #{mis[0]}: {a[mis[0]][1]}  vs  {b[mis[0]][1]}")
    diff = [i for i in range(n) if a[i][2] != b[i][2] or a[i][3] != b[i][3]]
    if not diff:
        print(f"IDENTICAL: all {n} ops agree")
        return
    print(f"{len(diff)} of {n} ops differ")
    sources = []
    for i in diff:
        ia, ib = a[i], b[i]
        if ia[1].startswith("triton:"):
            kind = "triton launch: arguments after the launch differ"
        elif ia[2] == ib[2] and ia[3] != ib[3]:
            kind = "SAME INPUTS, DIFFERENT OUTPUT  <== source"
            sources.append(i)
        else:
            kind = "inputs differ (inherited)"
        if i < diff[0] + 12 or kind.endswith("source") or show_all:
            print(f"  #{i} {ia[1]}: {kind}")
            if i < diff[0] + 12 or show_all:
                print(f"      A in  {ia[2][:300]}")
                print(f"      A out {ia[3][:300]}")
                print(f"      B in  {ib[2][:300]}")
                print(f"      B out {ib[3][:300]}")
    if len(diff) > 12 and not show_all:
        print(f"  ... {len(diff) - 12} more (use --all)")
    print()
    print(f"ops with identical inputs but different output: {len(sources)}")
    for i in sources[:40]:
        print(f"  #{i} {a[i][1]}")


if __name__ == "__main__":
    main()
