#!/usr/bin/env python3
"""In order: every computational op whose float output differs between two
nd_trace.py traces of identical forwards (default: r0_0001 vs r0_0011).

Allocation and view ops are skipped, and so are float tensors with a first
dimension of 5000 or more (caches, max-size buffers). For the remaining ops
the outputs are the returned tensors plus the arguments whose content the op
changed; an op whose only differing tensors are destinations it overwrites is
not listed. The first lines of the list are where two identical forwards part.

usage: python3 nd_firstdiff.py <trace dir> [fileA fileB] [--all]
"""
import os
import re
import sys

FP = ("bfloat16", "float16", "float32", "float64", "float8")
LINE = re.compile(r"^(\d+) (.+) \| in (.*?) \| out (.*?) -> (.*)$")
TOK = re.compile(r"([a-z0-9_]+)\((.*?)\)@(?:[0-9a-f]+)=(\w+)")
VIEW = (
    "aten.empty", "aten.new_empty", "aten.new_", "aten.empty_like", "aten.slice", "aten.view", "aten.reshape", "aten.flatten",
    "aten.detach", "aten.transpose", "aten.unsqueeze", "aten.squeeze", "aten.alias", "aten.contiguous", "aten.to", "aten.resolve",
    "aten.select", "aten.split", "aten.chunk", "aten.lift", "aten.t.", "aten.numpy_T", "aten.as_strided", "aten.unsafe",
    "aten.expand", "aten.permute", "aten.clone", "aten.split_with_sizes_copy",
)


def fp(x):
    out = []
    for d, sh, h in TOK.findall(x):
        if not d.startswith(FP):
            continue
        try:
            if int(sh.split(",")[0]) >= 5000:
                continue
        except ValueError:
            pass
        out.append((d, sh, h))
    return out


def load(path):
    rows = []
    for line in open(path, encoding="utf-8", errors="replace"):
        m = LINE.match(line.rstrip("\n"))
        if m:
            rows.append((int(m.group(1)), m.group(2).strip(), fp(m.group(3)), fp(m.group(4)), fp(m.group(5))))
    return rows


def fmt(ts):
    return " ".join(f"{d[:2]}{sh}={h}" for d, sh, h in ts)


def main():
    d = sys.argv[1]
    args = [a for a in sys.argv[2:] if not a.startswith("--")]
    show_all = "--all" in sys.argv
    fa, fb = (args + ["r0_0001.txt", "r0_0011.txt"])[:2] if len(args) < 2 else args
    A, B = load(os.path.join(d, fa)), load(os.path.join(d, fb))
    assert [(x[0], x[1]) for x in A] == [(x[0], x[1]) for x in B], "op sequences differ"
    print(f"{fa} vs {fb}: {len(A)} ops")
    n = 0
    for (i, name, pa, oa, ra), (_, _, pb, ob, rb) in zip(A, B):
        if name.startswith(VIEW):
            continue
        if name.startswith("triton:"):
            changed_a, changed_b = [t for t in oa if t not in pa], [t for t in ob if t not in pb]
            if not changed_a and not changed_b and oa != ob:
                # Triton: no pre-state; every differing argument counts as an output
                changed_a = [t for t in oa if t not in ob]
                changed_b = [t for t in ob if t not in oa]
        else:
            changed_a = [t for t in oa if t not in pa] + [t for t in ra if t not in pa and t not in oa]
            changed_b = [t for t in ob if t not in pb] + [t for t in rb if t not in pb and t not in ob]
        if not changed_a and not changed_b:
            continue
        if changed_a == changed_b and (name.startswith("triton:") or (oa == ob and ra == rb)):
            continue  # identical output
        n += 1
        if n <= (10**9 if show_all else 30):
            print(f"#{i} {name}: inputs {'SAME' if pa == pb else 'differ'}")
            print(f"     out A {fmt(changed_a)[:200]}")
            print(f"     out B {fmt(changed_b)[:200]}")
            if n <= 6:
                print(f"     in  A {fmt(pa)[:300]}")
                print(f"     in  B {fmt(pb)[:300]}")
    print(f"computational ops with differing float output: {n}")


if __name__ == "__main__":
    main()
