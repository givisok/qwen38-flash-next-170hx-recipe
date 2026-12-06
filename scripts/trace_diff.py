#!/usr/bin/env python3
"""trace_diff.py <a.jsonl> <b.jsonl> - two debug traces of the same step side
by side: the operation sequences, every line whose checksums differ, and the
first difference that is not an allocation, an alias or a copy of a buffer
that was already different (a fresh buffer carries whatever was in memory
until a kernel writes it)."""
import collections
import json
import sys

ALIAS = (
    "aten.view", "aten.reshape", "aten.as_strided", "aten.expand", "aten.slice",
    "aten.select", "aten.permute", "aten.transpose", "aten.t.", "aten.unsqueeze",
    "aten.squeeze", "aten.detach", "aten.alias", "aten._unsafe_view", "aten.split",
    "aten.unbind", "aten.lift_fresh", "aten.unfold", "aten.diagonal", "aten.narrow",
)
COPY = (
    "aten._to_copy", "aten.clone", "aten.contiguous", "aten.copy",
    "aten.constant_pad_nd", "aten.cat",
)


def kind(name):
    if name.startswith("aten.empty") or name.startswith("aten.new_empty"):
        return "alloc"
    if name.startswith(ALIAS):
        return "alias"
    if name.startswith(COPY):
        return "copy"
    return "real"


def load(path):
    with open(path) as f:
        lines = f.read().splitlines()
    return json.loads(lines[0]), [json.loads(l) for l in lines[1:]]


def key(t):
    return (t[4], t[5], tuple(t[0]))


def differing(a, b):
    # a checksum the trace could not take ("ERR ...") counts as unknown = equal
    return [
        j
        for j in range(min(len(a), len(b)))
        if (str(a[j][2]) != str(b[j][2]) and not (str(a[j][2]).startswith("ERR") or str(b[j][2]).startswith("ERR")))
        or a[j][:2] != b[j][:2]
    ]


def show(op, limit=260):
    ts = " ".join(f"{t[1]}{t[0]}={'*' if t[3] > 1 else ''}{t[2]}" for t in op[3][:4])
    return f"{op[0]} {op[1]} {op[2]}".rstrip()[:limit] + " | " + ts[:200]


def main():
    ha, A = load(sys.argv[1])
    hb, B = load(sys.argv[2])
    n = min(len(A), len(B))
    print(f"A: {ha}\nB: {hb}")
    print(f"operations: A {len(A)}, B {len(B)}")
    bad = [i for i in range(n) if (A[i][0], A[i][1]) != (B[i][0], B[i][1])]
    if len(A) != len(B) or bad:
        i = bad[0] if bad else n
        print(f"THE OPERATION SEQUENCES DIFFER at {i}")
        if i < len(A):
            print("  A:", show(A[i]))
        if i < len(B):
            print("  B:", show(B[i]))
        return 1
    status = {}
    first = None
    first_real = None
    by_name = collections.OrderedDict()
    lines = 0
    real_diff = []
    for i in range(n):
        ta = A[i][3]
        d = differing(A[i][3], B[i][3])
        k = kind(A[i][1])
        if d:
            lines += 1
            by_name[A[i][1]] = by_name.get(A[i][1], 0) + 1
            if first is None:
                first = i
            if k == "real":
                real_diff.append((i, A[i][1]))
        for j, t in enumerate(ta):
            kk = key(t)
            before = status.get(kk)
            is_d = j in d
            if k == "real" and is_d and first_real is None and before != "D":
                first_real = (i, kk, before)
            if k == "alloc":
                now = "G"
            elif k in ("alias", "copy"):
                now = "G" if before == "G" or any(status.get(key(u)) == "G" for u in ta) else ("D" if is_d else "S")
            else:
                now = "D" if is_d else "S"
            status[kk] = now
    print(f"lines with differing checksums: {lines} of {n}")
    print("by name:", ", ".join(f"{k} x{v}" for k, v in list(by_name.items())[:14]))
    if first is None:
        print("IDENTICAL")
        return 0
    print(f"first differing line: {first}")
    print("  A:", show(A[first]))
    print("  B:", show(B[first]))
    i, kk, before = first_real
    site = next((o[4] for o in A[: i + 1] if o[1] == A[i][1] and o[4]), "")
    print(f"\nFIRST REAL DIFFERENCE at operation {i}; the buffer was {before or 'never seen'} before it")
    print("  A:", show(A[i], 420))
    print("  B:", show(B[i], 420))
    print("  site of this name:", site)
    print("  before:", " | ".join(f"{j}:{A[j][1]}" for j in range(max(0, i - 6), i)))
    after = []
    for j in range(i + 1, min(n, i + 40)):
        after.append(f"{j}:{A[j][1]}{'' if differing(A[j][3], B[j][3]) else ' ='}")
        if len(after) >= 8:
            break
    print("  after:", " | ".join(after))
    print(f"real operations with a difference from there on: {len(real_diff)}; last: {real_diff[-1] if real_diff else None}")
    return 0


sys.exit(main())
