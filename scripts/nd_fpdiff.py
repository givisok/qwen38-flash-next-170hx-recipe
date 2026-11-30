#!/usr/bin/env python3
"""FIRST CANDIDATE for the floating-point divergence between two nd_trace.py
traces - a helper with known blind spots; scripts/nd_firstdiff.py (every
computational op whose float output differs, in order) is what settled the
question on 2026-11-30 and is the one to read first.

What it does: skips int/bool tensors, allocation ops, caches and max-size
buffers (first dimension >= 5000) and scratch that is overwritten before it
is read, follows each float tensor by (address, shape) and content digest,
and reports the first op that READS a float tensor written by a real op of
this forward whose content differs between the two traces, with the op that
wrote it. Blind spots: views of one storage share an address (the KV cache,
the PLE conv states and the QSA indexer cache), and a read that differs only
because the tensor was garbage is not always recognised as such - treat every
hit as a candidate and confirm it in the ordered list of nd_firstdiff.py.

Traces are paired by (pipeline rank, token count, first 8 token ids) when the
header carries them, else by (rank, line count).

usage: python3 nd_fpdiff.py <trace dir> [tokens|all]
"""
import collections
import os
import re
import sys

FP = ("bfloat16", "float16", "float32", "float64", "float8")
ALLOC = ("aten.empty", "aten.new_empty", "aten.empty_like", "aten.empty_strided", "aten.resize")
LINE = re.compile(r"^(\d+) (.+) \| in (.*?) \| out (.*?) -> (.*)$")
TOK = re.compile(r"([a-z0-9_]+)\((.*?)\)@([0-9a-f]+)=(\w+)")


def toks(s):
    return [(d, sh, p, h) for d, sh, p, h in TOK.findall(s) if d.startswith(FP)]


def load(path):
    """one event per float tensor occurrence, in program order"""
    ev = []
    for line in open(path, encoding="utf-8", errors="replace"):
        m = LINE.match(line.rstrip("\n"))
        if not m:
            continue
        i, name = int(m.group(1)), m.group(2).strip()
        pre, post, ret = toks(m.group(3)), toks(m.group(4)), toks(m.group(5))
        if name.startswith(ALLOC):
            ev += [(i, name, t, "alloc") for t in ret]
        elif name.startswith("triton:"):
            ev += [(i, name, t, "io") for t in post]
        else:
            new_post = {}
            for t in post:
                new_post.setdefault(t[2], t)
            seen = {t[3] for t in pre} | {t[3] for t in post}
            for t in pre:
                if new_post[t[2]][3] == t[3]:
                    ev.append((i, name, t, "read"))
                else:
                    ev.append((i, name, t, "overwrite"))
                    ev.append((i, name, new_post[t[2]], "write"))
            ev += [(i, name, t, "view" if t[3] in seen else "write") for t in ret]
    return ev


BIG = 5000  # first dimension from which a tensor is a cache or a max-size buffer


def big(t):
    try:
        return int(t[1].split(",")[0]) >= BIG
    except ValueError:
        return False


def classify(ev):
    """resolve 'io' (Triton) events and attach the producer of what each read sees"""
    content = {}  # (address, shape) -> (event, name, hash, kind) of the last write / alloc
    same_addr = {}  # address -> (hash, event, kind): a view of written memory inherits its writer
    out = []
    for k, (i, name, t, kind) in enumerate(ev):
        ptr, h = (t[2], t[1]), t[3]
        if kind == "io":
            prev = content.get(ptr)
            kind = "read" if prev is not None and prev[2] == h else "write"
        if kind in ("read", "overwrite"):
            prev = content.get(ptr)
            prod = None if prev is None else prev[:2]
            pkind = "stale" if prev is None else prev[3]
        elif kind == "view":
            base = same_addr.get(t[2])
            if base is not None and base[0] == h:
                prod, pkind = base[1], base[2]
            else:
                prod, pkind = None, "stale"  # a view of memory nothing wrote in this forward
        else:
            prod, pkind = (k, name), kind
        out.append([i, name, t, kind, prod, pkind])
        if kind != "overwrite":
            content[ptr] = (k, name, h, pkind)
            same_addr[t[2]] = (h, prod, pkind)
    return out


def header(path):
    with open(path, encoding="utf-8", errors="replace") as f:
        return f.readline().rstrip("\n")


def main():
    d = sys.argv[1]
    args = [a for a in sys.argv[2:]]
    want = int(args[0]) if args and args[0].isdigit() else None  # only forwards with this many tokens
    files = []
    for f in sorted(os.listdir(d)):
        m = re.match(r"r(\d+)_(\d+)\.txt$", f)
        if not m:
            continue
        path = os.path.join(d, f)
        h = header(path)
        n = sum(1 for _ in open(path, encoding="utf-8", errors="replace"))
        if n < 20:
            continue
        hm = re.search(r"tokens (-?\d+) first8 (\w+)", h)
        if hm and hm.group(2) != "?":
            files.append((int(m.group(1)), int(m.group(2)), f, n, int(hm.group(1)), hm.group(2)))
        else:
            # no stamp: fall back to the line count as the forward's identity
            files.append((int(m.group(1)), int(m.group(2)), f, n, -1, f"lines{n}"))
    keys = sorted({(x[0], x[4], x[5]) for x in files}, key=lambda k: (k[0], -k[1]))
    print("forward kinds (rank, tokens, first ids): " + ", ".join(f"r{r}:{t}:{f8}x{sum(1 for x in files if (x[0], x[4], x[5]) == (r, t, f8))}" for (r, t, f8) in keys))
    pairs = []
    for r, t, f8 in keys:
        if want is not None and t != want:
            continue
        xs = sorted((x for x in files if (x[0], x[4], x[5]) == (r, t, f8)), key=lambda x: x[1])
        for xa, xb in zip(xs, xs[1:]):
            pairs.append(((r, xa[3]), [(xa[1], "first", xa[2]), (xb[1], "second", xb[2])]))
    for (r, n), fs in pairs:
        if False:
            continue
        fa, fb = fs[0][2], fs[1][2]
        A, B = classify(load(os.path.join(d, fa))), classify(load(os.path.join(d, fb)))
        same_ops = [(e[0], e[1]) for e in A] == [(e[0], e[1]) for e in B]
        print(f"\n===== rank {r}, {fs[0][0]} vs {fs[1][0]}: {fa} vs {fb} ({len(A)} / {len(B)} float events, op sequences {'same' if same_ops else 'DIFFER'})")
        if len(A) != len(B) or not same_ops:
            continue
        by_op_a = collections.defaultdict(list)
        for e in A:
            by_op_a[e[0]].append(e)
        first = None
        skipped = []
        every = "all" in sys.argv  # list every divergence instead of stopping at the first
        found = []
        for k, (x, y) in enumerate(zip(A, B)):
            if x[3] in ("overwrite", "view") or x[2][3] == y[2][3] or big(x[2]):
                continue
            kind, prod, pkind = x[3], x[4], x[5]
            if kind == "read":
                if pkind in ("stale", "alloc"):
                    skipped.append((k, x, y, pkind))
                    continue
                first = first or (k, x, y, "read")
                found.append((k, x, y, "read"))
                if not every:
                    break
            if kind == "write" and not (every and found and found[-1][0] == k):
                # consumed later with this content, before anything rewrites the address?
                ptr, h = (x[2][2], x[2][1]), x[2][3]
                used = None
                for k2 in range(k + 1, len(A)):
                    if (A[k2][2][2], A[k2][2][1]) != ptr:
                        continue
                    if A[k2][3] == "read" and A[k2][2][3] == h:
                        used = k2
                    break
                if used is None:
                    continue  # scratch overwritten before it is read
                first = first or (k, x, y, "write")
                found.append((k, x, y, "write"))
                if not every:
                    break
        if every:
            print(f"  {len(found)} divergences (differing float tensor written by a tracked op, then read); the first 40:")
            for k, x, y, how in found[:40]:
                wi = x[4][0] if x[4] else None
                if wi is None:
                    print(f"    #{x[0]} {x[1]} {x[2][0]}{x[2][1]} (untracked writer)")
                    continue
                op = A[wi][0]
                ra = [e for e in by_op_a[op] if e[3] == "read"]
                rb = [e for e in B if e[0] == op and e[3] == "read"]
                eq = len(ra) == len(rb) and all(p_[2][3] == q_[2][3] for p_, q_ in zip(ra, rb))
                print(f"    #{x[0]} {x[1]} {x[2][0]}{x[2][1]}  <- written by #{op} {x[4][1]}, inputs {'EQUAL' if eq else 'differ'} ({len(ra)})")
            continue
        if first is None:
            print("  no float tensor written by a tracked op differs where it is read: bitwise reproducible up to untracked producers")
            for k, x, y, pkind in skipped[:6]:
                print(f"    untracked/stale: #{x[0]} {x[1]} reads {x[2][1]} A {x[2][3]} B {y[2][3]} ({pkind})")
            continue
        k, x, y, how = first
        i, name, t = x[0], x[1], x[2]
        print(f"  FIRST DIVERGENCE ({how}): #{i} {name}, tensor {t[0]}{t[1]}: A {t[3]} / B {y[2][3]}")
        pk, pname = x[4] if x[4] else (None, "?")
        print(f"     written by #{A[pk][0] if pk is not None else '?'} {pname}" if pk is not None else "     written by an untracked op")
        if pk is not None:
            wi = A[pk][0]
            reads_a = [e for e in by_op_a[wi] if e[3] == "read"]
            reads_b = [e for e in B if e[0] == wi and e[3] == "read"]
            eq = len(reads_a) == len(reads_b) and all(p[2][3] == q[2][3] for p, q in zip(reads_a, reads_b))
            print(f"     that op's inputs {'are IDENTICAL in both traces: it computed a different result from the same numbers' if eq else 'DIFFER'} ({len(reads_a)} float inputs)")
            for p, q in zip(reads_a, reads_b):
                print(f"        in {p[2][0]}{p[2][1]} A {p[2][3]} B {q[2][3]}{'   <-- differs' if p[2][3] != q[2][3] else ''}")
        print(f"  before it: {len(skipped)} differing reads of untracked/stale/alloc tensors")
        for kk, sx, sy, pkind in skipped[:8]:
            print(f"    untracked/stale: #{sx[0]} {sx[1]} reads {sx[2][0]}{sx[2][1]} A {sx[2][3]} B {sy[2][3]} ({pkind})")


if __name__ == "__main__":
    main()
