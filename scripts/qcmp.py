#!/usr/bin/env python3
# Repo copy of the rig's written for the evening; reads pulled files, runs anywhere (paths inside are the rig's).
"""qcmp.py <root> <prod tag> [<old tag> ...] - the reference evening's arms against production's
teacher-forced files, by corpus and by window. Read-only.

<root> holds the pulled tarball's tree (runs/jump/deep/...). Arms are every <tag>-lp-* set in
<root>/runs/jump/deep whose tag starts with qref-. The prod tag and the old-base tag are looked
up under the paths given as NAME=/dir/runs/jump/deep. Files: <tag>-lp-<corpus>.corpus-*.bin
(int32 n, n x int32 ids, n x float32 logprobs, n x int32 top-1 ids); NaN logprobs are skipped."""
import array
import math
import pathlib
import re
import statistics as st
import sys

W = 4000
CORPORA = [("ru", "corpus-ru"), ("prose", "corpus-prose"), ("code1", "corpus-code")]


def load(path):
    with open(path, "rb") as f:
        n = array.array("i")
        n.fromfile(f, 1)
        n = n[0]
        out = []
        for code in "ifi":
            a = array.array(code)
            a.fromfile(f, n)
            out.append(a)
        return out


def stats(a, lo=0, hi=None):
    ids, lp, top = a
    hi = len(ids) if hi is None else hi
    idx = [i for i in range(lo, hi) if not math.isnan(lp[i])]
    if not idx:
        return float("nan"), float("nan")
    return sum(lp[i] for i in idx) / len(idx), sum(1 for i in idx if top[i] == ids[i]) / len(idx)


def diff(a, b):
    """mean d, windows up/down, |d| mean, top-1 flips: b against a, over valid positions"""
    ia, la, ta = a
    ib, lb, tb = b
    if ia != ib:
        return "TOKEN IDS DIFFER"
    idx = [i for i in range(len(ia)) if not math.isnan(la[i]) and not math.isnan(lb[i])]
    if la == lb and ta == tb:
        return "IDENTICAL (bit for bit)"
    ds = {i: lb[i] - la[i] for i in idx}
    wins = []
    for s in range(0, len(ia), W):
        w = [ds[i] for i in idx if s <= i < s + W]
        if w:
            wins.append(sum(w) / len(w))
    flips = sum(1 for i in idx if ta[i] != tb[i]) / len(idx)
    return (f"{sum(ds.values()) / len(ds):+.4f} | windows up {sum(x > 0 for x in wins)} / down {sum(x < 0 for x in wins)}"
            f" of {len(wins)}, median {st.median(wins):+.3f}, min {min(wins):+.3f}, max {max(wins):+.3f}"
            f" | |d| {st.mean(abs(x) for x in ds.values()):.3f} | top-1 flips {flips:.1%}")


def bands(a, b, size=50000, upto=None):
    ia, la, ta = a
    ib, lb, tb = b
    out = []
    n = len(ia) if upto is None else min(upto, len(ia))
    for s in range(0, n, size):
        e = min(s + size, n)
        idx = [i for i in range(s, e) if not math.isnan(la[i]) and not math.isnan(lb[i])]
        if idx:
            out.append(f"{s // 1000}k:{sum(lb[i] - la[i] for i in idx) / len(idx):+.3f}")
    return " ".join(out)


def find(deep, tag, corpus, suffix):
    c = sorted(pathlib.Path(deep).glob(f"{tag}-lp-{corpus}.{suffix}.bin"))
    return load(c[0]) if c else None


def main():
    root = pathlib.Path(sys.argv[1])
    deep = root / "runs/jump/deep"
    # references: NAME=<dir>[:<tag>] (a dir that holds runs/jump/deep); the first one is production's
    refs = [a.split("=", 1) for a in sys.argv[2:]]
    loaded = []
    for name, where in refs:
        d, _, tag = where.partition(":")
        loaded.append((name, tag or name, {c: find(d.rstrip("/") + "/runs/jump/deep", tag or name, c, s) for c, s in CORPORA}))
    arms = sorted({m.group(1) for p in deep.glob("qref-*-lp-*.bin") for m in [re.match(r"(.+)-lp-", p.name)] if m})
    armdata = {a: {c: find(deep, a, c, s) for c, s in CORPORA} for a in arms}

    print("mean logprob per token (top-1 accuracy) over the valid positions")
    print(f"{'run':34s}" + "".join(f"{c:>22s}" for c, _ in CORPORA))
    for name, tag, data in loaded:
        cells = []
        for c, _ in CORPORA:
            if data[c] is None:
                cells.append(f"{'-':>22s}")
            else:
                m, acc = stats(data[c])
                cells.append(f"{m:+9.4f} ({acc:6.2%})")
        print(f"{name + ' (' + tag + ')':34s}" + "".join(cells))
    for a in arms:
        cells = []
        for c, _ in CORPORA:
            if armdata[a][c] is None:
                cells.append(f"{'-':>22s}")
            else:
                m, acc = stats(armdata[a][c])
                cells.append(f"{m:+9.4f} ({acc:6.2%})")
        print(f"{a:34s}" + "".join(cells))

    pname, ptag, prod = loaded[0]
    for a in arms:
        print(f"\n=== {a} against {pname}: d per token | windows of {W} (d = arm - reference)")
        for c, _ in CORPORA:
            x = armdata[a][c]
            if x is None or prod[c] is None:
                continue
            print(f"  {c:6s} {diff(prod[c], x)}")
            if c == "code1":
                print(f"         bands of 50k against {pname}: {bands(prod[c], x)}")
        for name, tag, data in loaded[1:]:
            for c, _ in CORPORA:
                x = armdata[a][c]
                if x is not None and data[c] is not None:
                    print(f"  against {name:8s} {c:6s} {diff(data[c], x)}")


if __name__ == "__main__":
    main()
