#!/usr/bin/env python3
"""lp_matrix.py <dir> - every stored deep-logprob run of each corpus against
the newest one: how many positions differ and where the first one is. Shows
which runs of one corpus gave the same numbers, across boots and stacks."""
import array, glob, os, sys, time

def load(path):
    with open(path, "rb") as f:
        head = array.array("i"); head.fromfile(f, 1); n = head[0]
        ids, lps, top1 = array.array("i"), array.array("f"), array.array("i")
        ids.fromfile(f, n); lps.fromfile(f, n); top1.fromfile(f, n)
    return ids, lps, top1

D = sys.argv[1]
for corpus in ("ru", "prose", "code"):
    files = sorted(glob.glob(os.path.join(D, f"*.{corpus if corpus != 'code' else 'corpus-code'}.bin")), key=os.path.getmtime)
    if corpus == "ru":
        files = sorted(glob.glob(os.path.join(D, "*.corpus-ru.bin")), key=os.path.getmtime)
    if corpus == "prose":
        files = sorted(glob.glob(os.path.join(D, "*.corpus-prose.bin")), key=os.path.getmtime)
    if not files:
        continue
    ref = load(files[-1])
    print(f"== {corpus}: {len(files)} runs; against the newest, {os.path.basename(files[-1])} ({time.strftime('%m-%d %H:%MZ', time.gmtime(os.path.getmtime(files[-1])))})")
    for p in files:
        ids, lps, top1 = load(p)
        if list(ids) != list(ref[0]):
            print(f"  {os.path.basename(p):<46} token ids differ")
            continue
        d = [i for i in range(len(lps)) if lps[i] == lps[i] and ref[1][i] == ref[1][i] and lps[i] != ref[1][i]]
        fl = sum(1 for i in range(len(top1)) if top1[i] != ref[2][i])
        stamp = time.strftime('%m-%d %H:%M', time.gmtime(os.path.getmtime(p)))
        where = "identical" if not d else f"differ {len(d):>5} from position {d[0]:>7} ({len(d) / len(lps):.1%}), flips {fl}"
        print(f"  {stamp}  {os.path.basename(p):<44} {where}")
