#!/usr/bin/env python3
"""corpusd.py <old.bin> <new.bin> [--band N] [--all] - the signed mean of
(new - old) over a whole corpus, from two of deep_logprob.py's .bin files.

deep_logprob.py --compare prints bands of 50,000 tokens; the rule of a base
trial asks for the signed mean per corpus. This one computes it from the
files (not summed from rounded bands), with the top-1 accuracies, how
two-sided the movement is, and the bands that carry it - those with
|mean d| > 0.010 nat/token, or every band with --all (the band is 50,000
tokens unless --band says other). Files only: no server, no key.

  python3 -I scripts/corpusd.py runs/jump/deep/<old>-lp-code1.corpus-code.bin \
      runs/jump/deep/<new>-lp-code1.corpus-code.bin --band 5000

The .bin format is deep_logprob.py's: int32 n, int32 ids[n], float32 lps[n],
int32 top1[n]. A position whose logprob is NaN in either file is left out.
Exit status 1 when the token ids of the two files differ.
"""
import array
import sys


def load(path):
    with open(path, "rb") as f:
        head = array.array("i")
        head.fromfile(f, 1)
        n = head[0]
        ids, lps, top1 = array.array("i"), array.array("f"), array.array("i")
        ids.fromfile(f, n)
        lps.fromfile(f, n)
        top1.fromfile(f, n)
    return ids, lps, top1


a, b = sys.argv[1], sys.argv[2]
band = int(sys.argv[sys.argv.index("--band") + 1]) if "--band" in sys.argv else 50000
every = "--all" in sys.argv
(ia, la, ta), (ib, lb, tb) = load(a), load(b)
if list(ia) != list(ib):
    sys.exit("refusing: the token ids differ")
idx = [i for i in range(len(ia)) if la[i] == la[i] and lb[i] == lb[i]]
ds = [lb[i] - la[i] for i in idx]
n = len(ds)
tot = sum(ds)
acc_a = sum(1 for i in idx if ta[i] == ia[i]) / n
acc_b = sum(1 for i in idx if tb[i] == ib[i]) / n
flips = sum(1 for i in idx if ta[i] != tb[i]) / n
print(f"{a.split('/')[-1].split('.corpus')[0].split('-lp')[0]} -> {b.split('/')[-1].split('.corpus')[0].split('-lp')[0]} "
      f"{a.split('corpus-')[-1]}: positions {n} of {len(ia)}; signed mean d {tot / n:+.5f} nat/token; "
      f"top-1 {acc_a:.2%} -> {acc_b:.2%} ({(acc_b - acc_a) * 100:+.2f} points); flips {flips:.2%}; "
      f"mean old {sum(la[i] for i in idx) / n:.4f}, new {sum(lb[i] for i in idx) / n:.4f}")
s = sorted(ds)
worst = s[:max(1, n // 100)]
best = s[-max(1, n // 100):]
print(f"  the worst 1 % of positions: mean d {sum(worst) / len(worst):+.4f} (sum {sum(worst):+.0f} nats); "
      f"the best 1 %: mean d {sum(best) / len(best):+.4f} (sum {sum(best):+.0f} nats); the whole: {tot:+.0f} nats")
up = [d for d in ds if d > 0]
down = [d for d in ds if d < 0]
print(f"  moved: up {len(up)} (mean {sum(up) / max(1, len(up)):+.4f}), down {len(down)} (mean {sum(down) / max(1, len(down)):+.4f}), "
      f"equal {n - len(up) - len(down)}")
acc = {}
for k, i in enumerate(idx):
    e = acc.setdefault(i // band, [0, 0, 0, 0])
    e[0] += 1
    e[1] += ds[k]
    e[2] += ta[i] == ia[i]
    e[3] += tb[i] == ib[i]
print(f"  bands of {band}" + (" with |mean d| > 0.010:" if not every else ":"))
for key in sorted(acc):
    c, sd, ha, hb = acc[key]
    m = sd / c
    if every or abs(m) > 0.010:
        print(f"    @{key * band:>7}-{key * band + band:<8} n={c:<6} mean d {m:+.4f} (sum {sd:+.0f} nats) top-1 {ha / c:.1%} -> {hb / c:.1%}")
