#!/usr/bin/env python3
"""The two arms of the #52905 trial side by side at the logprob level
(runs/gdn-conv-fp32-trial-20261202.txt). Inside CT 101:

  conv_compare.py <base tag> <trial tag>

Reads the nd_probe JSONs of both tags (/root/qwen38fn/runs/ssm-ab/<tag>.json,
three runs per record). The fix rounds the GDN causal conv correctly, so
unlike the #58449 and #70750 trials the prompt logprobs are expected to
differ almost everywhere (the conv runs on every token): what matters is by
how much, and whether the top-1 token moves. Per record and over all
records: positions equal, mean / p99 / max |d logprob| between run 0 of the
two builds, top-1 flips, each build's mean logprob of the actual next token,
and the same by band of the base build's |logprob|. Then run 0 against run 1
inside each build (must be exactly equal: a build is deterministic).
"""
import json
import math
import sys

ND = "/root/qwen38fn/runs/ssm-ab"
BANDS = [(-1.0, "  |lp| < 0.01  ", 0.01), (0.01, "  0.01 .. 0.1   ", 0.1),
         (0.1, "  0.1 .. 1      ", 1.0), (1.0, "  |lp| >= 1     ", math.inf)]


def load(tag):
    return json.load(open(f"{ND}/{tag}.json"))["results"]["shape"]


def compare(a, b, ta, tb):
    """a, b: logprobs of one run each; ta, tb: their top-1 token ids."""
    n = eq = flips = 0
    d = []
    sa = sb = 0.0
    bands = [[0, 0, 0, 0.0] for _ in BANDS]      # positions, equal, flips, sum |d|
    for x, y, u, v in zip(a, b, ta, tb):
        if math.isnan(x) or math.isnan(y):
            continue
        n += 1
        sa += x
        sb += y
        row = abs(x)
        k = next(i for i, (lo, _, hi) in enumerate(BANDS) if lo <= row < hi)
        bands[k][0] += 1
        if x == y:
            eq += 1
            bands[k][1] += 1
        else:
            d.append(abs(x - y))
            bands[k][3] += abs(x - y)
        if u != v:
            flips += 1
            bands[k][2] += 1
    d.sort()
    return {"n": n, "eq": eq, "flips": flips, "mean_a": sa / max(n, 1), "mean_b": sb / max(n, 1),
            "mad": sum(d) / max(len(d), 1), "p99": d[int(0.99 * (len(d) - 1))] if d else 0.0,
            "max": d[-1] if d else 0.0, "bands": bands}


def show(label, c):
    print(f"  {label:8s} {c['n']:5d} positions | equal {c['eq']:5d} | differ {c['n'] - c['eq']:5d} "
          f"| top-1 flips {c['flips']:4d} | |d lp| mean {c['mad']:.2e} p99 {c['p99']:.2e} max {c['max']:.3f} "
          f"| mean lp {c['mean_a']:.5f} -> {c['mean_b']:.5f}")


def main():
    ta_, tb_ = sys.argv[1], sys.argv[2]
    A, B = load(ta_), load(tb_)
    print(f"base  {ta_}\ntrial {tb_}\n")
    print("run 0 of each build, by record (base -> trial):")
    tot = {"n": 0, "eq": 0, "flips": 0, "sa": 0.0, "sb": 0.0, "sd": 0.0, "nd": 0, "mx": 0.0,
           "bands": [[0, 0, 0, 0.0] for _ in BANDS]}
    for ra, rb in zip(A, B):
        c = compare(ra["lp"][0], rb["lp"][0], ra["top1"][0], rb["top1"][0])
        show(ra["name"], c)
        tot["n"] += c["n"]; tot["eq"] += c["eq"]; tot["flips"] += c["flips"]
        tot["sa"] += c["mean_a"] * c["n"]; tot["sb"] += c["mean_b"] * c["n"]
        tot["sd"] += c["mad"] * (c["n"] - c["eq"]); tot["nd"] += c["n"] - c["eq"]
        tot["mx"] = max(tot["mx"], c["max"])
        for k, row in enumerate(c["bands"]):
            for j in range(4):
                tot["bands"][k][j] += row[j]
    if len(A) != len(B):
        print(f"  record count differs: {len(A)} vs {len(B)}")
    print("\nall records:")
    print(f"  positions {tot['n']} | equal {tot['eq']} ({100 * tot['eq'] / max(tot['n'], 1):.1f} %) "
          f"| top-1 flips {tot['flips']} ({100 * tot['flips'] / max(tot['n'], 1):.2f} %) "
          f"| |d lp| over differing positions: mean {tot['sd'] / max(tot['nd'], 1):.2e}, max {tot['mx']:.3f}")
    d_tot = (tot["sb"] - tot["sa"]) / tot["n"]
    print(f"  mean logprob of the actual next token: base {tot['sa'] / tot['n']:.5f} -> trial {tot['sb'] / tot['n']:.5f} "
          f"({d_tot:+.5f} per position; higher = the text is more likely under the build)")
    print("\nby band of the base build's |logprob| (positions, equal, top-1 flips, mean |d lp|):")
    for (lo, name, _), row in zip(BANDS, tot["bands"]):
        nd = row[0] - row[1]
        print(f"{name} {row[0]:5d} {row[1]:5d} {row[2]:4d} {row[3] / nd if nd else 0:.2e}")
    print("\ninside each build, run 0 against runs 1 and 2:")
    for tag, R in ((ta_, A), (tb_, B)):
        bad = [r["name"] for r in R
               if r["lp"][0] != r["lp"][1] or r["lp"][0] != r["lp"][2]
               or r["top1"][0] != r["top1"][1] or r["top1"][0] != r["top1"][2]]
        print(f"  {tag}: {'IDENTICAL, 3 runs x ' + str(len(R)) + ' records' if not bad else 'DIFFER: ' + ', '.join(bad)}")


if __name__ == "__main__":
    main()
