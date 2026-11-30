#!/usr/bin/env python3
"""Solo/concurrent decode of two Marlin-MoE-order price arms, side by side.

Reads the five sd_bench runs of scripts/morder-perf-arm.sh (<tag>.sdbench-N.out)
and the one sd_bench section of ab_run.sh's log (runs/mnbt-ab/<tag>.log), and
prints per prompt type and concurrency the median over the runs, the spread
of the runs, and the change of the second arm against the first.

usage: python3 -I morder_sd_compare.py <base tag> <fix tag>   (inside CT 101)
"""
import glob
import re
import statistics
import sys

ND = "/root/qwen38fn/runs/nd"
LINE = re.compile(
    r"\s+N=(\d+): per-req median ([\d.]+) tok/s \| aggregate ([\d.]+) tok/s \| TTFT (\d+) ms \| passes (\d+)/3"
)
HEAD = re.compile(r"== (\w+) ==")


def load(tag):
    rows = {}
    files = sorted(glob.glob(f"{ND}/{tag}.sdbench-*.out")) + [f"/root/qwen38fn/runs/mnbt-ab/{tag}.log"]
    for f in files:
        try:
            lines = open(f, encoding="utf-8", errors="replace").read().splitlines()
        except OSError:
            continue
        ptype = None
        for line in lines:
            m = HEAD.match(line)
            if m:
                ptype = m.group(1)
                continue
            m = LINE.match(line)
            if m and ptype and int(m.group(5)) == 3:
                rows.setdefault((ptype, int(m.group(1))), []).append(float(m.group(2)))
    return rows


def main():
    a, b = load(sys.argv[1]), load(sys.argv[2])
    print("per-request median tok/s, median over the runs [min..max of the runs]")
    all_delta = []
    for k in sorted(a):
        if k not in b:
            continue
        xa, xb = a[k], b[k]
        ma, mb = statistics.median(xa), statistics.median(xb)
        d = 100 * (mb - ma) / ma
        if k[1] == 1:
            all_delta.append(d)
        print(
            f"  {k[0]:10s} N={k[1]}  {ma:6.1f} [{min(xa):6.1f}..{max(xa):6.1f}] n={len(xa)} | "
            f"{mb:6.1f} [{min(xb):6.1f}..{max(xb):6.1f}] n={len(xb)} | {d:+5.1f} %"
        )
    if all_delta:
        print(f"  solo (N=1), mean of the three prompt types: {statistics.mean(all_delta):+.1f} %")


if __name__ == "__main__":
    main()
