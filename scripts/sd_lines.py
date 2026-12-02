#!/usr/bin/env python3
"""sd_bench lines of the arms, per run (inside CT 101): per task and level the
per-request median and the aggregate. usage: sd_lines.py <tag> [<tag>]"""
import re
import statistics
import sys

LINE = re.compile(r"\s+N=(\d+): per-req median ([\d.]+) tok/s \| aggregate ([\d.]+) tok/s \| TTFT (\d+) ms \| passes (\d+)/(\d+)")


def rows(tag, name):
    out = {}
    for i in range(1, 7):
        task = None
        for line in open(f"{tag}.sdbench-{i}.out"):
            if line.startswith("== "):
                task = line.split()[1]
            m = LINE.search(line)
            if m and task:
                out[(task, int(m.group(1)), i)] = (float(m.group(2)), float(m.group(3)), int(m.group(4)))
    return out


for tag in sys.argv[1:]:
    r = rows(tag, tag)
    print(tag)
    print("  per run: task level : per-request median tok/s (aggregate tok/s)")
    for task in ("code", "prose", "structured"):
        for level in (1, 4):
            per = [r[(task, level, i)][0] for i in range(1, 7)]
            agg = [r[(task, level, i)][1] for i in range(1, 7)]
            print(f"    {task:11s} N={level}: per-req " + " ".join(f"{x:6.1f}" for x in per)
                  + f" | mean {statistics.mean(per):6.1f} | agg " + " ".join(f"{x:6.1f}" for x in agg)
                  + f" | mean {statistics.mean(agg):6.1f}")
