#!/usr/bin/env python3
"""Compare the WARNING/ERROR message classes of two vLLM boot logs (stdlib).

  python3 bootlog-diff.py <old docker log> <new docker log>

A class is the message with every number and hex id replaced by N (the
logging location is shown but not part of the key: a base move moves source
lines), so the same warning from three PP ranks and with another byte count
is one class. Prints the classes only one of the logs has and those whose
count changed: what a base move brought in or took away. Compare one boot
with one boot: counts scale with the boots a docker log holds.
"""

import collections
import re
import sys


def classes(path):
    counts = collections.Counter()
    example = {}
    for line in open(path, errors="replace"):
        if "WARNING" not in line and "ERROR" not in line:
            continue
        m = re.search(r"\[([\w.]+\.py:\d+)\]\s*(.*)", line)
        if not m:
            continue
        key = re.sub(r"0x[0-9a-fA-F]+|\d+(\.\d+)?", "N", m.group(2))[:110]
        counts[key] += 1
        example.setdefault(key, f"[{m.group(1)}] " + m.group(2).strip()[:230])
    return counts, example


def main():
    a, fa = classes(sys.argv[1])
    b, fb = classes(sys.argv[2])
    print(
        f"old: {sum(a.values())} warning/error lines in {len(a)} classes; "
        f"new: {sum(b.values())} in {len(b)}"
    )
    print("== only in NEW:")
    for k, n in sorted((b - a).items()):
        print(f"  {n:4d} x {fb[k]}")
    print("== only in OLD:")
    for k, n in sorted((a - b).items()):
        print(f"  {n:4d} x {fa[k]}")
    print("== same class, count old -> new:")
    for k in sorted(a.keys() & b.keys()):
        if a[k] != b[k]:
            print(f"  {a[k]:4d} -> {b[k]:4d}  {fb[k][:150]}")


if __name__ == "__main__":
    main()
