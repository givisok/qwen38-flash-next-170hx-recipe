#!/usr/bin/env python3
"""Call tree with sample counts from one thread of a py-spy raw capture (--format raw).

usage: pyspy_call_tree.py <raw file> <thread name> <min samples> [skip frames]
As used on the pure-decode windows of 2026-12-03 (MainThread, min 4, skip 8).
"""
import sys
from collections import defaultdict


def main():
    path, thread, min_samples = sys.argv[1], sys.argv[2], int(sys.argv[3])
    skip = int(sys.argv[4]) if len(sys.argv) > 4 else 0
    tree = defaultdict(dict)
    counts = defaultdict(int)
    total = 0
    with open(path) as handle:
        for line in handle:
            line = line.rstrip("\n")
            if not line:
                continue
            head, _, rest = line.partition(": ")
            frames, _, count = rest.rpartition(" ")
            chain = frames.split(";")
            if chain[0] != thread:
                continue
            count = int(count)
            total += count
            node = ()
            for depth, frame in enumerate(chain):
                if depth >= skip:
                    child = node + (frame,)
                    counts[child] += count
                    tree[node][frame] = child
                    node = child
    out = [f"total {total} samples"]

    def walk(node, depth):
        for frame, child in sorted(tree[node].items(), key=lambda kv: -counts[kv[1]]):
            if counts[child] < min_samples:
                continue
            name = frame.rsplit(" (", 1)[0]
            where = frame.rsplit(" (", 1)[1].rstrip(")") if " (" in frame else ""
            short = "/".join(where.split("/")[-2:])
            out.append(f"{'  ' * depth}{counts[child]:5d}  {name}  ({short})")
            walk(child, depth + 1)

    walk((), 0)
    print("\n".join(out))


if __name__ == "__main__":
    main()
