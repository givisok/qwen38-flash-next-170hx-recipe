#!/usr/bin/env python3
"""cmp_chain.py <before.status> <after.status> - two runs of the whole usual
set (runs/nd/fix/fullchain.sh) side by side: the lines that carry a number,
paired by their order inside each part, with the numbers that differ and by
how much. Lines that carry no number are left out; identical lines are
counted, not printed. Reads the status files only, writes nothing.

  python3 -I cmp_chain.py fullchain-pre.status fullchain-post.status
"""
import re
import sys

NUM = re.compile(r"-?\d+(?:\.\d+)?")


def load(path):
    parts, cur = {}, None
    for line in open(path, encoding="utf-8", errors="replace"):
        line = line.rstrip("\n")
        m = re.match(r"^\S+ == ([A-D]\d?-[a-z0-9-]+): rc=", line)
        if m:
            cur = m.group(1)
            parts.setdefault(cur, [])
            parts[cur].append(line.split(" ", 1)[1])
            continue
        m = re.match(r"^\S+\s+([A-D]) \| (.*)", line)
        if m and cur:
            parts[cur].append(m.group(2))
            continue
        if line.startswith("end:") or " FULLCHAIN DONE" in line or "FULLCHAIN STOPPED" in line:
            parts.setdefault("end", []).append(line.split(" ", 1)[-1])
    return parts


def numbers(s):
    return [float(x) for x in NUM.findall(s)]


def main():
    a, b = load(sys.argv[1]), load(sys.argv[2])
    same = diff = 0
    for part in sorted(set(a) | set(b)):
        la, lb = a.get(part, []), b.get(part, [])
        print(f"== {part}: {len(la)} lines before, {len(lb)} after")
        for i, (x, y) in enumerate(zip(la, lb)):
            if x == y:
                if numbers(x):
                    same += 1
                continue
            nx, ny = numbers(x), numbers(y)
            if not nx:
                continue
            if nx == ny:
                continue
            diff += 1
            if len(nx) == len(ny):
                ds = [f"{p:g}->{q:g}" for p, q in zip(nx, ny) if p != q]
                print(f"  {i:>3} before: {x[:150]}")
                print(f"      after:  {y[:150]}")
                print(f"      numbers that differ: {' '.join(ds[:14])}")
            else:
                print(f"  {i:>3} before: {x[:150]}")
                print(f"      after:  {y[:150]}")
                print("      (the lines do not pair number for number)")
        if len(la) != len(lb):
            print(f"  (unpaired: {abs(len(la) - len(lb))} line(s))")
    print(f"SAME {same} lines with numbers identical, DIFFER {diff} lines with numbers that differ")


if __name__ == "__main__":
    main()
