#!/usr/bin/env python3
"""w46-lane-table.py <name>=<directory> ... - a lane pass read: the medians of a
point's waves (lane_probe.py output, `<lane>-<N>.out` in the directory), one
block a directory; with two or more, the ms a step of every later one against
the first, per point. Run it with python3 -I on a copy: the outputs are data
from another machine."""
import pathlib
import re
import statistics
import sys

LINE = re.compile(r"aggregate ([0-9.]+) tok/s .*?acceptance ([0-9.]+)%, tokens/step ([0-9.]+), ms/step ([0-9.]+)")


def load(d):
    rows = {}
    for f in sorted(pathlib.Path(d).glob("*.out")):
        lane, _, n = f.stem.rpartition("-")
        if not n.isdigit():
            continue
        waves = [dict(agg=float(m[0]), acc=float(m[1]), tps=float(m[2]), ms=float(m[3]))
                 for m in LINE.findall(f.read_text(encoding="utf-8", errors="replace"))]
        if waves:
            rows[(lane, int(n))] = dict(
                waves=len(waves), agg=statistics.median(w["agg"] for w in waves),
                acc=statistics.median(w["acc"] for w in waves), tps=statistics.median(w["tps"] for w in waves),
                ms=statistics.median(w["ms"] for w in waves), lo=min(w["ms"] for w in waves), hi=max(w["ms"] for w in waves))
    return rows


def main():
    blocks = [(a.split("=", 1)[0], a.split("=", 1)[1]) for a in sys.argv[1:] if "=" in a]
    if not blocks:
        print(__doc__)
        return 2
    data = [(name, d, load(d)) for name, d in blocks]
    for name, d, rows in data:
        print(f"== {name}  ({d}; {len(rows)} points)")
        print("lane         N  waves  aggregate  tokens/step  acceptance  ms/step   (min .. max)")
        for (lane, n) in sorted(rows, key=lambda k: (["code", "prose", "structured"].index(k[0]) if k[0] in ("code", "prose", "structured") else 9, k[1])):
            r = rows[(lane, n)]
            print(f"{lane:12s} {n:2d} {r['waves']:6d} {r['agg']:10.1f} {r['tps']:12.2f} {r['acc']:10.1f} % {r['ms']:8.1f}   ({r['lo']:.1f} .. {r['hi']:.1f})")
    if len(data) > 1:
        base = data[0][2]
        print(f"\n== ms a step against {data[0][0]}")
        print("lane         N  " + "".join(f"{name:>22s}" for name, _, _ in data[1:]))
        for key in sorted(base, key=lambda k: (["code", "prose", "structured"].index(k[0]) if k[0] in ("code", "prose", "structured") else 9, k[1])):
            cells = []
            for _, _, rows in data[1:]:
                r = rows.get(key)
                cells.append(f"{r['ms'] - base[key]['ms']:+9.1f} ({100 * (r['ms'] / base[key]['ms'] - 1):+5.1f} %)" if r else f"{'-':>22s}")
            print(f"{key[0]:12s} {key[1]:2d}  " + "".join(cells))
    return 0


if __name__ == "__main__":
    sys.exit(main())
