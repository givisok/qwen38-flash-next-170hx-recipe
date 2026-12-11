#!/usr/bin/env python3
"""lanes-table.py - the lane points of the night: production's passes (the medians of three
waves each) as a range, against the candidate without the fix and with it.
  lanes-table.py <the record's data directory>   (the lane tables of
  production-passes/ and window3-fixed/ inside it)"""
import re, pathlib, sys
rec = pathlib.Path(sys.argv[1])
root = rec / "production-passes"
def load(path):
    d = {}
    for l in open(path, errors="replace"):
        m = re.match(r"^(code|prose|structured)\s+(\d)\s+(\d)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+) %\s+([\d.]+)\s+\(([\d.]+) \.\. ([\d.]+)\)", l)
        if m:
            d[(m.group(1), int(m.group(2)))] = (float(m.group(7)), float(m.group(8)), float(m.group(9)), float(m.group(4)))
    return d
names = {"unfixed": "unfixed-window2-of-offer-46.lane.log", "fixed": "lane.log"}
P = sorted(p for p in root.glob("[A-F]-boot*.lane.log"))
prods = [load(p) for p in P]
C = load(root / names["unfixed"]); F = load(rec / "window3-fixed" / names["fixed"])
print(f"production's passes: {', '.join(p.name.split('.')[0] for p in P)}")
print("lane          N | production: medians (min .. max), the waves' extremes, the aggregate | no fix | fixed")
for key in sorted(prods[0], key=lambda k: (["code", "prose", "structured"].index(k[0]), k[1])):
    med = [p[key][0] for p in prods]
    lo = min(p[key][1] for p in prods); hi = max(p[key][2] for p in prods)
    agg = [p[key][3] for p in prods]
    where = "inside" if min(med) - 0.05 <= F[key][0] <= max(med) + 0.05 else ("below (faster)" if F[key][0] < min(med) else "ABOVE (slower)")
    print(f"{key[0]:12s} {key[1]} | {min(med):5.1f} .. {max(med):5.1f}  (waves {lo:5.1f} .. {hi:5.1f}; agg {min(agg):5.0f}..{max(agg):5.0f}) | {C[key][0]:5.1f} | {F[key][0]:5.1f}  {where}")
