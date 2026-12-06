#!/usr/bin/env python3
# Written for the PVE host's nvidia-smi log of 2026-12-06 (nvidia-smi --query-gpu=timestamp,index,utilization.gpu,utilization.memory,power.draw,temperature.gpu --format=csv,noheader,nounits -l 1).
"""gpuwin.py <nvidia-smi csv log> <HH:MM:SS from> <HH:MM:SS to> - the GPUs' utilisation second by second in a window (host local time), and the mean per GPU"""
import sys
from collections import defaultdict

rows = defaultdict(dict)
for ln in open(sys.argv[1], encoding="utf-8", errors="replace"):
    p = [x.strip() for x in ln.split(",")]
    if len(p) < 6 or "/" not in p[0]:
        continue
    t = p[0].split()[1]
    try:
        rows[t][int(p[1])] = (int(p[2]), int(p[3]), float(p[4]), int(p[5]))
    except ValueError:
        pass
a, b = sys.argv[2], sys.argv[3]
ts = sorted(t for t in rows if a <= t <= b)
gpus = sorted({g for t in ts for g in rows[t]})
print("time      " + " ".join(f"gpu{g}: util% mem% W  C " for g in gpus))
for t in ts:
    print(t + "  " + " ".join((lambda r: f"{r[0]:4d} {r[1]:3d} {r[2]:5.0f} {r[3]:2d}")(rows[t][g]) if g in rows[t] else "   -" for g in gpus))
n = len(ts)
for g in gpus:
    u = [rows[t][g][0] for t in ts if g in rows[t]]
    if u:
        print(f"gpu{g}: mean util {sum(u) / len(u):.1f} % over {len(u)} s; seconds at >= 90 %: {sum(1 for x in u if x >= 90)}, 50-89 %: {sum(1 for x in u if 50 <= x < 90)}, 20-49 %: {sum(1 for x in u if 20 <= x < 50)}, < 20 %: {sum(1 for x in u if x < 20)}")
