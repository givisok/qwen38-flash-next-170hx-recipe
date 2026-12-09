#!/usr/bin/env python3
"""solo_table.py <label>=<mix_analyze control file> ... - the per-stage solo profile."""
import re
import sys

rows = []
for arg in sys.argv[1:]:
    label, _, path = arg.partition("=")
    t = {"label": label}
    sec = None
    for line in open(path, encoding="utf-8", errors="replace"):
        m = re.match(r"^steps: control (\d+) \(drafts/K\) in ([\d.]+) s = ([\d.]+) ms/step", line)
        if m:
            t["steps"], t["ms"] = int(m.group(1)), float(m.group(3))
        m = re.match(r"^######## Worker_PP(\d) \[(\w+)\]", line)
        if m:
            sec = f"PP{m.group(1)}" if m.group(2) == "control" else None
            continue
        if sec is None:
            continue
        m = re.match(r"^  blocked\s+[\d.]+% =\s+([\d.]+) ms/step", line)
        if m:
            t[sec + " blocked"] = float(m.group(1))
        m = re.match(r"^  host work\s+[\d.]+% =\s+([\d.]+) ms/step", line)
        if m:
            t[sec + " host"] = float(m.group(1))
        m = re.match(r"^\s+([\d.]+) ms/step\s+[\d.]+%\s+(stage_host_rows|recv|synchronize|sched_yield) \(", line)
        if m:
            name = {"recv": "recv (gloo metadata)"}.get(m.group(2), m.group(2))
            t.setdefault(sec + " " + name, 0.0)
            t[sec + " " + name] += float(m.group(1))
    rows.append(t)
keys = ["steps", "ms", "PP0 host", "PP0 stage_host_rows", "PP1 blocked", "PP1 recv (gloo metadata)", "PP1 host", "PP1 sched_yield",
        "PP2 blocked", "PP2 recv (gloo metadata)", "PP2 synchronize", "PP2 host"]
w = max([len(k) for k in keys] + [len(r["label"]) for r in rows]) + 2
print(f"{'':<30}" + "".join(f"{r['label']:>{w}}" for r in rows))
for k in keys:
    print(f"{k:<30}" + "".join(f"{(f'{r[k]:.2f}' if k in r else '-'):>{w}}" for r in rows))
