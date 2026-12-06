#!/usr/bin/env python3
# Repo copy of the rig's runs/nd/extra/nighttimeline.py (2026-12-06).
"""nighttimeline.py <ab_batt.json> ... - a turn ladder's resend and two tails
rep by rep with wall-clock times (UTC), the parallel turns and the cold
prefills: to see whether a slow arm was slow all along or only for a while."""
import json
import sys
import time


def ts(t):
    return time.strftime("%H:%M:%S", time.gmtime(t))


for path in sys.argv[1:]:
    d = json.load(open(path))
    print("==", path, "started", d.get("started"), "wall", round(d.get("wall_seconds", 0)), "s")
    lad = d.get("ladder", [])
    for rep in sorted({r["rep"] for r in lad}):
        rs = [r for r in lad if r["rep"] == rep]
        res = [r for r in rs if r["kind"] == "resend"]
        t652 = [r for r in rs if r["n"] == 250]
        t3456 = [r for r in rs if r["n"] == 3456]
        t20 = [r for r in rs if r["n"] == 20736]
        f = lambda x: "/".join("%.3f" % r["ttft"] for r in x)
        h = lambda x: "/".join("%.0f" % (r["t_hdr"] * 1000) for r in x)
        print(f"  rep {rep:+d} {ts(rs[0]['t0'])}-{ts(rs[-1]['t0'])} | resend ttft {f(res)} hdr(ms) {h(res)} | 652 {f(t652)} | 3456 {f(t3456)} | 20736 {f(t20)}")
    conc = [r for r in d.get("conc", []) if r.get("section") == "conc"]
    reps = {}
    for r in conc:
        reps.setdefault((r["n"], r["rep"]), []).append(r)
    for (n, rep), rr in sorted(reps.items()):
        print(f"  conc N={n} rep {rep} {ts(min(x['t0'] for x in rr))} max ttft {max(x['ttft'] for x in rr):.2f} agg {sum(x['prompt_tokens'] - x.get('cached_tokens', 0) for x in rr) / max(x['total'] for x in rr):.0f} tok/s")
    for r in d.get("cold", []):
        print(f"  cold {ts(r['t0'])} ~{r['n']:6d} ttft {r['ttft']:.3f} new {r['prompt_tokens'] - r.get('cached_tokens', 0)}")
