#!/usr/bin/env python3
# Written for the rig's runs/nd/w1chain*.status of 2026-12-06.
"""traj.py <w1chain.status> - the probes of the chain as one table: per probe
the request count, the two processes' RSS, the CPU clock, the pressure stalls
(avg10 of cpu / memory / io, "some"), and the cached-turn timings (hdr and
ttft medians in ms for the tiny / mid / long prompt, /tokenize of the long
one)."""
import re
import sys

rows = {}
order = []
cur = None
for ln in open(sys.argv[1], encoding="utf-8", errors="replace"):
    m = re.match(r"^\S+\s+  (\S+) \| (.*)$", ln.rstrip("\n"))
    if not m:
        continue
    tag, rest = m.groups()
    r = rows.setdefault(tag, {})
    if tag not in order:
        order.append(tag)
        r["tag"] = tag
    m2 = re.match(r"^(tiny|mid |long): tokens\s+(\d+) cached\s+(\d+).*?\| hdr\s+([\d.]+) /\s+([\d.]+) /\s+([\d.]+) \| ttft\s+([\d.]+) /\s+([\d.]+) /\s+([\d.]+)", rest)
    if m2:
        k = m2.group(1).strip()
        r[k] = (float(m2.group(4)), float(m2.group(7)), float(m2.group(5)), float(m2.group(6)), float(m2.group(8)), float(m2.group(9)))
        r["server_" + k] = rest.split("server timers")[-1][:0]
        continue
    m2 = re.match(r"^\s+server timers over the batch, ms per request: (.*)$", rest)
    if m2:
        for fam, v in re.findall(r"(?:st_)?([a-z_]+)_seconds ([\d.]+)", m2.group(1)):
            r.setdefault("srv", {})[fam] = float(v)
        continue
    m2 = re.match(r"/tokenize of the long prompt x5: median ([\d.]+) ms", rest)
    if m2:
        r["tok"] = float(m2.group(1))
        continue
    m2 = re.match(r"api pid (\d+): VmRSS:\s+(\d+) kB.*?Threads:\s+(\d+) \| engine pid (\d+): VmRSS:\s+(\d+) kB", rest)
    if m2:
        r["api"] = int(m2.group(2)) / 1048576
        r["thr"] = int(m2.group(3))
        r["eng"] = int(m2.group(5)) / 1048576
        continue
    m2 = re.match(r"cpu MHz: min (\d+) med (\d+) max (\d+); finished (\d+); PLE resident=\S+ \(([\d.]+)%\)", rest)
    if m2:
        r["mhz"] = int(m2.group(2))
        r["fin"] = int(m2.group(4))
        r["ple"] = float(m2.group(5))
        continue
    m2 = re.match(r"pressure: (.*)$", rest)
    if m2:
        vals = [float(x) for x in re.findall(r"avg10=([\d.]+)", m2.group(1))]
        r["psi"] = (vals[0], vals[2], vals[4]) if len(vals) >= 6 else (None, None, None)


def f(x, w=6):
    return f"{x:{w}.1f}" if isinstance(x, float) else f"{str(x):>{w}}"


print(f"{'probe':24s} {'reqs':>6s} {'apiGiB':>6s} {'thr':>4s} {'engGiB':>6s} {'MHz':>5s} {'psi cpu/mem/io':>16s} | {'tiny hdr/ttft':>14s} {'mid hdr/ttft':>14s} {'long hdr/ttft':>15s} {'tok ms':>7s} | srv prefill tiny/long")
for tag in order:
    r = rows[tag]
    if "long" not in r:
        continue
    t, m, l = r.get("tiny", (None,) * 6), r.get("mid", (None,) * 6), r.get("long", (None,) * 6)
    srv = r.get("srv", {})
    sp = f"{srv.get('prefill_time', float('nan')):.0f}"
    print(
        f"{tag:24s} {f(r.get('fin'))} {f(r.get('api'))} {f(r.get('thr'))} {f(r.get('eng'))} {f(r.get('mhz'))} "
        f"{'/'.join(f(x, 4) if x is not None else '  - ' for x in r.get('psi', (None,) * 3)):>16s} | "
        f"{f(t[0])}/{f(t[1])}   {f(m[0])}/{f(m[1])}   {f(l[0])}/{f(l[1])}    {f(r.get('tok'))} | {sp}/{float('nan') if 'prefill_time' not in srv else ''}"
    )
print("\nspread (median / min / p90) of the long prompt's hdr and ttft:")
for tag in order:
    r = rows[tag]
    if "long" in r:
        l = r["long"]
        print(f"  {tag:24s} hdr {l[0]:6.1f} / {l[2]:6.1f} / {l[3]:6.1f}   ttft {l[1]:6.1f} / {l[4]:6.1f} / {l[5]:6.1f}")
