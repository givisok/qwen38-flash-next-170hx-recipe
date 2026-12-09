#!/usr/bin/env python3
"""The speed and gate readings of fullchain.sh arms, side by side.

usage: python3 -I pphop_cmp.py <label>=<status file> [...]

Reads runs/nd/fullchain.status copies (the chain's own summary lines) and
prints, per arm: the N=1 lanes and the verification step (the conversation
part's six sd_bench runs: median and min-max), the battery, sd_bench 8,
N=16, cold TTFT, and the gates that must be identical between arms.
"""

import re
import statistics
import sys


def med(xs):
    xs = [x for x in xs if x is not None]
    return (statistics.median(xs), min(xs), max(xs)) if xs else (None, None, None)


def arm(path):
    t = {}
    try:
        lines = open(path, encoding="utf-8", errors="replace").read().splitlines()
    except OSError as e:
        return {"ERR": repr(e)}
    t["ERR"] = ""
    lane, step, acc, steps_s = [], [], [], []
    for line in lines:
        m = re.search(
            r"N=1 medians tok/s \(code prose structured\): "
            r"([\d.]+) ([\d.]+) ([\d.]+) \| dt=[\d.]+s steps=(\d+) ([\d.]+) steps/s "
            r"([\d.]+) ms/step acc_len=([\d.]+)",
            line,
        )
        if m:
            lane.append(tuple(float(m.group(i)) for i in (1, 2, 3)))
            steps_s.append(float(m.group(5)))
            step.append(float(m.group(6)))
            acc.append(float(m.group(7)))
    t["lanes"] = [med([l[i] for l in lane]) for i in range(3)] if lane else []
    t["step"] = med(step)
    t["acc"] = med(acc)
    t["steps_s"] = med(steps_s)
    b8 = [[], [], []]
    a8 = [[], [], []]
    lane8 = None
    for line in lines:
        m = re.search(r"=+ *(code|prose|structured) ==", line)
        if m:
            lane8 = {"code": 0, "prose": 1, "structured": 2}[m.group(1)]
        m = re.search(r"sd_bench 8 run \d: ([\d.]+) ([\d.]+) ([\d.]+) ([\d.]+) ([\d.]+) ([\d.]+)", line)
        if m:
            g = [float(m.group(i)) for i in range(1, 7)]
            b8[0].append(g[1])
            b8[1].append(g[3])
            b8[2].append(g[5])
    t["b8"] = [med(x) for x in b8]
    lane8 = None
    for line in lines:
        m = re.search(r"=+ *(code|prose|structured) ==", line)
        if m:
            lane8 = {"code": 0, "prose": 1, "structured": 2}[m.group(1)]
        m = re.search(r"=?8: per-req median [\d.]+ tok/s \| aggregate ([\d.]+) tok/s \| TTFT (\d+) ms", line)
        if m and lane8 is not None:
            a8[lane8].append(float(m.group(1)))
        m = re.search(r"battery acceptance: ([\d.]+)% \| emitted/step ([\d.]+)\|.*?aggregate ([\d.]+) tok/s \| acceptance ([\d.]+)% \| emitted/step ([\d.]+)", line)
        if m:
            t["battery"] = tuple(m.group(i) for i in range(1, 6))
            m2 = re.search(r"run0: TTFT ([\d.]+)s.*run1: TTFT ([\d.]+)s", line)
            t["batt_ttft"] = (m2.group(1), m2.group(2)) if m2 else None
        m = re.search(r"differ\s+(\d+)/(\d+)", line)
        if m and "probe rc=" in line:
            t["nd_differ"] = m.group(1) + "/" + m.group(2)
        m = re.search(r"needle queries passed: (\d+/\d+)", line)
        if m:
            t["needle"] = m.group(1)
        m = re.search(r"logprobs \d+, [\d.]+ s, sha256 ([0-9a-f]+)", line)
        if m:
            t["ref_sha"] = m.group(1)[:16]
        m = re.search(r"=== AGGREGATE: \d+ tok / [\d.]+s wall = ([\d.]+) tok/s", line)
        if m:
            t["n16"] = float(m.group(1))
        m = re.search(r"\| (p\d+k-[ab]): prompt_tokens=\d+ TTFT=([\d.]+)s -> ([\d.]+)k tok/s", line)
        if not m:
            m = re.search(r"D \| (p\d+k-[ab]): prompt_tokens=\d+ TTFT=([\d.]+)s -> ([\d.]+)k tok/s", line)
        if m:
            t.setdefault("cold", {})[m.group(1)] = (float(m.group(2)), float(m.group(3)))
        m = re.search(r"resume ok/hall/miss \((\d+), (\d+), (\d+)\) \| cold \((\d+), (\d+), (\d+)\)", line)
        if m:
            t["recall"] = ",".join(m.group(1, 2, 3)) + " | " + ",".join(m.group(4, 5, 6))
        m = re.search(r"errors in the log (\d+)", line)
        if m:
            t["errors"] = m.group(1)
        m = re.search(r"(urn|turn) 2: .*?ttft=([\d.]+)s", line)
        if m:
            t["turn2_ttft"] = float(m.group(2))
    t["a8"] = [med(x) for x in a8]
    return t


def fmt3(m, unit=""):
    if not m or m[0] is None:
        return "-"
    return f"{m[0]:.4g}{unit} ({m[1]:.4g}-{m[2]:.4g})"


def main():
    arms = []
    for arg in sys.argv[1:]:
        label, _, path = arg.partition("=")
        arms.append((label, arm(path)))
    rows = [("errors in the log", lambda t: t.get("errors", "-")),
            ("needle 1M", lambda t: t.get("needle", "-")),
            ("nd_probe run1 vs 2 differ", lambda t: t.get("nd_differ", "-")),
            ("reference logprob sha16", lambda t: t.get("ref_sha", "-")),
            ("recall ok/hall/miss res|cold", lambda t: t.get("recall", "-"))]
    rows += [(f"N=1 {n} tok/s", lambda t, i=i: fmt3(t["lanes"][i]) if t["lanes"] else "-")
             for i, n in enumerate(("code", "prose", "structured"))]
    rows += [("verification step ms", lambda t: fmt3(t["step"])),
             ("acc_len", lambda t: fmt3(t["acc"])),
             ("engine steps/s", lambda t: fmt3(t["steps_s"])),
             ("battery accept % / emitted", lambda t: f"{t['battery'][0]} / {t['battery'][1]}" if t.get("battery") else "-"),
             ("battery aggregate tok/s", lambda t: t["battery"][2] if t.get("battery") else "-"),
             ("battery 2nd acceptance %", lambda t: t["battery"][3] if t.get("battery") else "-"),
             ("battery TTFT 32k s", lambda t: "/".join(t["batt_ttft"]) if t.get("batt_ttft") else "-")]
    rows += [(f"sd_bench 8 {n} (B part)", lambda t, i=i: fmt3(t["b8"][i]))
             for i, n in enumerate(("code", "prose", "structured"))]
    rows += [("sd_bench 8 code agg (A part)", lambda t: fmt3(t["a8"][0])),
             ("sd_bench 8 prose agg (A part)", lambda t: fmt3(t["a8"][1])),
             ("sd_bench 8 struct agg (A part)", lambda t: fmt3(t["a8"][2])),
             ("N=16 aggregate tok/s", lambda t: t.get("n16", "-"))]
    rows += [(f"cold {key} TTFT s", lambda t, k=key: f"{t['cold'][k][0]:.2f}" if k in t.get("cold", {}) else "-")
             for key in ("p8k-a", "p8k-b", "p32k-a", "p32k-b", "p64k-a", "p64k-b", "p120k-a", "p120k-b", "p256k-a", "p256k-b")]
    rows.append(("turn 2 ttft s", lambda t: t.get("turn2_ttft", "-")))

    w = max([len(l) for l, _ in arms] + [len(str(fn(t))) for _, fn in rows for _, t in arms]) + 2
    names = [l for l, _ in arms]

    print(f"{'':<34}" + "".join(f"{n:>{w}}" for n in names))
    for title, fn in rows:
        print(f"{title:<34}" + "".join(f"{fn(t):>{w}}" for _, t in arms))


if __name__ == "__main__":
    main()
