#!/usr/bin/env python3
"""The two arms of the #58449 trial side by side (runs/qsa-draft-meta-trial-20261130.txt).

  qdm_compare.py <base tag> <trial tag>        (inside CT 101)

Reads /root/qwen38fn/runs/nd/<tag>.status (written by qdm-arm.sh), the raw
py-spy samples of the last stage's worker (qdm_pyspy_report.py, run here on
both files so the two arms get the same report) and the nd_probe JSON of both
tags (/root/qwen38fn/runs/ssm-ab/<tag>.json): per sd_bench run the three
solo-decode medians and the server's own numbers for the same window
(verification steps, ms per step, mean acceptance length), their medians over
the runs, the worker's py-spy shares with the milliseconds per verification
step they stand for, and whether the probe's prompt logprobs are bit-identical
across the two builds (the target's prefill is not touched by the PR, so they
must be).
"""
import json
import re
import statistics
import subprocess
import sys

ND = "/root/qwen38fn/runs/nd"
SSM = "/root/qwen38fn/runs/ssm-ab"

RUN = re.compile(
    r"sd_bench (\d) rc=(\d+) N=1 medians tok/s \(code prose structured\): "
    r"([\d.]+) ([\d.]+) ([\d.]+) *\| dt=([\d.]+)s steps=(\d+) ([\d.]+) steps/s "
    r"([\d.]+) ms/step acc_len=([\d.]+) out=([\d.]+) tok/s"
)
FN = re.compile(r"^([A-Za-z_]+): (\d+) \(([\d.]+) %, (\d+) ms\)$")

SPY = ("propose", "num_draft_steps", "_multi_step_decode", "_build_uniform_attn_metadata",
       "_run_fused_multi_step_decode", "_fused_multi_step_decode", "build_attn_metadata")


def read(tag):
    d = {"tag": tag, "runs": [], "spy": {}, "lines": []}
    text = open(f"{ND}/{tag}.status").read()
    for line in text.splitlines():
        d["lines"].append(line)
        m = RUN.search(line)
        if m:
            d["runs"].append(
                dict(
                    rc=int(m.group(2)), code=float(m.group(3)), prose=float(m.group(4)),
                    structured=float(m.group(5)), steps=int(m.group(7)),
                    ms=float(m.group(9)), acc=float(m.group(10)), out=float(m.group(11)),
                )
            )
        m = re.search(r"KV pool: GPU KV cache size: ([\d,]+) tokens", line)
        if m:
            d["pool"] = int(m.group(1).replace(",", ""))
        m = re.search(r"qsa_indexer bind: (\S*)", line)
        if m:
            d["bind"] = m.group(1) or "(none)"
        for key in ("nd_probe", "needle_1m"):
            if f"{key} rc=" in line:
                d[key] = line.split(" ", 2)[2][:230]
    m = re.search(r"pids: PP0=(\d+) PP2=(\d+)", text)
    if m:
        out = subprocess.run(
            [sys.executable, f"{ND}/qdm_pyspy_report.py", f"{ND}/{tag}.pyspy-{m.group(2)}.raw"],
            capture_output=True, text=True, check=False,
        ).stdout
        for line in out.splitlines():
            f = FN.match(line.strip())
            if f:
                d["spy"][f.group(1)] = (int(f.group(2)), float(f.group(3)), float(f.group(4)))
            if line.startswith("samples "):
                d["spy"]["_samples"] = int(line.split()[1])
    m = re.search(r"py-spy window: (.*) \| dt=([\d.]+)s steps=(\d+) ", text)
    if m:
        d["spy_steps"] = int(m.group(3))
        d["load"] = m.group(1)
    return d


def med(vals):
    return statistics.median(vals) if vals else float("nan")


def main():
    a, b = read(sys.argv[1]), read(sys.argv[2])
    print(f"base  {a['tag']}  pool {a.get('pool', 0):,}  bind {a.get('bind')}")
    print(f"trial {b['tag']}  pool {b.get('pool', 0):,}  bind {b.get('bind')}")
    print("\nsd_bench N=1 per run: code / prose / structured tok/s | ms per step | acc len | steps")
    for i in range(max(len(a["runs"]), len(b["runs"]))):
        for label, d in (("base ", a), ("trial", b)):
            if i < len(d["runs"]):
                x = d["runs"][i]
                print(
                    f"  {i + 1} {label} {x['code']:6.1f} {x['prose']:6.1f} {x['structured']:6.1f} | "
                    f"{x['ms']:5.2f} | {x['acc']:.2f} | {x['steps']}{'  rc=' + str(x['rc']) if x['rc'] else ''}"
                )
    print("\nmedians of the runs:")
    for k, label, unit in (
        ("code", "solo decode, code", "tok/s"), ("prose", "solo decode, prose", "tok/s"),
        ("structured", "solo decode, structured", "tok/s"), ("ms", "ms per verification step", "ms"),
        ("acc", "mean acceptance length", ""), ("out", "output, all prompts of a run", "tok/s"),
    ):
        x, y = med([r[k] for r in a["runs"]]), med([r[k] for r in b["runs"]])
        print(f"  {label:32s} {x:9.2f} -> {y:9.2f} {unit:6s} {100 * (y / x - 1):+.1f} %")
    print("\nlast stage's worker under one 6000-token request (py-spy, 100 Hz):")
    for fn in SPY:
        row = []
        for d in (a, b):
            if fn in d["spy"]:
                n, pct, ms = d["spy"][fn]
                row.append(f"{pct:5.1f} % {ms:5.0f} ms {ms / d.get('spy_steps', 1):6.3f} ms/step")
            else:
                row.append(" " * 34)
        print(f"  {fn:32s} base {row[0]}   trial {row[1]}")
    for label, d in (("base", a), ("trial", b)):
        print(f"  {label}: samples {d['spy'].get('_samples')}, steps in the window "
              f"{d.get('spy_steps')}, load: {d.get('load', '')[:100]}")
    for k in ("nd_probe", "needle_1m"):
        for d in (a, b):
            if k in d:
                print(f"  {d['tag']}: {k} {d[k]}")
    try:
        ja = json.load(open(f"{SSM}/{a['tag']}.json"))["results"]["shape"]
        jb = json.load(open(f"{SSM}/{b['tag']}.json"))["results"]["shape"]
    except Exception as e:  # noqa: BLE001
        print(f"probe JSON: {e!r}")
        return
    tot = same = 0
    for ra, rb in zip(ja, jb):
        eq = 0
        n = 0
        # one position per run is NaN (the probe skips it too): NaN equals NaN
        for la, lb in zip(ra["lp"], rb["lp"]):
            n += len(la)
            eq += sum(1 for x, y in zip(la, lb) if x == y or (x != x and y != y))
        t_eq = sum(1 for ta, tb in zip(ra["top1"], rb["top1"]) for x, y in zip(ta, tb) if x == y)
        t_n = sum(len(t) for t in ra["top1"])
        tot += n
        same += eq
        print(f"  prompt logprobs {ra['name']:8s}: {eq}/{n} positions equal, "
              f"top-1 {t_eq}/{t_n} equal ({len(ra['lp'])} runs each)")
    print(f"prompt logprobs across builds: {same}/{tot} positions equal")


if __name__ == "__main__":
    main()
