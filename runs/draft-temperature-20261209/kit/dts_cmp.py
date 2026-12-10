#!/usr/bin/env python3
"""dts_cmp.py <dir with the trial's files> - the arms of the draft-temperature
A/B side by side and the decision rule on them.

Reads, for each arm tag (dts-base, dts-p1, dts-s05, dts-s02, dts-base-fresh):
<tag>.status, <tag>-probe-n{1,8,16}.json, <tag>-dist.json and the battery's
runs/nd/speed-<tag>-<stamp>.out. The arms are what dts-arm.sh measured:
acceptance and decode speed under the agents' sampling (the probe), the
temperature-0 battery, the identity gates.

The rule (as announced before the trial): an arm is worth keeping when its
acceptance on the sampled traffic is at least +2.0 pp over both baselines,
its per-request decode speed there is not below the better baseline by more
than 0.5 % at N=1 and 1 % at N=8/16, and every gate holds. The distribution
gate's own verdict is printed by `draft_dist.py --compare`; here only whether
its file exists.
"""
import json
import re
import sys
from pathlib import Path

D = Path(sys.argv[1])
TAGS = ["dts-base", "dts-p1", "dts-s05", "dts-s02", "dts-base-fresh"]
NAME = {"dts-base": "A0 base", "dts-p1": "A1 p=1", "dts-s05": "A2 s=0.5", "dts-s02": "A3 s=0.2",
        "dts-base-fresh": "A0' base"}
LANES = ["code", "prose-en", "prose-ru", "reason", "agent", "structured"]


def status(tag):
    p = D / f"{tag}.status"
    return p.read_text(errors="replace") if p.exists() else ""


def probe(tag, n):
    p = D / f"{tag}-probe-n{n}.json"
    if not p.exists():
        return []
    try:
        return json.loads(p.read_text())["results"]
    except Exception:
        return []


def weighted(passes, key_num, key_den):
    a = sum((r["total"][key_num] or 0) for r in passes)
    b = sum((r["total"][key_den] or 0) for r in passes)
    return a / b if b else None


SD_LANES = ["code", "prose", "structured"]


def battery(tag):
    """The temperature-0 battery, runs/nd/speed-<tag>-<stamp>.out (pulled next
    to the status files). The status's mark line carries only the std_battery
    part: sd_bench prints a lane header and then `  N=1: ...` lines, which the
    arm's pattern does not match - so the numbers are read from the file."""
    rec = {"batt_acc": [], "solo": {}, "sd": {}}
    files = sorted(D.glob(f"speed-{tag}-*.out"))
    if not files:
        return rec
    txt = files[-1].read_text(errors="replace")
    rec["file"] = files[-1].name
    rec["over"] = bool(re.search(r"^over 20", txt, flags=re.M))
    m = re.search(r"battery acceptance: ([0-9.]+)% \| emitted/step ([0-9.]+)", txt)
    rec["solo_acc"] = (float(m.group(1)), float(m.group(2))) if m else None
    m = re.search(r"aggregate ([0-9]+) tok/s \| acceptance ([0-9.]+)% \| emitted/step ([0-9.]+)", txt)
    rec["n6"] = (int(m.group(1)), float(m.group(2)), float(m.group(3))) if m else None
    rec["batt_acc"] = [x for x in ((rec["solo_acc"] or (None,))[0], (rec["n6"] or (None, None))[1]) if x is not None]
    rec["solo"] = {l: (float(a), float(b)) for l, a, b in
                   re.findall(r"^  (\w+): \[([0-9.]+), ([0-9.]+)\] median", txt, flags=re.M)}
    rec["cold_ttft"] = [float(x) for x in re.findall(r"TTFT ([0-9.]+)s \| ~prefill", txt)]
    m = re.search(r"byte-identical: (True|False)", txt)
    rec["byte_identical"] = m.group(1) if m else None
    blocks = re.split(r"^== (\w+) ==$", txt, flags=re.M)
    for i in range(1, len(blocks) - 1, 2):
        lane, body = blocks[i], blocks[i + 1]
        for n, a, b in re.findall(r"^  N=(\d+): per-req median ([0-9.]+) tok/s \| aggregate ([0-9.]+) tok/s", body, flags=re.M):
            rec["sd"].setdefault(int(n), {})[lane] = (float(a), float(b))
    for n in rec["sd"]:
        rec[f"sd{n}"] = [rec["sd"][n][l][0] for l in SD_LANES if l in rec["sd"][n]]      # per-request medians
        rec[f"sd{n}agg"] = [rec["sd"][n][l][1] for l in SD_LANES if l in rec["sd"][n]]  # aggregates
    return rec


def arms():
    out = {}
    for t in TAGS:
        s = status(t)
        if not s:
            continue
        rec = {"tag": t, "name": NAME[t]}
        m = re.search(r"sha256 ([0-9a-f]{16})", s)
        rec["sha"] = m.group(1) if m else None
        m = re.search(r"differ\s+(\d+)/(\d+)", s)
        rec["nd"] = f"{m.group(1)}/{m.group(2)}" if m else None
        m = re.search(r"needle queries passed: (\d+)/(\d+)", s)
        rec["needle"] = f"{m.group(1)}/{m.group(2)}" if m else None
        m = re.search(r"ARM (DONE|FAILED)[^;]*; HTTP (\d+); restarts (\d+)(?:; errors in the log (\d+))?", s)
        rec["end"] = m.group(1) if m else "(running or cut)"
        rec["restarts"] = int(m.group(3)) if m else None
        rec["errors"] = int(m.group(4)) if (m and m.group(4)) else None
        rec["foreign_lines"] = len(re.findall(r"^.*FOREIGN", s, flags=re.M))
        rec["rc_fail"] = len(re.findall(r"step [a-z0-9-]+: rc=[1-9]", s))
        rec.update(battery(t))
        rec["storm"] = [l.split("  storm ", 1)[1][:150] for l in s.splitlines() if "  storm " in l]
        for n in (1, 8, 16):
            ps = probe(t, n)
            r = {}
            r["acc"] = weighted(ps, "accepted", "drafts")
            r["tok_step"] = (sum(x["total"]["tokens"] for x in ps) / sum(x["total"]["drafts"] / 4 for x in ps)) if ps else None
            r["tps"] = (sum(x["total"]["decode_tps_mean"] or 0 for x in ps) / len(ps)) if ps else None
            r["foreign"] = sum(x["total"]["foreign"] for x in ps)
            r["errors"] = sum(x["total"]["errors"] for x in ps)
            r["tokens"] = sum(x["total"]["tokens"] for x in ps)
            r["drafts"] = sum(x["total"]["drafts"] for x in ps)
            lanes = {}
            for x in ps:
                for l in x["lanes"]:
                    lanes.setdefault(l["lane"], []).append(l)
            r["lanes"] = {}
            for k, v in lanes.items():
                dw = sum(l["draft_tokens"] or 0 for l in v)
                r["lanes"][k] = {
                    "acc": sum((l["acceptance"] or 0) * (l["draft_tokens"] or 0) for l in v) / dw if dw else None,
                    "tps": sum(l["decode_tps_median"] or 0 for l in v) / len(v),
                    "tok_step": sum(l["tokens_per_step"] or 0 for l in v) / len(v),
                    "ms_step": (sum(l["ms_per_step"] or 0 for l in v) / len(v)) if v[0].get("ms_per_step") is not None else None,
                }
            r["passes"] = len(ps)
            # the per-position acceptance over the lanes: by the lane's draft rounds
            sw = sum(l["steps"] or 0 for v in lanes.values() for l in v)
            r["per_pos"] = [(sum((l["per_pos"] or [0] * 4)[i] * (l["steps"] or 0) for v in lanes.values() for l in v) / sw)
                            if sw else None for i in range(4)]
            # the time-weighted per-request speed: all the tokens over the summed decode time of the lanes
            dt = sum((l["tokens"] or 0) / l["decode_tps_median"] for v in lanes.values() for l in v if l["decode_tps_median"])
            r["tps_tw"] = (sum(l["tokens"] or 0 for v in lanes.values() for l in v) / dt) if dt else None
            rec[f"n{n}"] = r
        # the acceptance over the three concurrency levels together, by draft tokens
        num = sum((rec[f"n{n}"]["acc"] or 0) * (rec[f"n{n}"]["drafts"] or 0) for n in (1, 8, 16))
        den = sum(rec[f"n{n}"]["drafts"] or 0 for n in (1, 8, 16))
        rec["acc_all"] = num / den if den else None
        rec["dist"] = (D / f"{t}-dist.json").exists()
        out[t] = rec
    return out


def f(x, fmt="{:.1f}"):
    return "   -  " if x is None else fmt.format(x)


def main():
    A = arms()
    order = [t for t in TAGS if t in A]
    if not order:
        print("no arm status files in", D)
        return
    w = max(len(NAME[t]) for t in order)
    print(f"{'arm':<{w}}  {'end':<12} {'sha':<17} {'nd':<8} {'needle':<7} {'restarts':>8} {'errors':>6} {'FOREIGN':>7} {'rc≠0':>4}")
    for t in order:
        r = A[t]
        print(f"{r['name']:<{w}}  {r['end']:<12} {r['sha'] or '-':<17} {r['nd'] or '-':<8} {r['needle'] or '-':<7} "
              f"{str(r['restarts'] if r['restarts'] is not None else '-'):>8} {str(r['errors'] if r['errors'] is not None else '-'):>6} "
              f"{r['foreign_lines']:>7} {r['rc_fail']:>4}")
    print("\nsampled traffic, the agents' sampling (acceptance of the draft tokens; tokens a step; per-request decode tok/s = the mean of the lane medians)")
    print(f"{'arm':<{w}}  {'N=1 acc':>8} {'tok/step':>8} {'tok/s':>7} {'pass':>4} | {'N=8 acc':>8} {'tok/s':>7} {'pass':>4} | {'N=16 acc':>9} {'tok/s':>7} | {'all acc':>8} {'for.lanes':>8}")
    for t in order:
        r = A[t]
        a, b, c = r["n1"], r["n8"], r["n16"]
        print(f"{r['name']:<{w}}  {100 * (a['acc'] or 0):7.1f}% {f(a['tok_step'], '{:8.2f}')} {f(a['tps'], '{:7.1f}')} {a['passes']:>4} | "
              f"{100 * (b['acc'] or 0):7.1f}% {f(b['tps'], '{:7.1f}')} {b['passes']:>4} | {100 * (c['acc'] or 0):8.1f}% {f(c['tps'], '{:7.1f}')} | "
              f"{100 * (r['acc_all'] or 0):7.1f}% {a['foreign'] + b['foreign'] + c['foreign']:>8}")
    for n in (1, 8, 16):
        L_ = [A[t][f"n{n}"]["lanes"] for t in order]
        if not any(L_):
            continue
        print(f"\nN={n}, by lane: acceptance, % of the draft tokens")
        print(f"{'arm':<{w}}  " + "".join(f"{l:<12}" for l in LANES) + f"{'ALL':>7}   per position 0/1/2/3, % (all lanes)")
        for t, L in zip(order, L_):
            r = A[t][f"n{n}"]
            pp = r.get("per_pos") or [None] * 4
            print(f"{A[t]['name']:<{w}}  " + "".join(f"{100 * L[l]['acc']:11.1f} " if l in L else f"{'-':>12}" for l in LANES)
                  + f"{100 * (r['acc'] or 0):6.1f}   " + " ".join("-" if x is None else f"{100 * x:.0f}" for x in pp))
        print(f"N={n}, by lane: per-request decode tok/s (the lane medians, the mean over passes)")
        for t, L in zip(order, L_):
            r = A[t][f"n{n}"]
            print(f"{A[t]['name']:<{w}}  " + "".join(f"{L[l]['tps']:11.1f} " if l in L else f"{'-':>12}" for l in LANES)
                  + f"{(r['tps'] or 0):6.1f}   time-weighted {f(r['tps_tw'], '{:.1f}')}")
        if n == 1:
            print("N=1, by lane: ms per verification step / tokens a step")
            for t, L in zip(order, L_):
                print(f"{A[t]['name']:<{w}}  " + "".join(
                    f"{L[l]['ms_step']:5.1f}/{L[l]['tok_step']:.2f}" if l in L else f"{'-':>12}" for l in LANES))
    print("\ntemperature 0 (the battery's file: solo py/rust/edit/sql tok/s, its acceptance % solo and N=6, N=6 aggregate tok/s, sd_bench N=1 and N=4 per-request medians, N=8 per-request and aggregate tok/s; code prose structured)")
    for t in order:
        r = A[t]
        if r.get("file"):
            so = r["solo"]
            print(f"{r['name']:<{w}}  solo {' '.join(f'{so[k][1]:.0f}' for k in ('py', 'rust', 'edit', 'sql') if k in so) or '-'} | acceptance "
                  f"{' '.join(f'{x:.1f}' for x in r['batt_acc'])} | N=6 {(r['n6'] or (0, 0, 0))[0]} tok/s {(r['n6'] or (0, 0, 0))[2]:.2f} tok/step | "
                  f"cold TTFT {'/'.join(f'{x:.2f}' for x in r['cold_ttft']) or '-'} s | greedy x2 byte-identical {r['byte_identical']}")
            print(f"{'':<{w}}  sd_bench N=1 {' '.join(f'{x:.1f}' for x in r.get('sd1', [])) or '-'} | N=4 {' '.join(f'{x:.1f}' for x in r.get('sd4', [])) or '-'} | "
                  f"N=8 per-req {' '.join(f'{x:.1f}' for x in r.get('sd8', [])) or '-'} aggregate {' '.join(f'{x:.0f}' for x in r.get('sd8agg', [])) or '-'}"
                  f"{'' if r.get('over') else '  [the battery file is NOT complete]'} | distribution gate {'measured' if r['dist'] else 'NOT measured'}")
        else:
            print(f"{r['name']:<{w}}  no battery file pulled")
    for t in order:
        for l in A[t]["storm"]:
            print(f"storm {A[t]['name']}: {l}")
    bases = [A[t] for t in ("dts-base", "dts-base-fresh") if t in A]
    if bases:
        print(f"\nbaselines: acceptance over N=1/8/16 " + ", ".join(f"{b['name']} {100 * b['acc_all']:.1f}%" for b in bases) +
              "; N=1 tok/s " + ", ".join(f"{b['name']} {b['n1']['tps']:.1f}" for b in bases))
    ref_sha = "882fad510bc0d6c3"
    for t in ("dts-p1", "dts-s05", "dts-s02"):
        if t not in A or not bases:
            continue
        r = A[t]
        why = []
        acc = r["acc_all"]
        gain = 100 * (acc - max(b["acc_all"] for b in bases)) if acc is not None else None
        if gain is None or gain < 2.0:
            why.append(f"acceptance {f(gain, '{:+.1f}')} pp over the better baseline (needs ≥ +2.0)")
        # the speed by the announced measure (the mean of the lane medians); the time-weighted one is printed beside
        for n, tol in ((1, 0.005), (8, 0.01), (16, 0.01)):
            for key, what in (("tps", "per-request tok/s"), ("tps_tw", "per-request tok/s, time-weighted")):
                bs = [b[f"n{n}"][key] for b in bases if b[f"n{n}"][key]]
                x = r[f"n{n}"][key]
                if bs and (x is None or x < max(bs) * (1 - tol)):
                    why.append(f"N={n} {what} below the better baseline −{tol:.1%}" + ("" if key == "tps" else " [beside]"))
        if r["sha"] != ref_sha:
            why.append(f"logprob sha {r['sha']} ≠ {ref_sha}")
        if r["nd"] not in (None, "0/862"):
            why.append(f"nd_probe {r['nd']}")
        if r["needle"] not in (None, "18/18"):
            why.append(f"needle {r['needle']}")
        if r["restarts"] not in (None, 0):
            why.append(f"restarts {r['restarts']}")
        if r["errors"] not in (None, 0):
            why.append(f"errors in the log {r['errors']}")
        if r["foreign_lines"] or r["rc_fail"]:
            why.append(f"FOREIGN lines {r['foreign_lines'], } steps with rc≠0 {r['rc_fail']}")
        if r["end"] != "DONE":
            why.append(f"the arm {r['end']}")
        if r["batt_acc"] and bases and all(b["batt_acc"] for b in bases):
            for i, what in enumerate(("solo", "N=6")):
                mb = sum(b["batt_acc"][i] for b in bases) / len(bases)
                if abs(r["batt_acc"][i] - mb) > 1.5:
                    why.append(f"the battery's {what} acceptance {r['batt_acc'][i]} against the baselines' mean {mb:.1f} (±1.5)")
        # sd_bench at temperature 0: in its bands = within the boot-to-boot noise against the baselines' mean
        for key, tol, what in (("sd1", 0.03, "N=1 per-request"), ("sd8agg", 0.05, "N=8 aggregate")):
            vals = r.get(key) or []
            if len(vals) == 3 and bases and all(len(b.get(key) or []) == 3 for b in bases):
                for i, lane in enumerate(SD_LANES):
                    mb = sum(b[key][i] for b in bases) / len(bases)
                    if abs(vals[i] - mb) > mb * tol:
                        why.append(f"sd_bench {what} {lane} {vals[i]:.1f} against the baselines' mean {mb:.1f} (±{tol:.0%})")
        if r.get("byte_identical") is False:
            why.append("the battery's greedy x2 is not byte-identical")
        if not r["dist"]:
            why.append("the distribution gate was not measured")
        fl = sum(r[f"n{n}"]["foreign"] for n in (1, 8, 16))
        print(f"\n{r['name']}: {'WORTH KEEPING by the rule (read the distribution gate and the sd_bench lanes beside)' if not why else 'NOT kept: ' + '; '.join(why)}"
              + (f"  [probe lanes a foreign request ran through: {fl}]" if fl else ""))


if __name__ == "__main__":
    main()
