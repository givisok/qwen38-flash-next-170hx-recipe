#!/usr/bin/env python3
"""w46-steps.py <name>=<draws dir> ... - the draws of offer 46 read from the
server's counters (every draw's summary.json, written by w46-mix.py from the
metrics around its windows): per K, the ms a step of the control window (pure
decode, K streams), the draft acceptance in it, and for a draw with a storm -
the cold prompt's tokens and time to first token, the decoders' rate before,
during and after it. Two or more directories are printed one after another.
Run it with python3 -I on a copy: the files are data from another machine."""
import json
import os
import sys


def load(d):
    rows = []
    for name in sorted(os.listdir(d)):
        if not (name.startswith("d") and name[1:].isdigit()):
            continue
        p = os.path.join(d, name, "summary.json")
        if not os.path.exists(p):
            rows.append((int(name[1:]), None))
            continue
        s = json.load(open(p))
        m = s["metrics"]
        k = s["k"]
        dc = m["c1"]["spec_decode_num_drafts_total"] - m["c0"]["spec_decode_num_drafts_total"]
        ac = m["c1"]["spec_decode_num_accepted_tokens_total"] - m["c0"]["spec_decode_num_accepted_tokens_total"]
        r = {"k": k, "ctl_steps": dc / k, "ctl_s": s["window_ctl_s"],
             "ctl_ms": 1000 * s["window_ctl_s"] / (dc / k) if dc else None,
             "ctl_acc": ac / (4 * dc) if dc else None}
        ds = m["s1"]["spec_decode_num_drafts_total"] - m["s0"]["spec_decode_num_drafts_total"]
        r["storm_steps"] = ds / k
        r["storm_ms"] = 1000 * s["window_storm_s"] / (ds / k) if ds else None
        r["storm_tokens"] = s["storm_prompt_tokens"]
        r["storm_ttft"] = s["storm_ttft_s"]
        r["storm_prefill"] = s["storm_prefill_tok_s"]
        r["storm_s"] = s["window_storm_s"]
        r["rates"] = s["decoder_rate_mean"]
        r["errs"] = (s["storm_error"], s["decoder_errors"])
        rows.append((k, r))
    return rows


def f(x, w=6, fmt="{:.1f}"):
    return (fmt.format(x)).rjust(w) if x is not None else "-".rjust(w)


def main():
    args = [a for a in sys.argv[1:] if "=" in a]
    if not args:
        print(__doc__)
        return 2
    for a in args:
        name, d = a.split("=", 1)
        print(f"== {name}  ({d})")
        print("  K   ctl ms/step  acceptance   | storm: prompt tok   ttft s   prefill tok/s   decoders tok/s before / during / after")
        for k, r in load(d):
            if r is None:
                print(f"  {k:<3d} (no summary.json)")
                continue
            rt = r["rates"] or {}
            storm = ""
            if r["storm_tokens"]:
                storm = (f" | {r['storm_tokens']:>11d}   {f(r['storm_ttft'], 6)}   {f(r['storm_prefill'], 9, '{:.0f}')}        "
                         f"{f(rt.get('A_pure_before'), 6)} / {f(rt.get('B_storm'), 6)} / {f(rt.get('C_after'), 6)}")
            print(f"  {r['k']:<3d} {f(r['ctl_ms'], 10)}   {f(r['ctl_acc'], 8, '{:.1%}')}  {storm}")
            if any(r["errs"]):
                print(f"      errors: {r['errs']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
