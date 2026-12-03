#!/usr/bin/env python3
"""Set summary.json "k" of a storm-probe draw from the decoders alive in each window.

usage: mix_k.py <draw dir> <ctl|storm>
Writes a copy of the draw dir (raw files + summary.json + decoders.json) under
<draw dir>/../k-<ctl|storm>/ with k = decoders whose rate is > 0 in that window.
"""
import json, os, shutil, sys

d, which = sys.argv[1], sys.argv[2]
s = json.load(open(os.path.join(d, "summary.json")))
rates = s["decoder_rates_tok_s"]["A_pure_before" if which == "ctl" else "B_storm"]
k = sum(1 for r in rates if r > 0)
if which == "storm":
    # the storm window's own ends: a decoder that stopped early in it still
    # counted drafts for part of it; take the running count at s1 as a floor
    s1 = s["metrics"].get("s1", {}).get("running")
    if s1 is not None:
        k = max(k, int(s1))
out = os.path.join(os.path.dirname(d.rstrip("/")), f"k-{which}")
shutil.rmtree(out, ignore_errors=True)
os.makedirs(out)
for f in os.listdir(d):
    if f.endswith(".txt") or f in ("summary.json", "decoders.json"):
        shutil.copy(os.path.join(d, f), os.path.join(out, f))
s["k"] = k
json.dump(s, open(os.path.join(out, "summary.json"), "w"))
print(f"{d}: window {which}: k={k} (rates {[round(r) for r in rates]}, running s1={s['metrics'].get('s1', {}).get('running')}) -> {out}")
