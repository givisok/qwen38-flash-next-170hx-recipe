#!/usr/bin/env python3
"""handoff.py <prod draws dir> <cand draws dir> : per K and window, the inter-stage hand-off of offer 46 in ms a step:
the first stage's wait at the PLE stream sync and its other host work; the later stages' wait for the previous stage and their host work.
Since 2026-12-11 (offer 49) w46-profile.py classes the sync (stage_host_rows) as blocked, so host_ms is the other host work as it is."""
import glob, json, os, subprocess, sys, tempfile
TOOL = os.path.dirname(os.path.abspath(__file__)) + "/w46-profile.py"
def prof(d, tag):
    if not glob.glob(os.path.join(d, f"raw_{tag}_*")):
        return None
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
        out = f.name
    subprocess.run([sys.executable if "python" in sys.executable else "python3", "-I", TOOL, "profile", d, tag, "0", out], capture_output=True)
    j = json.load(open(out)); os.unlink(out)
    return j
def leaf(w, pat): return sum(v for k, v in w["leaves"].items() if pat in k)
SYNC = "ngram_embedding.py:923)"; RECV = "recv (torch/distributed/distributed_c10d.py:3433)"; GSYNC = "synchronize (torch/cuda/streams.py:254)"
A, B = sys.argv[1], sys.argv[2]
for tag, ks in (("ctl", (1, 2, 4, 6, 8)), ("storm", (6, 8))):
    for k in ks:
        res = {}
        for name, d in (("prod", f"{A}/d{k}"), ("cand", f"{B}/d{k}")):
            j = prof(d, tag)
            if j is None:
                continue
            w = j["workers"]
            res[name] = (1000 * j["window_s"] / j["steps"], leaf(w[0], SYNC), w[0]["host_ms"],
                         leaf(w[1], RECV), w[1]["host_ms"], leaf(w[2], RECV), w[2]["host_ms"], leaf(w[2], GSYNC), j["window_s"])
        if len(res) < 2:
            continue
        print(f"== {tag} K={k}")
        print("         ms/step | stage 1: PLE-sync  other host | stage 2: waits for 1   host | stage 3: waits for 2   host  gpu-sync")
        for name, r in res.items():
            print(f"   {name:4s} {r[0]:8.1f} | {r[1]:13.2f} {r[2]:10.2f}    | {r[3]:13.2f} {r[4]:7.2f}   | {r[5]:13.2f} {r[6]:7.2f} {r[7]:8.2f}   [{r[8]:.1f} s, {r[0]*1 and ''}]")
