#!/usr/bin/env python3
# Repo copy of the rig's runs/nd/pub/dist_probe.py (2026-12-06).
"""dist_probe.py <tag> [tiny=100] [long=30] - the turnaround of a fully cached
turn as a distribution: tiny (19 tokens) and long (ab_batt's ladder prefix,
about 77k tokens) chat prompts resent back to back, the percentiles of the
time to the response headers and to the first token. A uniform shift and a
few long outliers are different illnesses; 20 resends cannot tell them
apart. Lines start with "DP | ". Raw: runs/nd/logs/dist-probe-<tag>.json.
The key comes from the environment and goes into a header only."""
import json
import os
import statistics
import sys
import time

sys.path.insert(0, "/root/qwen38fn/tools")
import ab_batt  # noqa: E402

ab_batt._KEY = os.environ["QWEN38FN_API_KEY"]


def pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(p * (len(xs) - 1))))]


def line(name, key, xs, n):
    ms = [x * 1000 for x in xs if x is not None]
    print(
        f"DP | {name:4s} {key:3s} n={len(ms):3d} p10 {pct(ms, 0.1):7.1f} p50 {pct(ms, 0.5):7.1f} p90 {pct(ms, 0.9):7.1f} "
        f"p99 {pct(ms, 0.99):7.1f} max {max(ms):7.1f} mean {statistics.mean(ms):7.1f} | over {pct(ms, 0.5) + 25:.0f} ms: {sum(1 for x in ms if x > pct(ms, 0.5) + 25)}",
        flush=True,
    )


def main():
    tag = sys.argv[1]
    n_tiny = int(sys.argv[2]) if len(sys.argv) > 2 else 100
    n_long = int(sys.argv[3]) if len(sys.argv) > 3 else 30
    ru = open(ab_batt.RU_BLOCK_PATH, encoding="utf-8").read()
    prefix = (ru + "\n\n") * 20 + "\n" + ab_batt.filler(36000, "PFX-0001")
    prompts = [
        ("tiny", "Reply with the single word OK.", n_tiny),
        ("long", prefix + "\n\n" + ab_batt.gen_text(1728, "ladder-1728-0") + ab_batt.OK_TAIL, n_long),
    ]
    out = {"tag": tag, "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    print(f"DP | {tag}: {out['started']}", flush=True)
    for name, text, k in prompts:
        ab_batt.chat_stream(text, max_tokens=2)  # the cold send: cached from here on
        time.sleep(1)
        rs = []
        for _ in range(k):
            rs.append(ab_batt.chat_stream(text, max_tokens=2))
            time.sleep(0.2)
        out[name] = {kk: [r[kk] for r in rs] for kk in ("hdr", "ttft", "total")}
        out[name]["cached"] = rs[0]["cached_tokens"]
        line(name, "hdr", out[name]["hdr"], k)
        line(name, "ttf", out[name]["ttft"], k)
    path = f"/root/qwen38fn/runs/nd/logs/dist-probe-{tag}.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f)
    print(f"DP | wrote {path}", flush=True)


main()
