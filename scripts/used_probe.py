#!/usr/bin/env python3
# Repo copy of the rig's runs/nd/pub/used_probe.py (2026-12-06).
"""used_probe.py <tag> [reps] - how fast the server answers a fully cached
turn, and where the time goes (2026-12-06: a server that had served an hour
of test traffic answered such turns 7-27 % slower than a fresh boot).

Prompts (ab_batt's helpers, so the long one is the ladder's resend byte for
byte): tiny = a 12-token chat turn; mid = a 3,000-token text; long = ab_batt's
ladder prefix (about 77k tokens) + its 1,728-token tail. Each goes once
(cold) and then `reps` times again with max_tokens 2: everything but the last
token is then in the prefix cache. Per resend: hdr = to the response headers
(the API process has read the body, rendered the template, tokenized and
handed the prompt over), ttft = to the first token. Printed per prompt:
tokens, cached, hdr and ttft median / min / p90 in ms; then the server's own
request timers over the resend batch (deltas of the /metrics histograms):
engine time against client time. Also /tokenize of the long prompt x5 (the
API process alone). Lines start with "UP | ".
The key comes from the environment and goes into a header only.
Raw records: runs/nd/logs/used-probe-<tag>.json
"""
import json
import os
import re
import statistics
import sys
import time
import urllib.request

sys.path.insert(0, "/root/qwen38fn/tools")
import ab_batt  # noqa: E402

BASE = "http://127.0.0.1:8080"
KEY = os.environ["QWEN38FN_API_KEY"]
ab_batt._KEY = KEY  # its header helper then never reads the yml


def hdr():
    return {"Content-Type": "application/json", "Authorization": "Bearer " + KEY}


def metrics():
    with urllib.request.urlopen(urllib.request.Request(BASE + "/metrics", headers=hdr()), timeout=30) as r:
        return r.read().decode()


def timers(text):
    """{family: [sum, count]} of the request-time histograms."""
    out = {}
    for fam, kind, v in re.findall(r"^vllm:([a-z_]*time[a-z_]*)_(sum|count)\{[^}]*\} ([0-9.eE+-]+)", text, re.M):
        e = out.setdefault(fam, [0.0, 0.0])
        e[0 if kind == "sum" else 1] += float(v)
    return out


def q(xs, k):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(k * (len(xs) - 1))))]


def ms(xs):
    return f"{statistics.median(xs) * 1000:6.1f} / {min(xs) * 1000:6.1f} / {q(xs, 0.9) * 1000:6.1f}"


def tokenize_ms(text, k=5):
    body = {"model": ab_batt.MODEL, "prompt": text, "add_special_tokens": False}
    out = []
    for _ in range(k):
        t0 = time.time()
        req = urllib.request.Request(BASE + "/tokenize", data=json.dumps(body).encode("utf-8"), headers=hdr())
        with urllib.request.urlopen(req, timeout=600) as r:
            json.loads(r.read().decode("utf-8"))
        out.append(time.time() - t0)
    return out


def main():
    tag = sys.argv[1]
    reps = int(sys.argv[2]) if len(sys.argv) > 2 else 20
    ru = open(ab_batt.RU_BLOCK_PATH, encoding="utf-8").read()
    prefix = (ru + "\n\n") * 20 + "\n" + ab_batt.filler(36000, "PFX-0001")
    prompts = [
        ("tiny", "Reply with the single word OK."),
        ("mid", ab_batt.gen_text(3000, "used-probe-mid") + ab_batt.OK_TAIL),
        ("long", prefix + "\n\n" + ab_batt.gen_text(1728, "ladder-1728-0") + ab_batt.OK_TAIL),
    ]
    out = {"tag": tag, "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "reps": reps, "prompts": {}}
    print(f"UP | {tag}: {out['started']}, reps {reps}; hdr and ttft in ms: median / min / p90", flush=True)
    for name, text in prompts:
        cold = ab_batt.chat_stream(text, max_tokens=2)
        time.sleep(1.0)
        m0 = timers(metrics())
        rs = []
        for _ in range(reps):
            rs.append(ab_batt.chat_stream(text, max_tokens=2))
            time.sleep(0.25)
        m1 = timers(metrics())
        h = [r["t_hdr"] for r in rs if r["t_hdr"] is not None]
        t = [r["ttft"] for r in rs if r["ttft"] is not None]
        tot = [r["total"] for r in rs]
        cached = statistics.median(r["cached_tokens"] for r in rs)
        eng = {}
        for fam, (s1, c1) in m1.items():
            s0, c0 = m0.get(fam, (0.0, 0.0))
            if c1 - c0 > 0:
                eng[fam] = [round((s1 - s0) / (c1 - c0) * 1000, 1), int(c1 - c0)]
        out["prompts"][name] = {
            "prompt_tokens": rs[0]["prompt_tokens"],
            "cached_tokens": cached,
            "cold_ttft": cold["ttft"],
            "hdr": h,
            "ttft": t,
            "total": tot,
            "engine": eng,
        }
        print(
            f"UP | {name:4s}: tokens {rs[0]['prompt_tokens']:6d} cached {cached:6.0f} (cold ttft {cold['ttft']:.3f}s) | "
            f"hdr {ms(h)} | ttft {ms(t)} | total med {statistics.median(tot) * 1000:.1f}",
            flush=True,
        )
        print("UP |      server timers over the batch, ms per request: " + "; ".join(f"{k[5:] or k} {v[0]} (n={v[1]})" for k, v in sorted(eng.items())), flush=True)
        time.sleep(1.0)
    tk = tokenize_ms(prompts[2][1])
    out["tokenize_long"] = tk
    print(f"UP | /tokenize of the long prompt x{len(tk)}: median {statistics.median(tk) * 1000:.1f} ms, min {min(tk) * 1000:.1f}, max {max(tk) * 1000:.1f}", flush=True)
    path = f"/root/qwen38fn/runs/nd/logs/used-probe-{tag}.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f)
    print(f"UP | wrote {path}", flush=True)


main()
