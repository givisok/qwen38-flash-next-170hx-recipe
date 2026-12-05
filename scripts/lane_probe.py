#!/usr/bin/env python3
"""lane_probe.py <prose|code|structured> <N> [waves=3] - one sd_bench wave at a
time with the server's counters read before and after each wave: tokens
generated, draft rounds, accepted draft tokens. Says whether a lane's
aggregate moved because a step takes longer or because the drafts are
accepted less. Same requests as sd_bench (temperature 0, max_tokens 400);
the waves start after two idle seconds, unlike sd_bench's, which follow the
warmup request at once."""
import os, statistics, sys, threading, time, urllib.request

sys.path.insert(0, "/root/qwen38fn/tools")
import sd_bench as B

BASE = os.environ.get("QWEN38FN_BASE", "http://127.0.0.1:8080")
H = {"Authorization": "Bearer " + os.environ["QWEN38FN_API_KEY"]}
GEN, DRAFTS, ACCEPTED = ("vllm:generation_tokens_total", "vllm:spec_decode_num_drafts_total",
                         "vllm:spec_decode_num_accepted_tokens_total")
K = 4  # draft tokens per request per step (MTP-4)
lane, n = sys.argv[1], int(sys.argv[2])
waves = int(sys.argv[3]) if len(sys.argv) > 3 else 3

def metrics():
    req = urllib.request.Request(BASE + "/metrics", headers=H)
    with urllib.request.urlopen(req, timeout=30) as r:
        text = r.read().decode()
    out = {}
    for line in text.splitlines():
        if not line.startswith("vllm:") or line.startswith("#"):
            continue
        name, _, rest = line.partition(" ")
        if name.endswith("_bucket"):
            continue
        base, _, labels = name.partition("{")  # the name and its {labels} are one word
        out[(base, "{" + labels if labels else "")] = float(rest)
    return out

def pick(m, name):
    return sum(v for (k, _), v in m.items() if k == name)

prompts = {"prose": [B.PROSE] * n, "structured": [B.STRUCTURED] * n}.get(lane) or B.TASKS[:n]
B.warmup()
for w in range(waves):
    time.sleep(2)
    idle = metrics()
    out = [None] * n
    th = [threading.Thread(target=B.one, args=(p, 400, out, i)) for i, p in enumerate(prompts)]
    for t in th:
        t.start()
    for t in th:
        t.join()
    time.sleep(1.5)  # the counters are pulled by the stats loop, not pushed
    m = metrics()
    ok = [o for o in out if o and o["ok"]]
    win = max(o["t_last"] for o in ok) - min(o["t_first"] for o in ok)
    med = statistics.median(o["decode_tps"] for o in ok)
    agg = sum(o["decode_tokens"] for o in ok) / win
    lens = sorted(o["completion_tokens"] for o in ok)
    gen, dr = pick(m, GEN) - pick(idle, GEN), pick(m, DRAFTS) - pick(idle, DRAFTS)
    ac = pick(m, ACCEPTED) - pick(idle, ACCEPTED)
    more = ""
    if dr:
        more = (f" | steps/request {dr / n:.1f}, acceptance {ac / (K * dr):.1%}, tokens/step {gen / dr:.2f}, "
                f"ms/step {1000 * win * n / dr:.1f}")
    print(f"== {lane} N={n} wave {w + 1}: per-req median {med:.1f} tok/s | aggregate {agg:.1f} tok/s | "
          f"window {win:.2f} s | completion tokens {lens[0]}..{lens[-1]}{more}")
    sys.stdout.flush()
