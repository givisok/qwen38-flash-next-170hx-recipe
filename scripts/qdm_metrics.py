#!/usr/bin/env python3
"""The server's spec-decode counters between two snapshots (#58449 trial,
runs/qsa-draft-meta-trial-20261130.txt). HTTP only, no restart.

  qdm_metrics.py snap <file>     write the counters
  qdm_metrics.py delta <a> <b>   one line for the window a -> b
  qdm_metrics.py running         the running-request gauge

A verification step is one draft round (vllm:spec_decode_num_drafts_total), so
ms/step = window / steps does not depend on how many tokens the drafts got
accepted, unlike tok/s. Needs QWEN38FN_API_KEY in the environment (source
/root/.qwen38fn_env).
"""
import json
import os
import re
import sys
import time
import urllib.request

BASE = "http://127.0.0.1:8080"
KEY = os.environ["QWEN38FN_API_KEY"]
FAMILIES = {
    "drafts": "vllm:spec_decode_num_drafts_total",
    "draft_tokens": "vllm:spec_decode_num_draft_tokens_total",
    "accepted": "vllm:spec_decode_num_accepted_tokens_total",
    "iters": "vllm:iteration_tokens_total_count",
    "gen_tokens": "vllm:generation_tokens_total",
    "prompt_tokens": "vllm:prompt_tokens_total",
}
LINE = re.compile(r"^([\w:]+)(\{[^}]*\})?\s+([-\d.eE+]+)$")


def scrape() -> tuple[dict, float]:
    req = urllib.request.Request(
        BASE + "/metrics", headers={"Authorization": "Bearer " + KEY}
    )
    text = urllib.request.urlopen(req, timeout=10).read().decode()
    out = {k: 0.0 for k in FAMILIES}
    running = 0.0
    for line in text.splitlines():
        m = LINE.match(line.strip())
        if not m:
            continue
        name, val = m.group(1), float(m.group(3))
        for k, fam in FAMILIES.items():
            if name == fam:
                out[k] += val
        if name == "vllm:num_requests_running":
            running = max(running, val)
    return out, running


def snap(path: str) -> None:
    counters, _ = scrape()
    counters["t"] = time.time()
    json.dump(counters, open(path, "w"))


def delta(a_path: str, b_path: str) -> str:
    a, b = json.load(open(a_path)), json.load(open(b_path))
    dt = b["t"] - a["t"]
    d = {k: b[k] - a[k] for k in FAMILIES}
    steps = d["drafts"]
    if steps <= 0 or dt <= 0:
        return f"dt={dt:.1f}s steps={steps:.0f} (no decode)"
    acc_len = (d["accepted"] + steps) / steps
    return (
        f"dt={dt:.1f}s steps={steps:.0f} {steps / dt:.1f} steps/s "
        f"{1000 * dt / steps:.2f} ms/step acc_len={acc_len:.2f} "
        f"out={d['gen_tokens'] / dt:.1f} tok/s prompt={d['prompt_tokens']:.0f} tok"
    )


def main() -> None:
    cmd = sys.argv[1]
    if cmd == "snap":
        snap(sys.argv[2])
    elif cmd == "delta":
        print(delta(sys.argv[2], sys.argv[3]))
    elif cmd == "running":
        print(f"{scrape()[1]:.0f}")
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
