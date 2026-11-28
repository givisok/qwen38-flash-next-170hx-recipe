#!/usr/bin/env python3
"""Logprob noise floor on the LIVE server (CT 101): same text, same config,
(a) resent as is, (b) the same tokens shifted by one position with a prefix
token. Chunk boundaries then fall elsewhere - the same kind of perturbation a
different max-num-batched-tokens causes - so (b) vs the battery run is the
stack's own sensitivity, to be read next to the cross-arm difference.

usage: python3 ab_logprob_control.py <tag>   -> /root/qwen38fn/runs/mnbt-ab/<tag>-logprob-control.json
"""
import json
import sys
import time

sys.path.insert(0, "/root/qwen38fn/tools")
import ab_batt as m  # noqa: E402


def lp_rows(text):
    d = m.post(
        "/v1/completions",
        {
            "model": m.MODEL,
            "prompt": text,
            "max_tokens": 1,
            "temperature": 0,
            "logprobs": 1,
            "prompt_logprobs": 2,
        },
        timeout=1800,
    )
    ids = m.tokenize_ids(text)
    pl = d["choices"][0].get("prompt_logprobs") or []
    rows, miss = [], 0
    for pos, entry in enumerate(pl):
        if not entry or pos >= len(ids):
            continue
        act = entry.get(str(ids[pos]))
        best = max(entry.items(), key=lambda kv: kv[1]["logprob"])
        if act is None:
            miss += 1
        rows.append([pos, ids[pos], act["logprob"] if act else None, int(best[0]), best[1]["logprob"]])
    det = (d.get("usage") or {}).get("prompt_tokens_details") or {}
    return ids, rows, d.get("usage", {}).get("prompt_tokens"), det.get("cached_tokens", 0), miss


def shift_prefix(text, ids):
    for p in ("\n", " ", "\t", " \n", "\n\n", "### ", "Note: "):
        pid = m.tokenize_ids(p + text)
        k = len(pid) - len(ids)
        if 0 < k < 6 and pid[k:] == ids:
            return p, k
    return None, None


tag = sys.argv[1]
m.wait_quiet()
out = {}
for n in (6000, 24000):
    text = m.gen_text(n, f"logprob-{n}")
    t0 = time.time()
    ids, rows0, pt0, c0, miss0 = lp_rows(text)
    print(
        f"~{n} resend : prompt_tokens={pt0} cached={c0} positions={len(rows0)} "
        f"actual-not-returned={miss0} in {time.time() - t0:.1f}s",
        flush=True,
    )
    p, k = shift_prefix(text, ids)
    if p is None:
        print(f"~{n} shift : no clean one-token prefix found", flush=True)
        rows1, pt1, c1, miss1 = [], None, None, None
    else:
        t0 = time.time()
        ids1, rows1, pt1, c1, miss1 = lp_rows(p + text)
        print(
            f"~{n} shift  : prefix={p!r} (+{k} tokens) prompt_tokens={pt1} cached={c1} "
            f"positions={len(rows1)} actual-not-returned={miss1} in {time.time() - t0:.1f}s",
            flush=True,
        )
    out[str(n)] = {"same": rows0, "shift_prefix": p, "shift_by": k, "shift": rows1}
    time.sleep(1)
path = f"/root/qwen38fn/runs/mnbt-ab/{tag}-logprob-control.json"
with open(path, "w", encoding="utf-8") as f:
    json.dump(out, f)
print(f"wrote {path}", flush=True)
