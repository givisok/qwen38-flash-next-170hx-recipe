#!/usr/bin/env python3
"""Decode speed and MTP acceptance on a resumed turn (live server).

Turn 1 writes a long answer (crosses block boundaries). Turn 2 asks for another
long answer and is sent three times on identical tokens: resume (lands on the
decode boundary), cold (salted, full prefill) and cold again. Decode tok/s is
usage based: (completion_tokens - 1) / (last chunk - first chunk). MTP
acceptance comes from the server's spec-decode counters around each request.

usage: python3 ab_resume_decode.py <tag> [conversations] [min_words]
"""
import json
import re
import sys
import time
import urllib.request

sys.path.insert(0, "/root/qwen38fn/tools")
import ab_batt as m  # noqa: E402
from ab_recall import TOPICS, chat  # noqa: E402

tag = sys.argv[1] if len(sys.argv) > 1 else "resdec"
n_convs = int(sys.argv[2]) if len(sys.argv) > 2 else 6
min_words = int(sys.argv[3]) if len(sys.argv) > 3 else 2500


def spec_counters():
    txt = m.get("/metrics").decode()
    out = {}
    for name in (
        "vllm:spec_decode_num_draft_tokens_total",
        "vllm:spec_decode_num_accepted_tokens_total",
        "vllm:spec_decode_num_drafts_total",
    ):
        out[name] = sum(float(l.rsplit(" ", 1)[1]) for l in txt.splitlines() if l.startswith(name + "{"))
    return out


Q_LONG = (
    "Without repeating yourself, write a follow-up piece of about 600 words (plain paragraphs) that "
    "expands the single most important argument of your previous answer with concrete examples."
)

m.wait_quiet()
rows = []
print(f"== {tag}: decode speed + MTP acceptance on turn 2 (resume vs cold vs cold2), {n_convs} conversations", flush=True)
print("  conv | reply1 tok | landing cached / seq_end | decode tok/s resume / cold / cold2 | tok per step resume / cold / cold2 | ttft resume/cold", flush=True)
for i in range(n_convs):
    msgs = [
        {
            "role": "user",
            "content": (
                f"[session {tag}-{i}] Write a long, well-structured technical report (at least {min_words} words, "
                "plain paragraphs, no markdown headings) about " + TOPICS[i % len(TOPICS)] + "."
            ),
        }
    ]
    r1 = chat(msgs, 7000)
    assistant = {"role": "assistant", "content": r1["text"]}
    if r1["reasoning"]:
        assistant["reasoning_content"] = r1["reasoning"]
    msgs2 = msgs + [assistant, {"role": "user", "content": Q_LONG}]
    seq_end = r1["prompt_tokens"] + (r1["completion_tokens"] or 0)
    res = {}
    for cond in ("resume", "cold", "cold2"):
        salt = None if cond == "resume" else f"cold-{tag}-{i}-{cond}-{time.time_ns()}"
        c0 = spec_counters()
        r = chat(msgs2, 1600, salt=salt)
        c1 = spec_counters()
        dec = c1["vllm:spec_decode_num_drafts_total"] - c0["vllm:spec_decode_num_drafts_total"]
        acc = c1["vllm:spec_decode_num_accepted_tokens_total"] - c0["vllm:spec_decode_num_accepted_tokens_total"]
        drf = c1["vllm:spec_decode_num_draft_tokens_total"] - c0["vllm:spec_decode_num_draft_tokens_total"]
        decode_s = r["total"] - (r["ttft"] or r["total"])
        res[cond] = {
            "cached": r["cached_tokens"],
            "ttft": r["ttft"],
            "completion": r["completion_tokens"],
            "tps": ((r["completion_tokens"] or 0) - 1) / decode_s if decode_s > 0 else None,
            "tok_per_step": 1 + acc / dec if dec else None,
            "accept": acc / drf if drf else None,
            "err": r["error"],
        }
    row = {"conv": i, "reply1": r1["completion_tokens"], "seq_end": seq_end, **res}
    rows.append(row)
    f = lambda c, k: (f"{res[c][k]:6.1f}" if res[c][k] is not None else "   -  ")
    print(
        f"  {i:4d} | {row['reply1']:10d} | {res['resume']['cached']:7d} / {seq_end:6d}  | "
        f"{f('resume', 'tps')} /{f('cold', 'tps')} /{f('cold2', 'tps')}       | "
        f"{f('resume', 'tok_per_step')} /{f('cold', 'tok_per_step')} /{f('cold2', 'tok_per_step')}          | "
        f"{res['resume']['ttft']:.2f}/{res['cold']['ttft']:.2f}",
        flush=True,
    )
    time.sleep(2)


def med(vals):
    vals = sorted(v for v in vals if v is not None)
    return vals[len(vals) // 2] if vals else None


print(
    f"\nSUMMARY {tag}: landed on boundary {sum(1 for r in rows if r['seq_end'] - r['resume']['cached'] < 1728)}/{len(rows)}; "
    f"decode tok/s median resume {med([r['resume']['tps'] for r in rows]):.1f}, cold {med([r['cold']['tps'] for r in rows]):.1f}, "
    f"cold2 {med([r['cold2']['tps'] for r in rows]):.1f}; tokens per step median resume "
    f"{med([r['resume']['tok_per_step'] for r in rows]):.2f}, cold {med([r['cold']['tok_per_step'] for r in rows]):.2f}, "
    f"cold2 {med([r['cold2']['tok_per_step'] for r in rows]):.2f}",
    flush=True,
)
with open(f"/root/qwen38fn/runs/mnbt-ab/{tag}-resume-decode.json", "w", encoding="utf-8") as f:
    json.dump(rows, f, indent=1)
