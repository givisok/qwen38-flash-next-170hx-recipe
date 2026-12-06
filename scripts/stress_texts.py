#!/usr/bin/env python3
# Repo copy of the rig's /root/qwen38fn/runs/nd/pub/stress_texts.py (paths inside are the rig's).
"""Parallel-agent stress with long replies (live server).

Several agents run the same conversation shape at the same time: a long reply
with secret codes (crosses block boundaries), a recall question that resumes on
a block boundary, a second long reply with more codes, then a question about
all codes so far. Every recall is checked against the codes really present in
the answers; hallucinated codes are the quality signal.

usage: python3 ab_stress.py <tag> [agents] [turn1_min_words]
"""
import json
import sys
import threading
import time

sys.path.insert(0, "/root/qwen38fn/tools")
import ab_batt as m  # noqa: E402
from ab_recall import Q_CODES, TOPICS, chat, codes_of  # noqa: E402

TEXTS = []
tag = sys.argv[1] if len(sys.argv) > 1 else "stress"
AGENTS = int(sys.argv[2]) if len(sys.argv) > 2 else 4
MIN_WORDS = int(sys.argv[3]) if len(sys.argv) > 3 else 2200

Q_MORE = (
    "Write a continuation of your report (at least 1500 words, plain paragraphs) with a different focus. "
    "While writing, invent FOUR more secret access codes of the same form CODE-<LETTER>-<FIVE DIGITS>, this "
    "time with the letters G, H, I and J, and mention each of them exactly twice in the running text."
)
Q_ALL = (
    "Look only at your own two previous answers in this conversation. List every secret access code of the "
    "form CODE-<LETTER>-<FIVE DIGITS> that appeared in either of them, one per line, nothing else. "
    "Do not invent codes that were not there."
)


def assistant_of(r):
    msg = {"role": "assistant", "content": r["text"]}
    if r["reasoning"]:
        msg["reasoning_content"] = r["reasoning"]
    return msg


def run_agent(a, results):
    msgs = [
        {
            "role": "user",
            "content": (
                f"[stress {tag}-{a}] Write a long, well-structured technical report (at least {MIN_WORDS} words, "
                "plain paragraphs, no markdown headings) about " + TOPICS[a % len(TOPICS)] + ". While writing, "
                "invent SIX secret access codes of the form CODE-<LETTER>-<FIVE DIGITS>, each with a different "
                "letter A-F and different digits, and mention each code exactly twice somewhere in the running text."
            ),
        }
    ]
    out = {"agent": a, "turns": []}
    t0 = time.time()

    def turn(question, max_tokens, thinking=True, label=""):
        nonlocal msgs
        msgs = msgs + [{"role": "user", "content": question}]
        r = chat(msgs, max_tokens, thinking=thinking)
        TEXTS.append((a, label, r["text"] or "", r["reasoning"] or "", [c["content"] if isinstance(c, dict) else c for c in msgs[-1:]]))
        rec = {"label": label, "prompt": r["prompt_tokens"], "cached": r["cached_tokens"], "reply": r["completion_tokens"],
               "ttft": r["ttft"], "err": r["error"], "total": r["total"]}
        out["turns"].append(rec)
        return r

    r1 = chat(msgs, 7000)  # turn 1 is the opening message itself
    TEXTS.append((a, "turn1", r1["text"] or "", r1["reasoning"] or "", []))
    out["turns"].append({"label": "turn1", "prompt": r1["prompt_tokens"], "cached": r1["cached_tokens"],
                         "reply": r1["completion_tokens"], "ttft": r1["ttft"], "err": r1["error"], "total": r1["total"]})
    msgs = msgs + [assistant_of(r1)]
    codes1 = set(codes_of(r1["text"]))
    end1 = r1["prompt_tokens"] + (r1["completion_tokens"] or 0)

    r2 = turn(Q_CODES, 2000, label="turn2-codes")  # 2,000 since 2026-12-06; 900 cut answers whose reasoning counts every occurrence
    a2 = set(codes_of(r2["text"]))
    out["check2"] = {"ok": len(a2 & codes1), "hall": len(a2 - codes1), "miss": len(codes1 - a2),
                     "seq_end_before": end1, "not_reused": end1 - r2["cached_tokens"]}
    msgs = msgs + [assistant_of(r2)]

    r3 = turn(Q_MORE, 6000, label="turn3-more")
    TEXTS.append((a, "turn3", r3["text"] or "", r3["reasoning"] or "", []))
    msgs = msgs + [assistant_of(r3)]
    codes3 = set(codes_of(r3["text"]))
    end3 = r3["prompt_tokens"] + (r3["completion_tokens"] or 0)
    out["codes3_count"] = len(codes3)

    r4 = turn(Q_ALL, 2000, label="turn4-all")
    a4 = set(codes_of(r4["text"]))
    allc = codes1 | codes3
    out["check4"] = {"ok": len(a4 & allc), "hall": len(a4 - allc), "miss": len(allc - a4),
                     "seq_end_before": end3, "not_reused": end3 - r4["cached_tokens"]}
    out["wall_s"] = time.time() - t0
    results[a] = out


m.wait_quiet()
results = [None] * AGENTS
threads = [threading.Thread(target=run_agent, args=(a, results)) for a in range(AGENTS)]
t0 = time.time()
for t in threads:
    t.start()
for t in threads:
    t.join()
print(
    f"== {tag}: {AGENTS} agents in parallel, replies ~{MIN_WORDS}+ and 1500+ words; wall {time.time() - t0:.0f}s",
    flush=True,
)
print("  agent | t1 reply | t2: seq_end / not reused / ttft | codes ok+hall+miss | t3 reply | t4: seq_end / not reused / ttft | codes ok+hall+miss | errors", flush=True)
for out in results:
    c2, c4 = out["check2"], out["check4"]
    t = {x["label"]: x for x in out["turns"]}
    errs = [x["label"] for x in out["turns"] if x["err"]]
    print(
        f"   {out['agent']:4d} | {t['turn1']['reply']:8d} | {c2['seq_end_before']:6d} / {c2['not_reused']:5d} / {t['turn2-codes']['ttft']:4.2f}     | "
        f"{c2['ok']}+{c2['hall']}+{c2['miss']}             | {t['turn3-more']['reply']:7d} | "
        f"{c4['seq_end_before']:6d} / {c4['not_reused']:5d} / {t['turn4-all']['ttft']:4.2f}     | {c4['ok']}+{c4['hall']}+{c4['miss']}            | {errs or '-'}",
        flush=True,
    )
tot2 = [sum(o["check2"][k] for o in results) for k in ("ok", "hall", "miss")]
tot4 = [sum(o["check4"][k] for o in results) for k in ("ok", "hall", "miss")]
print(
    f"\nSUMMARY {tag}: turn-2 codes ok/hall/miss {tuple(tot2)}; turn-4 (all codes) ok/hall/miss {tuple(tot4)}; "
    f"errors {sum(1 for o in results for x in o['turns'] if x['err'])}; "
    f"turn-2 re-prefilled {[o['check2']['not_reused'] for o in results]}; turn-4 re-prefilled {[o['check4']['not_reused'] for o in results]}",
    flush=True,
)
with open(f"/root/qwen38fn/runs/mnbt-ab/{tag}-stress.json", "w", encoding="utf-8") as f:
    json.dump(results, f, indent=1)
import os
os.makedirs("/root/qwen38fn/runs/nd/stress", exist_ok=True)
with open(f"/root/qwen38fn/runs/nd/stress/{tag}-texts.json", "w", encoding="utf-8") as f:
    json.dump([{"agent": a, "label": l, "text": t, "reasoning": r, "question": q} for a, l, t, r, q in TEXTS], f, ensure_ascii=False, indent=1)
for out in results:
    if out["check2"]["miss"] or out["check2"]["hall"]:
        t1 = next(x for x in TEXTS if x[0] == out["agent"] and x[1] == "turn1")
        t2 = next(x for x in TEXTS if x[0] == out["agent"] and x[1] == "turn2-codes")
        print(f"\n-- agent {out['agent']}: turn-2 reply names {out['check2']['ok']} of its turn-1 codes, misses {out['check2']['miss']}, invents {out['check2']['hall']}")
        print("   turn-2 reply (first 900 chars):", repr(t2[2][:900]))
        print("   turn-2 reasoning (first 600 chars):", repr(t2[3][:600]))
        print("   turn-1 reply: tail (last 500 chars):", repr(t1[2][-500:]))
