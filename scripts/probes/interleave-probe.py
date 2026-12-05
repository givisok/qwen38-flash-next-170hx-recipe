#!/usr/bin/env python3
"""interleave-probe.py - how much of a conversation is still reused when its
next turn comes after other, unrelated big requests.

A conversation (turn 1 ~45k tokens of hex filler) is continued immediately
(turn 2), then after 2, 4 and 8 other ~50k requests, after one 200k request
and after one 1M request. For every turn: prompt tokens, cached tokens, the
tokens that had to be prefilled again, wall time. /v1/chat/completions,
thinking off, 64 generated tokens, temperature 0."""
import json, os, random, sys, time, urllib.request

BASE = os.environ.get("QWEN38FN_BASE", "http://127.0.0.1:8080")
H = {"Content-Type": "application/json", "Authorization": "Bearer " + os.environ["QWEN38FN_API_KEY"]}
SEED = sys.argv[1] if len(sys.argv) > 1 else "x"


def filler(approx_tokens, seed):
    rnd = random.Random(f"{SEED}-{seed}")
    words = [f"{rnd.randrange(16**6):06x}" for _ in range(int(approx_tokens / 6.0))]
    return " ".join(words)


def chat(messages, max_tokens=64):
    body = {"model": "qwen3.8", "messages": messages, "max_tokens": max_tokens, "temperature": 0,
            "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(BASE + "/v1/chat/completions", data=json.dumps(body).encode(), headers=H)
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=3600) as r:
        d = json.loads(r.read())
    ch = d["choices"][0]
    u = d["usage"]
    cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
    return {"prompt": u["prompt_tokens"], "cached": cached, "new": u["prompt_tokens"] - cached,
            "wall": round(time.time() - t0, 2), "finish": ch.get("finish_reason"),
            "text": (ch.get("message") or {}).get("content") or ""}


def turn(label, messages):
    r = chat(messages)
    print(f"  {label:<34} prompt={r['prompt']:>8} cached={r['cached']:>8} re-prefilled={r['new']:>6} wall={r['wall']:>6}s", flush=True)
    return r


A = filler(45000, "A") + "\n\nIgnore the records above. Explain how a hash map works, step by step."
msgs = [{"role": "user", "content": A}]
r1 = turn("turn 1 (cold)", msgs)
msgs += [{"role": "assistant", "content": r1["text"]}, {"role": "user", "content": filler(1300, "u2") + "\n\nNow explain resizing."}]
turn("turn 2 (immediately after)", msgs)
others = 0


def interleave(n, size, tag):
    global others
    for i in range(n):
        r = chat([{"role": "user", "content": filler(size, f"{tag}{i}") + "\n\nIgnore the records above. List three sorting algorithms."}], max_tokens=2)
        others += 1
    print(f"  -- {others} other request(s) so far (last batch {n} x ~{size} tok; last: prompt={r['prompt']} cached={r['cached']})", flush=True)


def grow(r, text):
    return msgs + [{"role": "assistant", "content": r["text"]}, {"role": "user", "content": text}]


r2 = None
for n, size, tag, question in ((2, 50000, "b", "Now explain collision handling."), (2, 50000, "c", "Now explain time complexity."),
                               (4, 50000, "d", "Now explain open addressing.")):
    interleave(n, size, tag)
    r2 = turn(f"turn after {others} x ~{size//1000}k others", grow(r2 or r1, filler(1300, f"q{tag}") + "\n\n" + question))
interleave(1, 200000, "e", )
turn("turn after 1 x ~200k other", grow(r2, filler(1300, "q200") + "\n\nNow explain chaining."))
interleave(1, 800000, "f")
r = turn("turn after 1 x ~800k other", grow(r2, filler(1300, "q1m") + "\n\nNow explain load factor."))
turn("same turn again (resend)", grow(r2, filler(1300, "q1m") + "\n\nNow explain load factor."))
