#!/usr/bin/env python3
"""batch-then-greedy.py - offer 54: does a prefix state computed inside a
BATCH resume with other numerics than the solo path? The battery's own
sequence on its first task: greedy pairs, then a batch of six concurrent
tasks as the battery's section 2 runs it, then greedy pairs again.
The key comes from the battery's module (the environment); nothing printed."""
import io
import sys
import threading

src = open("/root/qwen38fn/tools/std_battery.py", encoding="utf-8").read()

head = src.split('print("=== 1. SOLO TG')[0]
ns = {}
keep = sys.stdout
sys.stdout = io.StringIO()
exec(compile(head, "std_battery-head", "exec"), ns)
sys.stdout = keep
TASKS = ns["TASKS"]
post = ns["post"]
post_stream = ns["post_stream"]


def greedy():
    r = post({"model": "qwen3.8", "prompt": TASKS[0][1], "max_tokens": 300, "temperature": 0})
    return r["choices"][0]["text"], (r.get("usage") or {}).get("prompt_tokens_details", {}).get("cached_tokens")


def batch():
    outs = [None] * 6

    def worker(i):
        label, p = TASKS[i % len(TASKS)]
        _, total, _, _ = post_stream({"model": "qwen3.8", "prompt": p, "max_tokens": 400, "temperature": 0, "stream": True})
        outs[i] = total

    th = [threading.Thread(target=worker, args=(i,)) for i in range(6)]
    for t in th:
        t.start()
    for t in th:
        t.join()


def pairs(tag, n):
    for k in range(n):
        (a, ca), (b, cb) = greedy(), greedy()
        same = a == b
        print(f"{tag} pair {k + 1}: identical={same} | bytes {len(a.encode())}/{len(b.encode())} | cached {ca}/{cb}")
        if not same:
            i = next((j for j in range(min(len(a), len(b))) if a[j] != b[j]), min(len(a), len(b)))
            print(f"   the first difference at char {i}")
            print(f"   A: {a[max(0, i - 50):i + 50]!r}")
            print(f"   B: {b[max(0, i - 50):i + 50]!r}")
            break


pairs("before a batch", 2)
for r in range(3):
    batch()
    pairs(f"after a batch of 6, round {r + 1}", 3)
