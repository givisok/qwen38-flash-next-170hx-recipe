#!/usr/bin/env python3
"""Solo cold-prefill TTFT for the same token budget in two texts: the code corpus
(many distinct n-grams) and random Russian word salad (few). No py-spy, no decoders,
one request at a time. The API key is read from the environment, header only."""
import json
import os
import random
import sys
import time
import urllib.request

BASE = "http://127.0.0.1:8080"
KEY = os.environ["QWEN38FN_API_KEY"]
H = {"Content-Type": "application/json", "Authorization": "Bearer " + KEY}
CORPUS = "/root/qwen38fn/tools/corpora/corpus-code.txt"
WORDS = ("система данных модуль процесс анализ результат параметр функция структура "
         "алгоритм уровень ресурс поток объект контроль метод цикл версия проект "
         "расчёт измерение сигнал устройство платформа").split()
NPAR = int(sys.argv[1]) if len(sys.argv) > 1 else 1700


def gen_random(n_par, seed):
    r = random.Random(seed)
    return "\n".join(f"Запись {i}: " + " ".join(r.choices(WORDS, k=r.randint(60, 90))) + "."
                     for i in range(n_par))


def filler(target_tokens, nonce):
    """The 11-29 ladder's inventory-record filler (ab_batt.py), verbatim logic."""
    para = ("Record {n}: the quarterly inventory of subsystem {m} lists {n} widgets, "
            "{n7} connectors, and {n3} fasteners, stored in aisle {m} bin {n7}. "
            "The auditor signed page {n3} on day {n} of month {m}. Ref {nonce}.")
    est = target_tokens * 4
    out, total, idx = [], 0, 0
    while total < est:
        n = idx % 977 + 3
        m = idx % 41 + 1
        n7 = (idx * 7) % 997 + 5
        n3 = (idx * 3) % 331 + 2
        s0 = para.format(n=n, m=m, n7=n7, n3=n3, nonce=nonce)
        out.append(s0)
        total += len(s0)
        idx += 1
    return " ".join(out)


def ttft(text, salt):
    body = {"model": "qwen3.8", "stream": True, "stream_options": {"include_usage": True},
            "messages": [{"role": "user", "content": text + "\n\nReply with the single word OK."}],
            "max_tokens": 4, "temperature": 0, "top_p": 1,
            "chat_template_kwargs": {"enable_thinking": False}, "cache_salt": salt}
    req = urllib.request.Request(BASE + "/v1/chat/completions", data=json.dumps(body).encode(), headers=H)
    t0 = time.time()
    first = None
    usage = None
    resp = urllib.request.urlopen(req, timeout=600)
    for raw in resp:
        line = raw.decode("utf-8", "replace").strip()
        if not line.startswith("data: "):
            continue
        p = line[6:]
        if p == "[DONE]":
            break
        try:
            d = json.loads(p)
        except ValueError:
            continue
        if d.get("usage"):
            usage = d["usage"]
        ch = (d.get("choices") or [{}])[0]
        if ((ch.get("delta") or {}).get("content")) and first is None:
            first = time.time()
    resp.close()
    return usage["prompt_tokens"], first - t0


with open(CORPUS, encoding="utf-8") as f:
    code = f.read(540_000)
nonce = f"cold-{time.time_ns()}"
texts = {"ladder-filler": f"[ref {nonce}] " + filler(139242, nonce) + "\n\nSummarize the records above in one sentence.",
         "code": code}
for rep in range(2):
    for name, text in texts.items():
        n, t = ttft(text, f"ple-{name}-{rep}-{time.time_ns() // 1000}")
        print(f"{name}: prompt_tokens={n} ttft={t:.2f}s {n / t:.0f} tok/s")
        time.sleep(3)
