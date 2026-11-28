#!/usr/bin/env python3
"""Re-tokenization identity with THINKING ON, rendered exactly as the server
does. Runs INSIDE the vLLM container (tokenizer + template from the model dir):

    docker exec -i qwen-intel python3 - < ab_retokenize_think.py [effort] [max_tokens]

For each task: render turn A with apply_chat_template, generate (ids exposed),
build turn B with the assistant message carrying reasoning_content + content,
render it, compare ids. The api key is read from /opt/stack.yml, never printed.
"""
import json
import re
import sys
import time
import urllib.request

from transformers import AutoTokenizer

MODEL = "/models/qwen38fn-awq-g32"
BASE = "http://127.0.0.1:8000"
effort = sys.argv[1] if len(sys.argv) > 1 else "low"
max_tokens = int(sys.argv[2]) if len(sys.argv) > 2 else 900
kw = {"enable_thinking": True, "preserve_thinking": True, "reasoning_effort": effort}

tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
key = re.search(r"^api-key:\s*(\S+)", open("/opt/stack.yml", encoding="utf-8").read(), re.M).group(1)
H = {"Content-Type": "application/json", "Authorization": "Bearer " + key}


def post(path, body, timeout=1800):
    req = urllib.request.Request(BASE + path, data=json.dumps(body).encode("utf-8"), headers=H)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def render(messages):
    text = tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False, **kw)
    return tok(text, add_special_tokens=False)["input_ids"]


TASKS = [
    ("ru", "Напиши развёрнутый анализ (около 300 слов): почему в больших инвентаризационных системах расходятся учётные и фактические остатки. Без списков и заголовков."),
    ("ru2", "Подробно расскажи (около 300 слов) об истории виноделия в Грузии, связный текст."),
    ("en", "Explain in about 300 words, as plain prose, how a JIT compiler decides what to optimize. No lists, no headings."),
    ("code", "Write a complete Python module (docstrings, three functions with type hints, a small demo under __main__) that parses the ISO 8601 duration format. Output only code."),
    ("json", 'Return ONLY a JSON object (no prose, no markdown fences) describing a warehouse: keys "name", "aisles" (array of 6 objects with "id", "bins", "items" (array of 5 strings)), "open_hours", "metadata" (object with 4 keys).'),
    ("mix", "Напиши 250 слов: сравни два подхода к хранению индексов в памяти (B-дерево и хэш-таблица), приведи по одному короткому примеру кода на Python внутри текста."),
    ("tool", "Вызови инструмент write_file, чтобы записать в /tmp/report.md отчёт из трёх абзацев о преимуществах и недостатках временных рядов в мониторинге."),
    ("short", "Ответь тремя предложениями, что такое кэш-попадание."),
]

print(f"== thinking ON (reasoning_effort={effort}, max_tokens={max_tokens}); identity = generated ids appear verbatim in the next turn", flush=True)
print("  task  | temp | total | reas | cont | finish  | identical | first mismatch at", flush=True)
rows = []
for temp in (0.0, 1.0):
    for name, task in TASKS:
        msgs = [{"role": "user", "content": task}]
        ids_a = render(msgs)
        body = {
            "model": "qwen3.8", "messages": msgs, "max_tokens": max_tokens,
            "temperature": temp, "top_p": 1 if temp == 0 else 0.95, "top_k": 1 if temp == 0 else 20,
            "logprobs": True, "top_logprobs": 1, "return_tokens_as_token_ids": True,
            "chat_template_kwargs": kw,
        }
        d = post("/v1/chat/completions", body)
        ch = d["choices"][0]
        gen = [int(it["token"].split(":", 1)[1]) for it in (ch.get("logprobs") or {}).get("content") or []
               if str(it.get("token", "")).startswith("token_id:")]
        msg = ch["message"]
        content = msg.get("content") or ""
        reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
        assistant = {"role": "assistant", "content": content}
        if reasoning:
            assistant["reasoning_content"] = reasoning
        if msg.get("tool_calls"):
            assistant["tool_calls"] = msg["tool_calls"]
        ids_b = render(msgs + [assistant, {"role": "user", "content": "Спасибо. Продолжи: что ещё важно учесть?"}])
        expect = ids_a + gen
        prefix_ok = ids_b[: len(ids_a)] == ids_a
        k = next((i for i, (x, y) in enumerate(zip(expect, ids_b)) if x != y), None)
        if k is None and len(ids_b) < len(expect):
            k = len(ids_b)
        identical = prefix_ok and k is None
        rel = "-" if identical else ("prompt" if not prefix_ok else f"{k - len(ids_a)}/{len(gen)}")
        n_reas = tok(reasoning, add_special_tokens=False)["input_ids"]
        rows.append({"task": name, "temp": temp, "gen": len(gen), "reasoning_chars": len(reasoning),
                     "content_chars": len(content), "finish": ch.get("finish_reason"), "identical": identical, "at": rel})
        print(f"  {name:5s} | {temp:4.1f} | {len(gen):5d} | {len(reasoning):4d}c | {len(content):4d}c | {ch.get('finish_reason'):7s} | {str(identical):9s} | {rel}", flush=True)
        time.sleep(1.5)
ok = sum(1 for r in rows if r["identical"])
print(f"\nidentical: {ok}/{len(rows)}", flush=True)
json.dump(rows, open("/root/qwen38fn/runs/mnbt-ab/retok-think.json", "w")) if False else None
print("ROWS " + json.dumps(rows), flush=True)
