#!/usr/bin/env python3
"""Do TOOL-CALL turns re-tokenize to the same ids in the next turn? (in container)

Same method as ab_retokenize_think.py, with tools defined. The assistant
message of turn B carries what a client sends back: content, reasoning_content
and the structured tool_calls with arguments already parsed to dicts (that is
what the server does before applying the template).

    docker exec -i qwen-intel python3 - < ab_retokenize_tool.py [effort] [max_tokens]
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
max_tokens = int(sys.argv[2]) if len(sys.argv) > 2 else 1200
kw = {"enable_thinking": True, "preserve_thinking": True, "reasoning_effort": effort}

tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
key = re.search(r"^api-key:\s*(\S+)", open("/opt/stack.yml", encoding="utf-8").read(), re.M).group(1)
H = {"Content-Type": "application/json", "Authorization": "Bearer " + key}


def post(path, body, timeout=1800):
    req = urllib.request.Request(BASE + path, data=json.dumps(body).encode("utf-8"), headers=H)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def render(messages, tools=None):
    text = tok.apply_chat_template(messages, tools=tools, add_generation_prompt=True, tokenize=False, **kw)
    return tok(text, add_special_tokens=False)["input_ids"]


TOOLS = [
    {"type": "function", "function": {"name": "write_file", "description": "Write text to a file.",
     "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}, "required": ["path", "content"]}}},
    {"type": "function", "function": {"name": "run_shell", "description": "Run a shell command.",
     "parameters": {"type": "object", "properties": {"command": {"type": "string"}, "timeout_seconds": {"type": "number"}}, "required": ["command"]}}},
    {"type": "function", "function": {"name": "search", "description": "Search notes.",
     "parameters": {"type": "object", "properties": {"query": {"type": "string"}, "max_results": {"type": "number"}, "tags": {"type": "array", "items": {"type": "string"}}}, "required": ["query"]}}},
    {"type": "function", "function": {"name": "update_config", "description": "Update one config key.",
     "parameters": {"type": "object", "properties": {"key": {"type": "string"}, "value": {}}, "required": ["key", "value"]}}},
    {"type": "function", "function": {"name": "read_file", "description": "Read a file.",
     "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "start_line": {"type": "number"}, "end_line": {"type": "number"}}, "required": ["path"]}}},
]

TASKS = [
    ("ru_file", "Запиши в /tmp/report.md отчёт из трёх абзацев (примерно по 60 слов) о преимуществах и недостатках временных рядов в мониторинге."),
    ("en_file", "Write a file /tmp/jit_notes.md with three short paragraphs (about 50 words each) explaining what a JIT compiler inlines and why."),
    ("code_file", "Создай файл /tmp/iso8601.py: полный модуль с докстрингами и тремя функциями с аннотациями типов, разбирающий формат длительности ISO 8601, и маленьким демо под __main__."),
    ("shell", "Выполни команду, которая выведет список файлов в /var/log с размерами, отсортированный по размеру, лимит 15 строк, таймаут 30 секунд."),
    ("search", "Найди в заметках всё про мониторинг и алерты, максимум 10 результатов, теги: metrics, alerts, sla."),
    ("cfg_num", "Установи в конфиге ключ rate_limit_per_minute в значение 500."),
    ("cfg_obj", "Установи в конфиге ключ retries в значение: объект с полями count равным 3, backoff равным «exponential» и jitter равным true."),
    ("read", "Прочитай файл /etc/os-release, строки с 1 по 12."),
]

print(f"== TOOL-CALL turns, thinking ON ({effort}); identity = generated ids appear verbatim when the parsed tool call is rendered back", flush=True)
print("  task      | temp | gen  | calls | finish | args types           | identical | first mismatch at", flush=True)
rows = []
for temp in (0.0, 1.0):
    for name, task in TASKS:
        msgs = [{"role": "user", "content": task}]
        ids_a = render(msgs, TOOLS)
        body = {
            "model": "qwen3.8", "messages": msgs, "tools": TOOLS, "tool_choice": "auto", "max_tokens": max_tokens,
            "temperature": temp, "top_p": 1 if temp == 0 else 0.95, "top_k": 1 if temp == 0 else 20,
            "logprobs": True, "top_logprobs": 1, "return_tokens_as_token_ids": True,
            "chat_template_kwargs": kw,
        }
        d = post("/v1/chat/completions", body)
        ch = d["choices"][0]
        msg = ch["message"]
        gen = [int(it["token"].split(":", 1)[1]) for it in (ch.get("logprobs") or {}).get("content") or []
               if str(it.get("token", "")).startswith("token_id:")]
        tcs = msg.get("tool_calls") or []
        types = []
        assistant = {"role": "assistant", "content": msg.get("content") or ""}
        reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
        if reasoning:
            assistant["reasoning_content"] = reasoning
        if tcs:
            assistant["tool_calls"] = []
            for tc in tcs:
                fn = dict(tc["function"])
                args = fn.get("arguments")
                parsed = json.loads(args) if isinstance(args, str) and args else (args or {})
                fn["arguments"] = parsed
                types += [type(v).__name__ for v in parsed.values()]
                assistant["tool_calls"].append({"id": tc.get("id", "call_0"), "type": "function", "function": fn})
        follow = msgs + [assistant]
        for i, tc in enumerate(assistant.get("tool_calls") or []):
            follow.append({"role": "tool", "tool_call_id": tc["id"], "content": "ok"})
        follow.append({"role": "user", "content": "Продолжай."})
        ids_b = render(follow, TOOLS)
        expect = ids_a + gen
        prefix_ok = ids_b[: len(ids_a)] == ids_a
        k = next((i for i, (x, y) in enumerate(zip(expect, ids_b)) if x != y), None)
        if k is None and len(ids_b) < len(expect):
            k = len(ids_b)
        identical = prefix_ok and k is None
        rel = "-" if identical else ("prompt" if not prefix_ok else f"{k - len(ids_a)}/{len(gen)}")
        detail = ""
        if identical is False and prefix_ok and k is not None:
            a = tok.decode(gen[max(0, k - len(ids_a) - 8): k - len(ids_a) + 6])
            b = tok.decode(ids_b[max(len(ids_a), k - 8): k + 6])
            detail = " || gen: " + repr(a[-90:]) + " || re-rendered: " + repr(b[-90:])
        rows.append({"task": name, "temp": temp, "gen": len(gen), "calls": len(tcs), "finish": ch.get("finish_reason"),
                     "types": types, "identical": identical, "at": rel})
        print(f"  {name:9s} | {temp:4.1f} | {len(gen):4d} | {len(tcs):5d} | {ch.get('finish_reason'):6s} | {','.join(types)[:20]:20s} | {str(identical):9s} | {rel}{detail}", flush=True)
        time.sleep(1.5)
ok = sum(1 for r in rows if r["identical"])
print(f"\nidentical: {ok}/{len(rows)}  (temp 0: {sum(1 for r in rows if r['identical'] and r['temp'] == 0)}/{sum(1 for r in rows if r['temp'] == 0)}, "
      f"temp 1: {sum(1 for r in rows if r['identical'] and r['temp'] == 1)}/{sum(1 for r in rows if r['temp'] == 1)})", flush=True)
