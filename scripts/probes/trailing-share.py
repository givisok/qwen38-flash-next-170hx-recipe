#!/usr/bin/env python3
"""trailing-share.py [n] - how often the model itself writes text between
and after tool calls. Natural output: the chat request rendered by the
server's template (/tokenize), the token ids sampled RAW through
/v1/completions, so no parser and no stop-at-call touches the answer. The
shares say where a non-stream client lost text before upstream #72084: text
between two calls and after the last one were dropped, text before a call
never was. n samples per prompt (default 40)."""
import concurrent.futures as cf
import json, os, re, sys, urllib.error, urllib.request

BASE = os.environ.get("QWEN38FN_BASE", "http://127.0.0.1:8080")
H = {"Content-Type": "application/json",
     "Authorization": "Bearer " + os.environ["QWEN38FN_API_KEY"]}
N = int(sys.argv[1]) if len(sys.argv) > 1 else 40
TOOLS = [
    {"type": "function", "function": {
        "name": "get_weather", "description": "Get the current weather for a city.",
        "parameters": {"type": "object", "properties": {
            "city": {"type": "string", "description": "City name."},
            "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}},
            "required": ["city", "unit"]}}},
    {"type": "function", "function": {
        "name": "search_docs", "description": "Search the product documentation.",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string"}, "limit": {"type": "integer"}},
            "required": ["query"]}}},
]
PROMPTS = {
    "en, two steps": "Get the current weather in Paris in celsius, then search the product "
                     "docs for \"reset password\" (limit 5). Before each tool call say in one "
                     "short sentence what you are going to do, and after the calls write one "
                     "sentence on what you found.",
    "ru, two steps": "Узнай текущую погоду в Париже в цельсиях, затем поищи в документации "
                     "продукта «reset password» (limit 5). Перед каждым вызовом инструмента "
                     "скажи одним коротким предложением, что ты собираешься сделать, а после "
                     "вызовов напиши одно предложение с итогом.",
    "en, one step": "What's the weather in Paris right now, in celsius?",
    "ru, one step": "Какая сейчас погода в Париже, в цельсиях?",
}
CALL = re.compile(r"<tool_call>.*?</tool_call>", re.S)


def post(path, body):
    req = urllib.request.Request(BASE + path, data=json.dumps(body).encode(), headers=H)
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, {"error": e.read().decode()[:300]}


for name, prompt in PROMPTS.items():
    st, d = post("/tokenize", {"model": "qwen3.8", "messages": [{"role": "user", "content": prompt}],
                               "tools": TOOLS, "chat_template_kwargs": {"enable_thinking": False}})
    if st != 200:
        print(f"{name:<16} tokenize failed: HTTP {st} {d.get('error', '')[:120]}")
        continue
    ids = d.get("tokens") or d.get("input_ids")

    def one(i):
        st, d = post("/v1/completions", {"model": "qwen3.8", "prompt": ids, "max_tokens": 700,
                                         "temperature": 0.7, "top_p": 0.8, "seed": 1000 + i})
        if st != 200:
            return None
        return d["choices"][0]["text"]

    with cf.ThreadPoolExecutor(8) as ex:
        outs = [t for t in ex.map(one, range(N)) if t is not None]
    one_c = many = none = before = between = after = 0
    example = ""
    for text in outs:
        parts = CALL.split(text)
        calls = len(parts) - 1
        if calls == 0:
            none += 1
            continue
        one_c += calls == 1
        many += calls >= 2
        before += bool(parts[0].strip())
        b = any(p.strip() for p in parts[1:-1])
        a = bool(parts[-1].strip())
        between += b
        after += a
        if (b or a) and not example:
            tails = [f"…{' '.join(p.split())[:70]}…" for p in parts[1:] if p.strip()]
            example = f"{calls} call(s), text between/after: {' | '.join(tails)}"
    print(f"{name:<16} {len(outs):3} answers: no call {none:3} | one call {one_c:3} | two or "
          f"more {many:3} | text before a call {before:3} | text between calls {between:3} | "
          f"text after the last call {after:3}" + (f"  ({N - len(outs)} HTTP errors)" if len(outs) < N else ""))
    if example:
        print(f"{'':<16} e.g. {example}")
