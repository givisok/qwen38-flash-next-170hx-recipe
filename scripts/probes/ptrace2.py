#!/usr/bin/env python3
"""ptrace2.py <out.json> <n> - the text chunks the engine hands the serving
layer for regex-forced tool-call bodies, as /v1/completions streams them (no
parser on that path), with the finish; the chat path gets the same chunks.
The file feeds dbg-stream.py replay, which runs the parser chain on exactly
these pieces."""
import json, os, re, sys, urllib.request

BASE = os.environ.get("QWEN38FN_BASE", "http://127.0.0.1:8080")
H = {"Content-Type": "application/json", "Authorization": "Bearer " + os.environ["QWEN38FN_API_KEY"]}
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
BODIES = {
    "canonical": '<tool_call>\n{"name": "get_weather", "arguments": {"city": "Paris", "unit": "celsius"}}\n</tool_call>',
    "tool-key": '<tool_call>\n{"get_weather": {"city": "Paris", "unit": "celsius"}}\n</tool_call>',
    "tool-key-rome": '<tool_call>\n{"get_weather": {"city": "Rome", "unit": "fahrenheit"}}\n</tool_call>',
}
MSGS = [{"role": "user", "content": "Weather in Paris in celsius, please."}]


def post(path, body):
    req = urllib.request.Request(BASE + path, data=json.dumps(body).encode(), headers=H)
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read())


ids = post("/tokenize", {"model": "qwen3.8", "messages": MSGS, "tools": TOOLS,
                         "chat_template_kwargs": {"enable_thinking": False}})["tokens"]
out = {"prompt_ids": ids, "runs": []}
n = int(sys.argv[2]) if len(sys.argv) > 2 else 3
for name, raw in BODIES.items():
    for rep in range(n):
        body = {"model": "qwen3.8", "prompt": ids, "max_tokens": 120, "temperature": 0,
                "structured_outputs": {"regex": re.escape(raw)}, "stream": True,
                "logprobs": 1}
        req = urllib.request.Request(BASE + "/v1/completions", data=json.dumps(body).encode(), headers=H)
        chunks, fin = [], None
        with urllib.request.urlopen(req, timeout=600) as r:
            for line in r:
                line = line.strip()
                if not line.startswith(b"data:") or line.endswith(b"[DONE]"):
                    continue
                for c in (json.loads(line[5:]).get("choices") or []):
                    ch = c.get("text") or ""
                    fin = c.get("finish_reason") or fin
                    if ch:
                        chunks.append(ch)
        text = "".join(chunks)
        print(f"== {name} run {rep}: finish={fin} {len(chunks)} chunks, text {'= body' if text == raw else 'DIFFERS: ' + repr(text[-40:])}")
        print("   " + json.dumps(chunks[-6:], ensure_ascii=False))
        out["runs"].append({"name": name, "rep": rep, "chunks": chunks, "finish": fin})
json.dump(out, open(sys.argv[1], "w"))
