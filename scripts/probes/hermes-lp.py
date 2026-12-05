#!/usr/bin/env python3
"""hermes-lp.py <stack-tag> <n_raw> - the hermes-style conversation, tokenized by the
server, then (1) the target's top-20 next-token probabilities at the points where
the model decides the shape of the call (temperature 0, logprobs), and (2) n_raw
sampled continuations (server default sampling) with the raw texts kept in a file."""
import collections, concurrent.futures as cf, json, os, sys, urllib.request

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
SYS = "You are an assistant with tools. Use them whenever they answer the question. Format tool calls exactly as in the earlier turn."
HERMES = ('<tool_call>\n{"name": "get_weather", "arguments": '
          '{"city": "Rome", "unit": "fahrenheit"}}\n</tool_call>')
MSGS = [{"role": "system", "content": SYS},
        {"role": "user", "content": "What's the weather in Rome right now? I need it in fahrenheit."},
        {"role": "assistant", "content": HERMES},
        {"role": "user", "content": "Thanks. Now the same for Paris, in celsius."}]
TAG = sys.argv[1]


def post(path, body):
    req = urllib.request.Request(BASE + path, data=json.dumps(body).encode(), headers=H)
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read())


ids = post("/tokenize", {"model": "qwen3.8", "messages": MSGS, "tools": TOOLS,
                         "chat_template_kwargs": {"enable_thinking": False}})["tokens"]
text = post("/detokenize", {"model": "qwen3.8", "tokens": ids})["prompt"]
with open(f"/root/qwen38fn/runs/jump-next/hermes-prompt-{TAG}.json", "w") as f:
    json.dump({"ids": ids, "text": text}, f)
print(f"prompt: {len(ids)} tokens, sha of ids {__import__('hashlib').sha256(json.dumps(ids).encode()).hexdigest()[:16]}")

print("== (1) the target's next-token distribution where the call's shape is decided (temperature 0, logprobs=20)")
for prefix in ("", "{", '{"', '{"name": "get_weather", "'):
    pids = ids + post("/tokenize", {"model": "qwen3.8", "prompt": prefix, "add_special_tokens": False})["tokens"]
    d = post("/v1/completions", {"model": "qwen3.8", "prompt": pids, "max_tokens": 1, "temperature": 0, "logprobs": 20})
    lp = d["choices"][0]["logprobs"]["top_logprobs"][0]
    top = sorted(lp.items(), key=lambda kv: -kv[1])[:12]
    print(f"  after {('<tool_call>\\n' + prefix) if prefix else '<end of prompt>'}:")
    print("    " + "  ".join(f"{t!r}:{v:.2f}" for t, v in top))

print("== (2) greedy continuation (temperature 0):")
d = post("/v1/completions", {"model": "qwen3.8", "prompt": ids, "max_tokens": 60, "temperature": 0})
print("   " + repr(d["choices"][0]["text"][:200]))

n = int(sys.argv[2])
def one(i):
    d = post("/v1/completions", {"model": "qwen3.8", "prompt": ids, "max_tokens": 400, "seed": 1000 + i})
    ch = d["choices"][0]
    return {"i": i, "text": ch["text"], "finish": ch.get("finish_reason"), "tokens": d["usage"]["completion_tokens"]}

with cf.ThreadPoolExecutor(8) as ex:
    outs = list(ex.map(one, range(n)))
path = f"/root/qwen38fn/runs/jump-next/hermes-raw-{TAG}.json"
with open(path, "w") as f:
    json.dump(outs, f)
k = collections.Counter()
for o in outs:
    t = o["text"]
    body = t.split("<tool_call>", 1)[-1]
    nameless = '"name"' not in body.split("</tool_call>")[0]
    shape = ("xml" if "<function=" in t else
             "json+name" if ('"name": "get_weather"' in t or '"name":"get_weather"' in t) else
             "json, no name" if t.lstrip().startswith("<tool_call>") and nameless else
             "empty" if not t.strip() else "other")
    k[shape] += 1
print(f"== (3) {n} sampled continuations by shape (raw texts kept in {path}):")
for s, c in k.most_common():
    print(f"  {c:4d} x {s}")
ex = {}
for o in outs:
    t = o["text"]
    if '"name"' not in t.split("</tool_call>")[0] and t.lstrip().startswith("<tool_call>"):
        ex.setdefault(t[:110], 0)
        ex[t[:110]] += 1
print("  the 'json, no name' bodies:")
for e, c in sorted(ex.items(), key=lambda kv: -kv[1])[:8]:
    print(f"    {c:4d} x {e!r}")
