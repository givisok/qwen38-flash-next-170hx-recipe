#!/usr/bin/env python3
"""hermes-raw.py <n> - the deep check's hermes-style conversation, rendered by the
server's chat template (/tokenize) and sampled RAW through /v1/completions, so
no parser touches the answer: the model's own output distribution under the
exact prompt, at the server's default sampling parameters."""
import collections, concurrent.futures as cf, json, os, re, sys, urllib.request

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


def post(path, body):
    req = urllib.request.Request(BASE + path, data=json.dumps(body).encode(), headers=H)
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read())


tok = post("/tokenize", {"model": "qwen3.8", "messages": MSGS, "tools": TOOLS,
                         "chat_template_kwargs": {"enable_thinking": False}})
ids = tok["tokens"]
text = post("/detokenize", {"model": "qwen3.8", "tokens": ids})["prompt"]
print(f"prompt: {len(ids)} tokens; tail {text[-150:]!r}")
n = int(sys.argv[1])


def one(i):
    d = post("/v1/completions", {"model": "qwen3.8", "prompt": ids, "max_tokens": 400, "seed": 1000 + i})
    ch = d["choices"][0]
    return (ch["text"], ch.get("finish_reason"), d["usage"]["completion_tokens"])


with cf.ThreadPoolExecutor(8) as ex:
    outs = list(ex.map(one, range(n)))

kinds = collections.Counter()
examples = {}
for t, fin, k in outs:
    m = re.search(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", t, re.S)
    if fin == "tool_calls" or fin == "function_call":
        key = f"finish={fin}"
    elif m:
        try:
            j = json.loads(m.group(1))
            key = f"valid JSON body: name={j.get('name')!r} args={json.dumps(j.get('arguments', j.get('parameters')))[:60]} finish={fin}"
        except Exception:
            key = f"tool_call block, JSON does not parse finish={fin}"
    elif t.strip() == "":
        key = f"EMPTY text finish={fin} completion_tokens={k}"
    else:
        key = f"other text finish={fin}: {t[:100]!r}"
    kinds[key] += 1
    examples.setdefault(key, t[:300])
print(f"== raw completions, {n} samples (server default sampling)")
for key, c in kinds.most_common():
    print(f"  {c:4d} x {key}" + (f"\n           e.g. {examples[key]!r}" if "other" in key or "does not parse" in key or "EMPTY" in key else ""))
