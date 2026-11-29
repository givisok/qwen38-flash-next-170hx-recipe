"""On whichever stack serves: the token ids of the rendered prompt, the greedy answer, and the
logprobs where the model chooses between the hermes-JSON style and the XML style."""
import json, re, sys, urllib.request
from transformers import AutoTokenizer
MODEL = "/models/qwen38fn-awq-g32"; BASE = "http://127.0.0.1:8000"
key = re.search(r"^api-key:\s*(\S+)", open("/opt/stack.yml", encoding="utf-8").read(), re.M).group(1)
H = {"Content-Type": "application/json", "Authorization": "Bearer " + key}
def post(path, body):
    req = urllib.request.Request(BASE + path, data=json.dumps(body).encode("utf-8"), headers=H)
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read().decode("utf-8"))
TOOLS = [
    {"type": "function", "function": {"name": "get_weather", "description": "Get the current weather for a city.",
     "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}}, "required": ["city", "unit"]}}},
    {"type": "function", "function": {"name": "search_docs", "description": "Search the product documentation.",
     "parameters": {"type": "object", "properties": {"query": {"type": "string"}, "limit": {"type": "integer"}}, "required": ["query"]}}},
]
hermes = '<tool_call>\n{"name": "get_weather", "arguments": {"city": "Rome", "unit": "fahrenheit"}}\n</tool_call>'
msgs = [{"role": "system", "content": "You are an assistant with tools. Use them whenever they answer the question. Format tool calls exactly as in the earlier turn."},
        {"role": "user", "content": "What's the weather in Rome right now? I need it in fahrenheit."},
        {"role": "assistant", "content": hermes},
        {"role": "user", "content": "Thanks. Now the same for Paris, in celsius."}]
tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
prompt = tok.apply_chat_template(msgs, tools=TOOLS, add_generation_prompt=True, tokenize=False, enable_thinking=False)
ids_server = post("/tokenize", {"model": "qwen3.8", "prompt": prompt, "add_special_tokens": False})["tokens"]
ids_local = tok(prompt, add_special_tokens=False)["input_ids"]
import hashlib
print("server /tokenize ids:", len(ids_server), "sha", hashlib.sha256(json.dumps(ids_server).encode()).hexdigest()[:16],
      "| local tokenizer ids:", len(ids_local), "same:", ids_server == ids_local)
print("last 24 ids:", ids_server[-24:])
for i in range(3):
    d = post("/v1/completions", {"model": "qwen3.8", "prompt": prompt, "max_tokens": 120, "temperature": 0})
    print(f"greedy #{i}:", repr(d["choices"][0]["text"][:230]), "| tokens", d["usage"]["completion_tokens"])
for label, prefix in (("style: after <tool_call>", "<tool_call>"), ("style: after <tool_call>\\n", "<tool_call>\n"),
                      ("JSON path: after the opening brace", "<tool_call>\n{"),):
    d = post("/v1/completions", {"model": "qwen3.8", "prompt": prompt + prefix, "max_tokens": 1, "temperature": 0, "logprobs": 8})
    lp = d["choices"][0]["logprobs"]["top_logprobs"][0]
    top = sorted(lp.items(), key=lambda kv: -kv[1])[:8]
    print(f"[{label}] " + " | ".join(f"{t!r} {v:.2f}" for t, v in top))
