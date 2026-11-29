"""The hermes-steered prompt recomputed from a cold prefix several times (cache_salt): does the model's
choice at its sensitive positions depend on the particular computation of the prefix?"""
import json, re, urllib.request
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
def top(lp, n=3):
    return " | ".join(f"{t!r} {v:.2f}" for t, v in sorted(lp.items(), key=lambda kv: -kv[1])[:n])
for i in range(6):
    salt = f"salt-{i}-7f3a9c"
    out = [f"salt {i}:"]
    d = post("/v1/completions", {"model": "qwen3.8", "prompt": prompt + "<tool_call>\n", "max_tokens": 1, "temperature": 0, "logprobs": 5, "cache_salt": salt})
    out.append(f"style [{top(d['choices'][0]['logprobs']['top_logprobs'][0])}] cached={d['usage']['prompt_tokens_details']['cached_tokens']}")
    d = post("/v1/completions", {"model": "qwen3.8", "prompt": prompt + '<tool_call>\n{"', "max_tokens": 1, "temperature": 0, "logprobs": 5, "cache_salt": salt})
    out.append(f"after {{\" [{top(d['choices'][0]['logprobs']['top_logprobs'][0])}] cached={d['usage']['prompt_tokens_details']['cached_tokens']}")
    d = post("/v1/completions", {"model": "qwen3.8", "prompt": prompt, "max_tokens": 120, "temperature": 0, "cache_salt": salt})
    out.append(f"greedy: {d['choices'][0]['text'][:120]!r}")
    print("\n   ".join(out))
