"""In-context pattern imitation, point by point: after one worked example, does the model continue a second
one with the same keys? Printed: the top-4 candidates for the next token, twice (two cold recomputations)."""
import json, re, urllib.request
MODEL_BASE = "http://127.0.0.1:8000"
key = re.search(r"^api-key:\s*(\S+)", open("/opt/stack.yml", encoding="utf-8").read(), re.M).group(1)
H = {"Content-Type": "application/json", "Authorization": "Bearer " + key}
def post(path, body):
    req = urllib.request.Request(MODEL_BASE + path, data=json.dumps(body).encode("utf-8"), headers=H)
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read().decode("utf-8"))
W = "zephyr cobalt larch onyx quokka vellum sprocket thistle"
SENT = "the vellum sprocket creaked under seven cobalt weights"
P = [
  ("I1 json-keys", 'Config:\n{"version": "1", "debug": true}\n\nConfig 2:\n{"', "version"),
  ("I2 tool-json", 'Record:\n{"name": "foo", "arguments": {"a": 1}}\n\nRecord 2:\n{"', "name"),
  ("I3 fn-keyed-json", 'Record:\n{"foo": {"a": 1}}\n\nRecord 2:\n{"', "foo"),
  ("I4 xml-attrs", '<item id="1" kind="x"/>\n<item id="2" kind="y"/>\n<item ', "id"),
  ("I5 yaml-keys", "name: a\nvalue: 1\n\nname: b\n", "value"),
  ("I6 edit-json", 'edit 1:\n{"path": "a.py", "old": "x", "new": "y"}\n\nedit 2:\n{"', "path"),
  ("I7 russian-keys", "Имя: Иван\nВозраст: 30\n\nИмя: Пётр\n", "Возраст"),
  ("I8 exact-phrase", f"Notes: {SENT}.\n\nOnce more, word for word: the vellum sprocket ", "creaked"),
  ("I9 hermes-in-document", 'Example of a call:\n{"name": "get_weather", "arguments": {"city": "Rome", "unit": "fahrenheit"}}\nEnd of example.\n\nAnother call:\n<tool_call>\n{"', "name"),
  ("I10 fn-keyed-in-document", 'Example of a call:\n{"get_weather": {"city": "Rome", "unit": "fahrenheit"}}\nEnd of example.\n\nAnother call:\n<tool_call>\n{"', "get_weather"),
  ("I11 args-order", 'call:\n<tool_call>\n<function=read_file>\n<parameter=path>\na.py\n</parameter>\n<parameter=encoding>\nutf-8\n</parameter>\n</function>\n</tool_call>\n\ncall 2:\n<tool_call>\n<function=read_file>\n<parameter=', "path"),
  ("I12 ru-prose-style", "Дождь стучал по крыше, и кот спал на подоконнике.\nСнег скрипел под ногами, и", "собака"),
]
for name, text, want in P:
    outs = []
    for salt in range(2):
        d = post("/v1/completions", {"model": "qwen3.8", "prompt": text, "max_tokens": 1, "temperature": 0, "logprobs": 6, "cache_salt": f"im-{name}-{salt}-91ab"})
        lp = d["choices"][0]["logprobs"]["top_logprobs"][0]
        top = sorted(lp.items(), key=lambda kv: -kv[1])
        wl = {t: v for t, v in top}
        wv = max((v for t, v in top if want.lower().lstrip("возраст") in t.lower() or t.strip().lower().lstrip("«").startswith(want.lower()[:3])), default=None)
        outs.append(" | ".join(f"{t!r} {v:.2f}" for t, v in top[:4]) + (f"  [want {want!r}: {wv:.2f}]" if wv is not None else f"  [want {want!r}: not in top-6]"))
    print(f"{name} (want {want!r})\n    salt 0: {outs[0]}\n    salt 1: {outs[1]}")
