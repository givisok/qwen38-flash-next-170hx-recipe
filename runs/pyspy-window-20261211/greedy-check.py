#!/usr/bin/env python3
"""greedy-check.py - is greedy decoding reproducible on the stack that serves?
(offer 54, 2026-12-11: the trial's battery found two identical requests at
temperature 0 answering differently on the candidate of the new base.)

  python3 -I greedy-check.py [PAIRS=5] [FRESH=3] > out.txt

  1. battery: the battery's own check, PAIRS times over - its first code
     task (tools/std_battery.py's TASKS[0]), temperature 0, 300 tokens,
     twice back to back; both requests come from the cached prefix.
  2. fresh: FRESH fresh prompts (about 4,000 tokens of the battery's filler
     with a nonce of their own and a task), each asked twice - the first
     cold, the second from the cache.
  3. cold-cold: the same fresh prompts, two requests with different cache
     salts, so that neither finds the other's blocks (when the server
     honours the salt; the cached tokens of each request say whether it did).
  4. short: a prompt of a few words, three pairs, 300 tokens.
Each pair prints one line: identical or not, the lengths, the prompt and the
cached tokens of each request, the finish reasons; a pair that differs
prints its first difference with 50 characters around it. The last line is
the summary. The exit code is 0 for a reading, 2 when nothing could be asked.
The key is read by the battery's own module from the environment
(QWEN38FN_API_KEY) and used in the Authorization header only; it is never
printed. stdlib only; nothing here touches the config, the container or the
trees. The battery's module is taken up to its first section: nothing of
the battery itself runs.
"""
import io
import json
import sys
import time
import urllib.error
import urllib.request

BATTERY = "/root/qwen38fn/tools/std_battery.py"
PAIRS = int(sys.argv[1]) if len(sys.argv) > 1 else 5
FRESH = int(sys.argv[2]) if len(sys.argv) > 2 else 3
MAX_TOKENS = 300


def battery():
    """the battery's functions and its first task, without running it"""
    src = open(BATTERY, encoding="utf-8").read()
    head = src.split('print("=== 1. SOLO TG')[0]
    ns = {}
    keep = sys.stdout
    sys.stdout = io.StringIO()   # the head prints the PLE status line: not ours
    try:
        exec(compile(head, "std_battery-head", "exec"), ns)
    finally:
        sys.stdout = keep
    return ns


NS = battery()
BASE = NS["BASE"]


def ask(prompt, salt=None):
    """(text, cached tokens, prompt tokens, finish) of one greedy request"""
    body = {"model": "qwen3.8", "prompt": prompt, "temperature": 0, "max_tokens": MAX_TOKENS}
    if salt:
        body["cache_salt"] = salt
    req = urllib.request.Request(
        BASE + "/v1/completions", data=json.dumps(body).encode(), headers=NS["H"]
    )
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            d = json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        msg = e.read().decode(errors="replace")[:200]
        return f"!HTTP {e.code}: {msg}", None, None, None
    ch = d["choices"][0]
    u = d.get("usage") or {}
    det = u.get("prompt_tokens_details") or {}
    return ch["text"], det.get("cached_tokens"), u.get("prompt_tokens"), ch.get("finish_reason")


def pair(label, make):
    a, b = make(0), make(1)
    same = a[0] == b[0]
    n = min(len(a[0]), len(b[0]))
    i = next((k for k in range(n) if a[0][k] != b[0][k]), n)
    print(
        f"{label}: identical={same} | bytes {len(a[0].encode())}/{len(b[0].encode())},"
        f" chars {len(a[0])}/{len(b[0])} | prompt tokens {a[2]}/{b[2]}, cached {a[1]}/{b[1]}"
        f" | finish {a[3]}/{b[3]}"
    )
    if not same:
        print(f"   the first difference at char {i} of {n}")
        print(f"   A: {a[0][max(0, i - 50):i + 50]!r}")
        print(f"   B: {b[0][max(0, i - 50):i + 50]!r}")
    return same


res = {"battery": [], "fresh": [], "cold-cold": [], "short": []}
task0 = NS["TASKS"][0][1]
fresh = [
    NS["filler"](4000, f"G54-{k}-{time.time_ns()}")
    + "\n\nList the inventory records above as a Python list of tuples, then sort it by the second field. Reply with code only."
    for k in range(FRESH)
]
short = "Write a Python function that sorts a list of dictionaries by the key 'name'. Reply with code only."
first = ask(task0)
if first[1] is None:
    print(f"nothing could be asked: {first[0]}")
    sys.exit(2)
for k in range(PAIRS):
    res["battery"].append(pair(f"battery pair {k + 1}", lambda j, p=task0: ask(p)))
for k, p in enumerate(fresh):
    res["fresh"].append(pair(f"fresh pair {k + 1} (cold, then cached)", lambda j, q=p: ask(q)))
salt_ok = True
for k, p in enumerate(fresh):
    r = pair(
        f"cold-cold pair {k + 1} (two salts)",
        lambda j, q=p: ask(q, salt=f"g54-{time.time_ns()}-{j}"),
    )
    res["cold-cold"].append(r)
for k in range(3):
    res["short"].append(pair(f"short pair {k + 1}", lambda j: ask(short)))


def rate(xs):
    return f"{sum(1 for x in xs if x)} of {len(xs)} identical"


print(
    "SUMMARY greedy: "
    + "; ".join(f"{k}: {rate(v)}" for k, v in res.items())
    + f" | the first request: prompt tokens {first[2]}, cached {first[1]}"
)
