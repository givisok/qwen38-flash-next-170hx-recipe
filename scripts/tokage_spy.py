#!/usr/bin/env python3
"""tokage_spy.py <n> - tokage's two passes over the living API process with
py-spy over each (Python frames only: `--native` fails on the rig with
UNW_EBADREG), to see where a /tokenize call of the 77k-token prompt spends
the process's CPU - in the tokenizer, in the answer's serialization, elsewhere
- and whether the pass with another first line each time spends it differently
from the pass with the same prompt (2026-12-06: the first read 163.5 against
136.2 ms of CPU on a fresh process, 184.5 against 151.5 on a used one; the
prompt has no added tokens, so the prefix tokenization cache keeps nothing of
it and both passes are plain full tokenizations).

py-spy's pauses make the pass it records useless for timing: a clean run of
both passes without py-spy is printed first. Lines start with TS |. The key
comes from the environment and goes into a header only.
"""
import json
import os
import statistics
import subprocess
import sys
import time
import urllib.request
from collections import Counter

sys.path.insert(0, "/root/qwen38fn/tools")
import ab_batt  # noqa: E402

BASE = "http://127.0.0.1:8080"
KEY = os.environ["QWEN38FN_API_KEY"]
ab_batt._KEY = KEY
SPY = "/usr/local/bin/py-spy"
HZ = os.sysconf("SC_CLK_TCK")
OUT = "/root/qwen38fn/runs/nd/logs"
n = int(sys.argv[1]) if len(sys.argv) > 1 else 20

pid = None
for p in os.listdir("/proc"):
    try:
        cl = open(f"/proc/{p}/cmdline", "rb").read().replace(b"\0", b" ")
    except OSError:
        continue
    if cl.startswith(b"/usr/bin/python3 /usr/local/bin/vllm serve"):
        pid = int(p)
assert pid, "the API process was not found"


def say(s):
    print(f"TS | {s}", flush=True)


def cpu_ms():
    s = open(f"/proc/{pid}/stat").read()
    f = s[s.rindex(")") + 2:].split()
    return (int(f[11]) + int(f[12])) * 1000 / HZ


ru = open(ab_batt.RU_BLOCK_PATH, encoding="utf-8").read()
prefix = (ru + "\n\n") * 20 + "\n" + ab_batt.filler(36000, "PFX-0001")
text = prefix + "\n\n" + ab_batt.gen_text(1728, "ladder-1728-0") + ab_batt.OK_TAIL


def one(prompt):
    body = {"model": ab_batt.MODEL, "prompt": prompt, "add_special_tokens": False}
    req = urllib.request.Request(BASE + "/tokenize", data=json.dumps(body).encode("utf-8"), headers=ab_batt.hdr())
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=600) as r:
        json.loads(r.read().decode("utf-8"))
    return (time.time() - t0) * 1000


def variant(i, fresh):
    return (f"Запрос {i} от {time.strftime('%Y-%m-%dT%H:%M:%S')}:{os.urandom(6).hex()}\n\n" + text) if fresh else text


def run(fresh):
    walls = []
    c0 = cpu_ms()
    for i in range(n):
        walls.append(one(variant(i, fresh)))
        time.sleep(0.1)
    cpu = cpu_ms() - c0
    return statistics.median(walls), cpu / n


CLASSES = (
    ("the tokenizer", ("tokenize_prompt", "encode_with_special_tokens_mask")),
    ("the answer as JSON", ("jsonable_encoder", "serialize_response", "iter_chunks", "render")),
    ("the request's JSON", ("json.loads", "json_loads", "body")),
)


def classify(stack):
    for name, marks in CLASSES:
        if any(m in stack for m in marks):
            return name
    if "/vllm/" in stack or "uvicorn" in stack or "asyncio" in stack:
        return "other server code"
    return "outside the server's own code"


def spy_run(fresh, tag):
    raw = f"{OUT}/pyspy-tokage-{tag}.raw"
    rec = subprocess.Popen([SPY, "record", "--pid", str(pid), "--duration", str(int(n * 0.3) + 4), "--rate", "50", "--format", "raw",
                            "--output", raw], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(2)
    wall, cpu = run(fresh)
    rec.wait()
    counts, leaves, own = Counter(), Counter(), Counter()
    try:
        with open(raw, encoding="utf-8", errors="replace") as f:
            for line in f:
                stack, _, count = line.rstrip().rpartition(" ")
                if not count.isdigit():
                    continue
                frames = stack.split(";")
                counts[classify(stack)] += int(count)
                leaves[frames[-1]] += int(count)
                mine = [fr for fr in frames if "/vllm/" in fr or "fastapi" in fr or "starlette" in fr]
                if mine:
                    own[mine[-1]] += int(count)  # the server's own frame nearest to the work
    except OSError as e:
        say(f"   py-spy wrote nothing ({e!r})")
        return
    total = sum(counts.values())
    say(f"   py-spy over it: {total} samples, {cpu:.0f} ms of CPU per call by class:")
    for name, k in counts.most_common():
        say(f"      {name:28s} {k * 100 / total:5.1f} %  {cpu * k / total:6.1f} ms")
    for title, table in (("the leaf frames", leaves), ("the server's own frames nearest to the work", own)):
        for fr, k in table.most_common(7):
            say(f"      {k * 100 / total:5.1f} %  {title}: {fr[:110]}")


up_s = float(open("/proc/uptime").read().split()[0]) - int(open(f"/proc/{pid}/stat").read().rsplit(")", 1)[1].split()[19]) / HZ
say(f"API pid {pid}, up {up_s:.0f} s; n {n} per pass")
one("warm-up\n\n" + text)
for fresh in (True, False):
    name = "another first line" if fresh else "the same prompt"
    time.sleep(2)
    wall, cpu = run(fresh)
    say(f"clean, {name}: wall {wall:.1f} ms median, API CPU {cpu:.1f} ms per call")
for fresh, tag in ((True, "fresh"), (False, "same")):
    name = "another first line" if fresh else "the same prompt"
    time.sleep(2)
    wall, cpu = run(fresh)
    say(f"under py-spy, {name}: wall {wall:.1f} ms median, API CPU {cpu:.1f} ms per call (its pauses included)")
    spy_run(fresh, tag)
say("done")
