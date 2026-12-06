#!/usr/bin/env python3
"""tokage.py <tag> <n> [spy] - what one full tokenization of a long prompt
costs the API process, to compare a fresh one with one that has served
thousands of requests (2026-12-06, offer 8). The long prompt (ab_batt's ladder
prefix + its tail, about 77k tokens) goes n times through /tokenize, every time
with another first line, so that nothing of an earlier call can be reused: a
full tokenization on any tree. Around it: the API process's CPU time (all its
threads). Then the same prompt unchanged n times (on a tree with the prefix
tokenization cache: a hit). Printed per pass: wall and CPU ms per call
(median / min / p90). With "spy": py-spy records the API process with native
stacks over the first pass (only threads that are on a core; its pauses make
that pass's timings useless, the second pass is clean). Lines start with TA |.
The key comes from the environment and goes into a header only.
"""
import json
import os
import statistics
import subprocess
import sys
import time
import urllib.request

sys.path.insert(0, "/root/qwen38fn/tools")
import ab_batt  # noqa: E402

BASE = "http://127.0.0.1:8080"
KEY = os.environ["QWEN38FN_API_KEY"]
ab_batt._KEY = KEY
SPY = "/usr/local/bin/py-spy"
HZ = os.sysconf("SC_CLK_TCK")
tag, n = sys.argv[1], int(sys.argv[2])
spy = len(sys.argv) > 3 and sys.argv[3] == "spy"

pid = None
for p in os.listdir("/proc"):
    try:
        cl = open(f"/proc/{p}/cmdline", "rb").read().replace(b"\0", b" ")
    except OSError:
        continue
    if cl.startswith(b"/usr/bin/python3 /usr/local/bin/vllm serve"):
        pid = p
        break
assert pid, "the API process was not found"


def cpu_ms():  # the whole process: for a thread-group leader /proc/<pid>/stat sums its threads
    s = open(f"/proc/{pid}/stat").read()
    f = s[s.rindex(")") + 2 :].split()
    return (int(f[11]) + int(f[12])) * 1000 / HZ


def rss():
    with open(f"/proc/{pid}/status") as fh:
        d = dict(ln.split(":", 1) for ln in fh if ":" in ln)
    return d["VmRSS"].split()[0], d["RssAnon"].split()[0], d["Threads"].split()[0]


ru = open(ab_batt.RU_BLOCK_PATH, encoding="utf-8").read()
prefix = (ru + "\n\n") * 20 + "\n" + ab_batt.filler(36000, "PFX-0001")
text = prefix + "\n\n" + ab_batt.gen_text(1728, "ladder-1728-0") + ab_batt.OK_TAIL


def one(prompt):
    body = {"model": ab_batt.MODEL, "prompt": prompt, "add_special_tokens": False}
    req = urllib.request.Request(BASE + "/tokenize", data=json.dumps(body).encode("utf-8"), headers=ab_batt.hdr())
    t0 = time.time()
    c0 = cpu_ms()
    with urllib.request.urlopen(req, timeout=600) as r:
        out = json.loads(r.read().decode("utf-8"))
    c1 = cpu_ms()
    return (time.time() - t0) * 1000, c1 - c0, out.get("count")


def q(xs, k=0.9):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(len(xs) * k))]


def show(name, rows, mean_cpu):
    """The pass's numbers. The process's CPU is read at 10 ms steps, so the
    mean over the pass is the number to compare; the per-call ones are coarse."""
    w = [r[0] for r in rows]
    print(f"TA | {tag} {name}: n {len(rows)}, prompt tokens {rows[0][2]}; wall ms {statistics.median(w):.1f} / {min(w):.1f} / {q(w):.1f} (median / min / p90); "
          f"API CPU {mean_cpu:.1f} ms per call over the pass; CPU per wall {mean_cpu / statistics.median(w):.2f}", flush=True)
    return mean_cpu


one("warm-up\n\n" + text)
r0 = rss()
up_s = float(open("/proc/uptime").read().split()[0]) - int(open(f"/proc/{pid}/stat").read().rsplit(")", 1)[1].split()[19]) / HZ
print(f"TA | {tag}: API pid {pid}, up {up_s:.0f} s; VmRSS {int(r0[0]) // 1024} MiB, RssAnon {int(r0[1]) // 1024} MiB, threads {r0[2]}", flush=True)

rec = None
if spy:
    rec = subprocess.Popen([SPY, "record", "--pid", pid, "--duration", str(6 + n // 3), "--rate", "50", "--native", "--format", "raw",
                            "--output", f"/root/qwen38fn/runs/nd/logs/pyspy-age-{tag}-api-native.raw"],
                           stdout=open(f"/root/qwen38fn/runs/nd/logs/pyspy-age-{tag}-api-native.out", "w"), stderr=subprocess.STDOUT)
    time.sleep(2)
rows = []
c0 = cpu_ms()
t0 = time.time()
for i in range(n):
    rows.append(one(f"Запрос {i} от {time.strftime('%Y-%m-%dT%H:%M:%S')}:{os.urandom(6).hex()}\n\n" + text))
    time.sleep(0.1)
cpu_pass, wall_pass = cpu_ms() - c0, time.time() - t0
miss = show("every call a full tokenization (another first line)", rows, cpu_pass / n)
if rec is not None:
    rec.wait()
    print(f"TA | {tag}: py-spy --native: {' '.join(open(f'/root/qwen38fn/runs/nd/logs/pyspy-age-{tag}-api-native.out').read().split()[-8:])}", flush=True)
time.sleep(3)
rows = []
c0 = cpu_ms()
for _ in range(n):
    rows.append(one(text))
    time.sleep(0.1)
hit = show("the same prompt again (what the tree makes of it)", rows, (cpu_ms() - c0) / n)
print(f"TA | {tag}: the API process's CPU per call: full tokenization {miss:.1f} ms, same prompt {hit:.1f} ms; " + ("py-spy ran over the first pass: its number carries its pauses" if spy else "clean pass"))
