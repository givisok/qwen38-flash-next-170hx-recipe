#!/usr/bin/env python3
"""greedy-under-load.py - is a greedy answer the same alone and while other
requests decode beside it? (offer 54, 2026-12-11: greedy-check.py found the
candidate of the new base answering the same request at temperature 0 one
way alone and another way while the four probes ran beside it.)

  python3 -I greedy-under-load.py [STREAMS=6] [TOKENS=3000] [UNDER=10] [AFTER=4]

BEFORE pairs (2) of one greedy request - the battery's first code task,
300 tokens, temperature 0 - run alone; then STREAMS sampled streams of
TOKENS tokens start together, and after START_WAIT seconds (6) UNDER pairs
run back to back beside them; once the streams are over, AFTER pairs run
alone again. Every pair prints its line, identical or not, with the number
of streams still running at each of its two requests (a pair asked after
the streams ended is not a reading under load); a pair that could not be
asked is printed as "not read" and counted apart. The last line is the
summary. The exit code is 0 for a reading, 2 when nothing could be asked.
(The first version of this script, the one that ran on 2026-12-11, stopped
at the first differing pair and so told one pair where ten were planned -
runs/offer54-20261211.txt.)
Knobs for a test: BATTERY (the battery's module), START_WAIT and BEFORE.
The key is read by the battery's module from the environment
(QWEN38FN_API_KEY) and used in the Authorization header only; it is never
printed. stdlib only; nothing here touches the config, the container or
the trees. The battery's module is taken up to its first section: nothing
of the battery itself runs.
"""
import io
import os
import sys
import threading
import time

BATTERY = os.environ.get("BATTERY", "/root/qwen38fn/tools/std_battery.py")
STREAMS = int(sys.argv[1]) if len(sys.argv) > 1 else 6
TOKENS = int(sys.argv[2]) if len(sys.argv) > 2 else 3000
UNDER = int(sys.argv[3]) if len(sys.argv) > 3 else 10
AFTER = int(sys.argv[4]) if len(sys.argv) > 4 else 4
BEFORE = int(os.environ.get("BEFORE", "2"))
START_WAIT = float(os.environ.get("START_WAIT", "6"))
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
TASK = NS["TASKS"][0][1]
inflight = 0
lock = threading.Lock()


def greedy():
    """(text, cached tokens, error) of one greedy request; text is None when it could not be asked"""
    try:
        r = NS["post"]({"model": "qwen3.8", "prompt": TASK, "max_tokens": MAX_TOKENS, "temperature": 0})
    except Exception as e:   # a server going away closes the connection
        return None, None, f"{type(e).__name__}: {str(e)[:120]}"
    ch = r["choices"][0]
    usage = r.get("usage") or {}
    return ch["text"], (usage.get("prompt_tokens_details") or {}).get("cached_tokens"), None


def streams_now():
    with lock:
        return inflight


def pairs(tag, n):
    """n pairs back to back; prints every one. Returns (how many identical, how many not read)"""
    same_n = lost = 0
    for k in range(n):
        s0 = streams_now()
        a = greedy()
        s1 = streams_now()
        b = greedy()
        if a[0] is None or b[0] is None:
            lost += 1
            print(f"{tag} pair {k + 1}: not read | a: {a[2] or 'ok'} | b: {b[2] or 'ok'}")
            continue
        same = a[0] == b[0]
        same_n += same
        print(
            f"{tag} pair {k + 1}: identical={same} | bytes {len(a[0].encode())}/{len(b[0].encode())}"
            f" | cached {a[1]}/{b[1]} | streams in flight {s0}/{s1}"
        )
        if not same:
            m = min(len(a[0]), len(b[0]))
            i = next((j for j in range(m) if a[0][j] != b[0][j]), m)
            print(f"   the first difference at char {i} of {m}")
            print(f"   A: {a[0][max(0, i - 50):i + 50]!r}")
            print(f"   B: {b[0][max(0, i - 50):i + 50]!r}")
    return same_n, lost


def loader(k):
    """one stream of the load: TOKENS sampled tokens of a story over the battery's filler"""
    global inflight
    p = NS["filler"](1500, f"L54-{k}-{time.time_ns()}") + "\n\nWrite a long story about the inventory above."
    with lock:
        inflight += 1
    try:
        NS["post_stream"]({"model": "qwen3.8", "prompt": p, "max_tokens": TOKENS, "temperature": 0.7, "stream": True})
    except Exception as e:
        print(f"   stream {k} ended early: {type(e).__name__}: {str(e)[:120]}")
    finally:
        with lock:
            inflight -= 1


text, cached, err = greedy()
if text is None:
    print(f"nothing could be asked: {err}")
    sys.exit(2)
print(f"the first request alone: {len(text.encode())} bytes, cached {cached}; the load: {STREAMS} streams of {TOKENS} tokens")

res = {}
res["alone, before the load"] = pairs("alone, before the load", BEFORE)
th = [threading.Thread(target=loader, args=(k,)) for k in range(STREAMS)]
for t in th:
    t.start()
time.sleep(START_WAIT)
res["under load"] = pairs("under load", UNDER)
for t in th:
    t.join()
res["alone, after the load"] = pairs("alone, after the load", AFTER)


def rate(v):
    return f"{v[0]} identical, {v[1]} not read"


print(
    "SUMMARY greedy under load: "
    + "; ".join(f"{k}: {rate(v)}" for k, v in res.items())
    + f" | {STREAMS} streams of {TOKENS} tokens"
)
