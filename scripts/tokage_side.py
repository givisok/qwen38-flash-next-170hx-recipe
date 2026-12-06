#!/usr/bin/env python3
"""tokage_side.py [n=12] - in a side container (the fork tree as /work, the
model's tokenizer files at /extra/model, tokage's prompt at
/extra/tokage-prompt.txt when present, else one built here of the same size):
does one long tokenization get slower in a Python process that holds many
objects, and is the garbage collector why? Offer 8 of the 12-06 record: on the
rig the same /tokenize call cost an API process 11-13 % more CPU at 83 minutes
and 4,000 requests than at 24 minutes (17-26 % the night before, with a coarser
instrument), and nothing on the rig shows native stacks (py-spy 0.4.3 --native
fails there with UNW_EBADREG).

Every pass tokenizes the prompt n times exactly as the renderer calls the
tokenizer (through the cached tokenizer and its thread pool, the /tokenize
endpoint's options) and turns the ids into the endpoint's JSON n times; printed
per call: wall, the process's CPU, the time the garbage collector ran inside
the pass (gc.callbacks) and its collections per generation. Passes:
  fresh        the process as it is after the imports
  gc off       gc.disable(): what the collector costs the fresh process
  + 1M / + 5M  one / five million live lists kept - a used server's heap in
               number of tracked objects - collector on, then off
  freeze       gc.freeze() over the live objects (vLLM's engine does this at
               startup; the API server does not), collector on
  threshold    gc.set_threshold(100000, 50, 50), collector on
Lines start with TS |. Exit status 0 always: it measures.
"""
import gc
import json
import os
import statistics
import sys
import time

sys.path.insert(0, "/work")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fastapi.encoders import jsonable_encoder  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

from vllm.entrypoints.serve.tokenize.protocol import TokenizeResponse  # noqa: E402
from vllm.tokenizers.hf import get_cached_tokenizer, maybe_make_thread_pool  # noqa: E402

MAXLEN = 1_048_576
N = int(sys.argv[1]) if len(sys.argv) > 1 else 12


def say(s):
    print(f"TS | {s}", flush=True)


def rss_mib():
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024
    return 0.0


tok = get_cached_tokenizer(AutoTokenizer.from_pretrained("/extra/model"))
maybe_make_thread_pool(tok, 3)

if os.path.exists("/extra/tokage-prompt.txt"):
    prompt = open("/extra/tokage-prompt.txt", encoding="utf-8").read()
    where = "/extra/tokage-prompt.txt"
else:
    from ptc_shapes import Text  # noqa: E402

    text = Text(5)
    prompt = "<|im_start|>system\nТы — старший инженер сопровождения.\n\n" + text.of_tokens(600) + "<|im_end|>\n"
    for turn in range(14):
        prompt += f"<|im_start|>user\n{text.of_tokens(2600)}<|im_end|>\n<|im_start|>assistant\n"
        prompt += f"<think>\n{text.of_tokens(500)}\n</think>\n\n{text.of_tokens(2400)}<|im_end|>\n"
    prompt += "<|im_start|>assistant\n<think>\n"
    where = "built here"


def one():
    return list(tok(prompt, truncation=True, max_length=MAXLEN + 1, add_special_tokens=False)["input_ids"])


def answer(ids):
    return json.dumps(jsonable_encoder(TokenizeResponse(count=len(ids), max_model_len=MAXLEN, tokens=ids)))


gc_time = 0.0
collections = [0, 0, 0]


def on_gc(phase, info):
    global gc_time
    if phase == "start":
        on_gc.t0 = time.perf_counter()
    else:
        gc_time += time.perf_counter() - on_gc.t0
        collections[info["generation"]] += 1


on_gc.t0 = 0.0
gc.callbacks.append(on_gc)


def measure(name, fn, expect):
    global gc_time
    gc_time = 0.0
    collections[:] = [0, 0, 0]
    walls, cpus = [], []
    for _ in range(N):
        t0 = time.perf_counter()
        c1 = time.process_time()
        got = fn()
        cpus.append(time.process_time() - c1)
        walls.append(time.perf_counter() - t0)
        assert got == expect
    say(f"{name:34s} wall {statistics.median(walls) * 1000:6.1f} ms | CPU {statistics.median(cpus) * 1000:6.1f} ms per call "
        f"| gc {(gc_time / N) * 1000:6.2f} ms per call, collections per 100 calls: gen0 {collections[0] * 100 / N:5.1f} "
        f"gen1 {collections[1] * 100 / N:5.1f} gen2 {collections[2] * 100 / N:5.1f} | tracked objects {len(gc.get_objects()):9d} | RSS {rss_mib():5.0f} MiB")


ids = one()
wire = answer(ids)
say(f"prompt {len(ids)} tokens, {len(prompt)} chars ({where}); answer {len(wire) / 1024:.0f} KiB of JSON; "
    f"tokenizer {type(tok).__name__}; gc thresholds {gc.get_threshold()}; {N} calls per pass")


def both(label):
    measure(f"{label}: tokenize", one, ids)
    measure(f"{label}: the answer as JSON", lambda: answer(ids), wire)


both("fresh")
gc.disable()
both("gc off")
gc.enable()

bag = []
for millions in (1, 4):
    bag.extend([] for _ in range(millions * 1_000_000))
    both(f"+ {len(bag) // 1_000_000}M live lists, gc on")
    gc.disable()
    both(f"+ {len(bag) // 1_000_000}M live lists, gc off")
    gc.enable()

gc.collect()
gc.freeze()
both("freeze, gc on")
gc.unfreeze()
gc.collect()
gc.set_threshold(100000, 50, 50)
both("threshold 100000/50/50, gc on")
gc.set_threshold(700, 10, 10)
gc.collect()
both("again default, gc on")
del bag
gc.collect()
both("bag dropped, gc on")
say("done")
