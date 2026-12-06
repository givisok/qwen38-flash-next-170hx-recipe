#!/usr/bin/env python3
"""tokprobe_side.py - the parts of one /tokenize call of tokage's 77k-token
prompt, measured where they can be told apart (a side container: the served
tokenizer, the fork tree as /work, the prompt at /extra/tokage-prompt.txt): the
full tokenization, the prefix tokenization cache on a miss and on a hit, and
the answer of 77k ids turned into JSON. To read tokage's numbers on the living
API process right (offer 8 of the 12-06 record): what is tokenization there,
what is the rest of the call. Lines start with TP |.

usage (inside the test image, beside the serving container):
  EXTRA=<dir with tokage-prompt.txt> bash runs/nd/pub/tree_run.sh tokprobe <tree> 1 "python3 /extra/tokprobe_side.py"
tokage-prompt.txt is tokage.py's prompt: tools/make_tokage_prompt.py writes it.
Exit status 0 always: it measures.
"""
from __future__ import annotations

import json
import os
import sys
import time

sys.path.insert(0, "/work")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fastapi.encoders import jsonable_encoder  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

from vllm.entrypoints.serve.tokenize.protocol import TokenizeResponse  # noqa: E402
from vllm.renderers.hf import tokenize_prompt  # noqa: E402
from vllm.renderers.params import TokenizeParams  # noqa: E402
from vllm.renderers.prefix_token_cache import WINDOW, PrefixTokenizeCache  # noqa: E402
from vllm.tokenizers.hf import get_cached_tokenizer, maybe_make_thread_pool  # noqa: E402

MAXLEN = 1_048_576
KW = dict(truncation=True, max_length=MAXLEN + 1, add_special_tokens=False)


def say(s):
    print(f"TP | {s}", flush=True)


prompt = open("/extra/tokage-prompt.txt", encoding="utf-8").read()
tok = get_cached_tokenizer(AutoTokenizer.from_pretrained("/extra/model"))
maybe_make_thread_pool(tok, 3)  # what BaseRenderer does: the renderer's workers + 1
cache = PrefixTokenizeCache.maybe_create(tok)
assert cache is not None, "the served tokenizer did not qualify"
PARAMS = TokenizeParams(max_total_tokens=MAXLEN)


def timed(fn):
    """fn() once: (result, wall ms, CPU ms)."""
    c0, t0 = time.process_time(), time.perf_counter()
    out = fn()
    return out, (time.perf_counter() - t0) * 1000, (time.process_time() - c0) * 1000


def best(fn, k=5):
    """fn() k times: (last result, least wall ms, least CPU ms)."""
    out = wall = cpu = None
    for _ in range(k):
        out, w, c = timed(fn)
        wall, cpu = w if wall is None else min(wall, w), c if cpu is None else min(cpu, c)
    return out, wall, cpu


def show(name, wall, cpu):
    say(f"{name:46s} least wall {wall:7.1f} ms | least CPU {cpu:7.1f} ms")


def serve(text):
    return list(tokenize_prompt(tok, {"prompt": text}, PARAMS, prefix_cache=cache)["prompt_token_ids"])


def counters(before):
    return f"hits {cache.hits - before[0]}, misses {cache.misses - before[1]}, self-checks {cache.selfchecks - before[2]}"


# 1. the full tokenization: the call the hook makes without the cache
ids, w, c = best(lambda: list(tok(prompt, **KW)["input_ids"]))
show("full tokenization (the tokenizer's call)", w, c)
window = list(cache._re.finditer(prompt, max(0, len(prompt) - WINDOW)))
say(f"   {len(ids)} tokens, {len(prompt)} chars; added tokens in the prompt: {len(list(cache._re.finditer(prompt)))}, "
    f"in its last WINDOW ({WINDOW} chars): {len(window)}")

# 2. through the hook, with the cache
before = (cache.hits, cache.misses, cache.selfchecks)
assert serve(prompt) == ids, "the cache gave other ids"
say(f"the prompt's first call through the hook: {counters(before)}; groups kept {len(cache._groups)}")
nonce = f"Запрос {time.time_ns()}\n\n" + prompt
assert serve(nonce) == list(tok(nonce, **KW)["input_ids"]), "the cache gave other ids on a miss"
cache._selfcheck_first = cache._selfcheck_every = 0  # the time of a hit without its check

before = (cache.hits, cache.misses, cache.selfchecks)
_, w, c = best(lambda: serve(prompt))
show("the same prompt again (through the hook)", w, c)
say(f"   {counters(before)}")

before = (cache.hits, cache.misses, cache.selfchecks)
wall = cpu = None
for _ in range(5):
    _, w, c = timed(lambda q_=None: serve(f"Запрос {time.time_ns()}\n\n" + prompt))
    wall, cpu = w if wall is None else min(wall, w), c if cpu is None else min(cpu, c)
show("another first line (through the hook)", wall, cpu)
if window:
    say(f"   {counters(before)}; a miss encodes once more from the end of the first added token of the window: "
        f"{len(prompt) - window[0].end()} chars")
else:
    say(f"   {counters(before)}; no added token in the last WINDOW: a miss encodes nothing again and keeps nothing")

# 3. the answer: the endpoint's model with 77k ids, through FastAPI's encoder, as JSON
enc, w, c = best(lambda: jsonable_encoder(TokenizeResponse(count=len(ids), max_model_len=MAXLEN, tokens=ids)))
show("the response model through jsonable_encoder", w, c)
s, w, c = best(lambda: json.dumps(enc))
show("json.dumps of it", w, c)
say(f"   {len(s) / 1024:.0f} KiB of JSON")
_, w, c = best(lambda: json.dumps(json.loads(json.dumps({"model": "qwen3.8", "prompt": prompt, "add_special_tokens": False}))))
show("the request: json.loads and json.dumps of it", w, c)
say("done")
