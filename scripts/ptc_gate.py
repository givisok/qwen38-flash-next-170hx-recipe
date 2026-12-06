#!/usr/bin/env python3
"""ptc_gate.py - the prefix tokenization cache against the SERVED tokenizer and
chat template, in a side container (CPU only): the ids the cache gives must
equal the full tokenization, conversation after conversation, and then what it
saves in time. The tokenizer goes through vLLM's own wrappers (the cached
tokenizer, the thread pool the renderer makes), the prompts through the
tokenizer's apply_chat_template - the call vLLM's renderer makes - and the ids
through vllm.renderers.hf.tokenize_prompt with the cache: the hook itself.

Beside the verdict it writes live-ref.json beside itself: the rendered text and
the ids of a few prompts, for ptc_live.py to check the serving container
against something made outside of it.

Its last section times what a miss costs beyond the full tokenization (offer 9
of the 12-06 record): the cache encodes a part of the prompt once more to learn
where its boundaries fall among the tokens - the same prompt with another first
line each time, so that nothing of it is known, against the full tokenization.

usage (inside the test image, the fork tree as /work, the model's tokenizer
files at /extra/model):   python3 /extra/ptc_gate.py [--big]
Exit status 0 when every prompt matched. live-ref.json goes beside the script
(inside a container: to /extra-rw, when tree_run.sh was given EXTRA_RW).
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time

os.environ.setdefault("VLLM_PREFIX_TOKENIZE_CACHE_SELFCHECK_FIRST", "100000000")  # every hit checked
sys.path.insert(0, "/work")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

from transformers import AutoTokenizer  # noqa: E402

from ptc_shapes import LIVE_REF, Text, build_shapes, ends  # noqa: E402
from vllm.renderers.hf import tokenize_prompt  # noqa: E402
from vllm.renderers.params import TokenizeParams  # noqa: E402
from vllm.renderers.prefix_token_cache import PrefixTokenizeCache  # noqa: E402
from vllm.tokenizers.hf import get_cached_tokenizer, maybe_make_thread_pool  # noqa: E402

MODEL = "/extra/model"
MAXLEN = 1_048_576
PARAMS = TokenizeParams(max_total_tokens=MAXLEN)


def rss_mib() -> float:
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024
    return 0.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--big", action="store_true", help="also one conversation of about a million tokens")
    ap.add_argument("--seed", type=int, default=5)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(MODEL)
    tok = get_cached_tokenizer(tok)
    maybe_make_thread_pool(tok, 3)  # what BaseRenderer does: the renderer's workers + 1
    print(f"tokenizer: {type(tok).__name__}, is_fast {tok.is_fast}, added tokens {len(tok.added_tokens_decoder)}")
    cache = PrefixTokenizeCache.maybe_create(tok)
    assert cache is not None, "the served tokenizer did not qualify"

    def full(text: str) -> list[int]:
        return list(tok(text, truncation=True, max_length=MAXLEN + 1, add_special_tokens=True)["input_ids"])

    def serve(text: str) -> list[int]:
        out = tokenize_prompt(tok, {"prompt": text}, PARAMS, prefix_cache=cache)
        return list(out["prompt_token_ids"])

    def _timed(fn, p: str, expect: list[int]) -> float:
        t0 = time.perf_counter()
        got = fn(p)
        dt = time.perf_counter() - t0
        assert got == expect, "a timed call gave other ids"
        return dt

    def render(messages: list[dict], **kw) -> str:
        return tok.apply_chat_template(messages, tools=kw.pop("tools", None), add_generation_prompt=True, tokenize=False, **kw)

    shapes = build_shapes(Text(args.seed), big=args.big)

    # the gates: every prompt of every conversation, through the cache, against
    # the full tokenization (every hit checks itself here: see the env above)
    total = hits = 0
    longest: list[tuple[str, int, float, float]] = []
    rendered: dict[str, str] = {}
    live: dict[str, dict] = {}
    checks = (cache._selfcheck_first, cache._selfcheck_every)
    for name, msgs, kw in shapes:
        before = (cache.hits, cache.misses)
        e = ends(msgs)
        expect_last: list[int] = []
        for k in e:
            p = render(msgs[:k], **dict(kw))
            expect = full(p)
            got = serve(p)
            if got != expect:
                first = next((i for i, (a, b) in enumerate(zip(got, expect)) if a != b), min(len(got), len(expect)))
                print(f"FAIL {name} prompt {k}: lengths {len(got)} and {len(expect)}, first difference at token {first}")
                return 1
            total += 1
            expect_last = expect
        # the time: this conversation's last prompt, a hit without its check
        # against the full tokenization, the best of three each
        p = render(msgs[:e[-1]], **dict(kw))
        expect = full(p)
        assert expect == expect_last
        if name in LIVE_REF:
            live[name] = {"text": p, "ids": expect, "chat_template_kwargs": {k: v for k, v in kw.items() if k != "tools"}}
        cache._selfcheck_first = cache._selfcheck_every = 0
        t_hit = min(_timed(serve, p, expect) for _ in range(3))
        t_full = min(_timed(full, p, expect) for _ in range(3))
        cache._selfcheck_first, cache._selfcheck_every = checks
        h, m = cache.hits - before[0], cache.misses - before[1]
        hits += h
        longest.append((name, len(expect), t_full, t_hit))
        rendered[name] = p
        print(f"{name}: {len(e)} prompts, hits {h}, misses {m}; the last prompt {len(expect)} tokens: "
              f"full {t_full * 1000:.0f} ms, cached {t_hit * 1000:.0f} ms", flush=True)

    # 4. forks, rewritten history, retries, two conversations interleaved
    text = Text(77)
    system = "Ты — старший инженер сопровождения.\n\n" + text.of_tokens(600)
    base = [{"role": "system", "content": system + "\n\nВилки."}, {"role": "user", "content": text.of_tokens(3000)}]
    a = base + [{"role": "assistant", "content": text.of_tokens(900)}, {"role": "user", "content": text.of_tokens(700)}]
    b = base + [{"role": "assistant", "content": text.of_tokens(1200)}, {"role": "user", "content": text.of_tokens(400)}]
    e_ = [{"role": "system", "content": system}, {"role": "user", "content": text.of_tokens(900)}, {"role": "user", "content": text.of_tokens(700)}]
    for msgs in (a, b, a, b, e_, e_, a):
        p = render(msgs, enable_thinking=True, preserve_thinking=True)
        if serve(p) != full(p):
            print("FAIL in the forks")
            return 1
        total += 1

    # the memory the cache holds at this point, and the process's
    held = 0
    for g in cache._groups.values():
        held += sys.getsizeof(g.ids) + sum(sys.getsizeof(i) for i in g.ids if i >= 257) + sys.getsizeof(g.text)
    print(f"cache memory: {len(cache._groups)} groups, {cache._ntokens} tokens, {cache._nchars} chars: "
          f"about {held / 2**20:.0f} MiB of Python objects; process RSS {rss_mib():.0f} MiB", flush=True)

    report = {
        "prompts": total, "hits": cache.hits, "misses": cache.misses, "tokens_reused": cache.tokens_reused,
        "selfchecks": cache.selfchecks, "selfcheck_failures": cache.selfcheck_failures,
        "evictions": cache.evictions, "groups": len(cache._groups), "tokens_in_cache": cache._ntokens,
        "chars_in_cache": cache._nchars, "disabled_reason": cache.disabled_reason,
        "rss_mib": round(rss_mib()), "cache_mib": round(held / 2**20),
        "per_shape": [{"name": n, "tokens": t, "full_ms": round(f * 1000, 1), "cached_ms": round(s * 1000, 1)} for n, t, f, s in longest],
    }

    # 5. what a miss costs beyond the full tokenization: the price of learning
    # where the added tokens fall among the new tokens (the cache encodes a
    # part of the prompt once more). The same prompt with another first line
    # each time, so that nothing of it is known; the best of three each. The
    # report above was taken before this: these misses evict by the cap.
    a_miss = []
    for name in ("prose v2 c1", "77k", "1M"):
        if name not in rendered:
            continue
        p = rendered[name]
        expect = full(p)
        t_full = min(_timed(full, p, expect) for _ in range(3))

        def one_miss() -> float:
            q_ = f"Запрос {name} {time.time_ns()}\n\n" + p
            return _timed(serve, q_, full(q_))

        t_miss = min(one_miss() for _ in range(3))
        a_miss.append({"name": name, "tokens": len(expect), "full_ms": round(t_full * 1000, 1), "miss_ms": round(t_miss * 1000, 1),
                       "overhead_ms": round((t_miss - t_full) * 1000, 1), "overhead_pct": round((t_miss / t_full - 1) * 100, 1)})
        print(f"a miss {name}: {len(expect)} tokens: full {t_full * 1000:.0f} ms, the cache on a miss {t_miss * 1000:.0f} ms "
              f"({(t_miss / t_full - 1) * 100:+.0f} %)", flush=True)
    report["a_miss"] = a_miss
    print(json.dumps(report, ensure_ascii=False))
    ok = cache.selfcheck_failures == 0 and cache.disabled_reason is None and hits > 0
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "live-ref.json")
    if os.path.isdir("/extra-rw") and os.access("/extra-rw", os.W_OK):
        out = "/extra-rw/live-ref.json"  # tree_run.sh's EXTRA_RW
    if args.big and os.access(os.path.dirname(out), os.W_OK):
        with open(out, "w", encoding="utf-8") as f:
            json.dump(live, f, ensure_ascii=False)
        print(f"wrote {out}: " + ", ".join(f"{k} {len(v['ids'])} tokens" for k, v in live.items()))
    print("PTC GATE", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
