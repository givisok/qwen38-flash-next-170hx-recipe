#!/usr/bin/env python3
"""smt_side.py <label> - the tokenization of tokage's 77k-token prompt by the
served tokenizer, on the CPU the caller pinned this process to: 7 calls, wall
and the thread's own CPU time per call. Run by smt_side.sh with the
hyperthread sibling idle, busy and with another CPU busy (offer 8 of the
12-06 record: is the pass-to-pass spread of a tokenization's cost the
sibling?). Lines start with SM |."""
import statistics
import sys
import time

from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("/extra/model")
prompt = open("/extra/tokage-prompt.txt", encoding="utf-8").read()


def one():
    t0, c0 = time.perf_counter(), time.thread_time()
    ids = tok(prompt, truncation=True, max_length=1_048_577, add_special_tokens=False)["input_ids"]
    return (time.perf_counter() - t0) * 1000, (time.thread_time() - c0) * 1000, len(ids)


one()
rows = [one() for _ in range(7)]
walls, cpus = [r[0] for r in rows], [r[1] for r in rows]
cpu = open("/proc/self/stat").read().rsplit(")", 1)[1].split()[36]
print(f"SM | {sys.argv[1]:28s} on cpu {int(cpu):2d}: {rows[0][2]} tokens; wall ms median {statistics.median(walls):6.1f} min {min(walls):6.1f} | "
      f"the thread's CPU ms median {statistics.median(cpus):6.1f} min {min(cpus):6.1f}", flush=True)
