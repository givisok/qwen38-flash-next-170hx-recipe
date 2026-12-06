#!/usr/bin/env python3
# Repo copy of the rig's runs/nd/pub/cold_reps.py (2026-12-06).
"""cold_reps.py <tokens> <reps> - the cold prefill of a nonce'd prompt of about
<tokens> tokens, <reps> times (ab_batt's cold section's request): prints every
TTFT in seconds with the prompt's token count, then the median. The key stays
in ab_batt's own helper (read from the stack yml, used in a header only)."""
import statistics
import sys
import time

sys.path.insert(0, "/root/qwen38fn/tools")
import ab_batt  # noqa: E402

n = int(sys.argv[1])
k = int(sys.argv[2]) if len(sys.argv) > 2 else 5
ts = []
for i in range(k):
    nonce = f"cold{n}-r{i}-{time.time_ns()}"
    text = f"[ref {nonce}] " + ab_batt.filler(n, nonce) + "\n\nSummarize the records above in one sentence."
    r = ab_batt.chat_stream(text, max_tokens=8)
    ts.append(r["ttft"])
    print(f"~{n} #{i}: ttft {r['ttft']:.3f}s prompt {r['prompt_tokens']} cached {r['cached_tokens']} new {ab_batt.new_tokens(r)}", flush=True)
    time.sleep(3)
print(f"median {statistics.median(ts):.3f}s of {k}")
