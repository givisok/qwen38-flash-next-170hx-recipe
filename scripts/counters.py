#!/usr/bin/env python3
"""Per-window spec-decode counters of two arms (inside CT 101): steps, draft
rows, accepted tokens, time; medians and totals. usage: counters.py <tag> [<tag>]"""
import json
import statistics
import sys

KEYS = ("drafts", "draft_tokens", "accepted", "iters", "gen_tokens", "t")


def load(tag):
    rows = []
    for i in range(1, 7):
        a = json.load(open(f"{tag}.pre{i}.json"))
        b = json.load(open(f"{tag}.post{i}.json"))
        rows.append({k: b[k] - a[k] for k in KEYS})
    return rows


R = {}
for tag in sys.argv[1:]:
    rows = load(tag)
    R[tag] = rows
    print(tag)
    print("  per window: iters | drafts | draft_tokens | accepted | gen_tokens | wall s | ms/iter | gen/iter | draft_tok/iter | draft_tok/draft | acc/draft_tok | gen tok/s")
    for r in rows:
        print(f"    {r['iters']:6.0f} | {r['drafts']:6.0f} | {r['draft_tokens']:7.0f} | {r['accepted']:7.0f} | "
              f"{r['gen_tokens']:6.0f} | {r['t']:6.1f} | {1000 * r['t'] / r['iters']:6.2f} | {r['gen_tokens'] / r['iters']:6.3f} | "
              f"{r['draft_tokens'] / r['iters']:6.2f} | {r['draft_tokens'] / r['drafts']:5.2f} | {r['accepted'] / r['draft_tokens']:6.3f} | "
              f"{r['gen_tokens'] / r['t']:7.1f}")
print("totals over the 6 windows:")
for tag, rows in R.items():
    s = {k: sum(r[k] for r in rows) for k in KEYS}
    print(f"  {tag}: iters {s['iters']:.0f} drafts {s['drafts']:.0f} draft_tokens {s['draft_tokens']:.0f} accepted {s['accepted']:.0f} "
          f"gen {s['gen_tokens']:.0f} wall {s['t']:.1f}s")
    print(f"      ms/iter {1000 * s['t'] / s['iters']:.3f} | draft_tok/iter {s['draft_tokens'] / s['iters']:.3f} | "
          f"drafts/iter {s['drafts'] / s['iters']:.3f} | acc/draft_tok {s['accepted'] / s['draft_tokens']:.3f} | "
          f"gen/iter {s['gen_tokens'] / s['iters']:.3f} | gen tok/s {s['gen_tokens'] / s['t']:.1f} | "
          f"us per draft row {1e6 * s['t'] / s['draft_tokens']:.1f} | us per generated token {1e6 * s['t'] / s['gen_tokens']:.1f}")
