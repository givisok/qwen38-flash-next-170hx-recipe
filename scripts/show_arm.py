#!/usr/bin/env python3
"""Dump one ab_batt.py JSON in readable form (laptop-side helper).

usage: python3 -I show_arm.py <arm.json> [section ...]
"""
import json
import sys

d = json.load(open(sys.argv[1], encoding="utf-8"))
want = sys.argv[2:]
print("tag", d["tag"], "| yml_mnbt", d.get("yml_max_num_batched_tokens"), "| prefix tokens", d.get("prefix_prompt_tokens"))


def nt(r):
    return r["prompt_tokens"] - (r.get("cached_tokens") or 0)


if not want or "ladder" in want:
    print("== ladder ==")
    for r in d.get("ladder", []):
        print(
            f'  rep{r["rep"]:+d} n~{r["n"]:5d} {r["kind"]:6s} prompt={r["prompt_tokens"]} '
            f'cached={r["cached_tokens"]} new={nt(r)} ttft={r["ttft"]:.3f} hdr={r["t_hdr"]:.3f} text={r["text"]!r}'
        )
if not want or "conc" in want:
    print("== conc ==")
    for r in d.get("conc", []):
        if r.get("section") == "conc_warm":
            print(f'  warm {r["k"]}: prompt={r["prompt_tokens"]} cached={r["cached_tokens"]} ttft={r["ttft"]:.3f}')
        else:
            print(
                f'  N={r["n"]} rep{r["rep"]} k={r["k"]}: prompt={r["prompt_tokens"]} cached={r["cached_tokens"]} '
                f'new={nt(r)} ttft={r["ttft"]:.3f} total={r["total"]:.3f} skew={r.get("skew", 0) * 1000:.0f}ms'
            )
if not want or "cold" in want:
    print("== cold ==")
    for r in d.get("cold", []):
        print(f'  ~{r["n"]}: prompt={r["prompt_tokens"]} cached={r["cached_tokens"]} ttft={r["ttft"]:.3f}')
if not want or "logprob" in want:
    print("== logprob ==")
    for n, lp in d.get("logprob", {}).items():
        print(f'  ~{n}: prompt_tokens={lp["prompt_tokens"]} positions={len(lp["rows"])} seconds={lp["seconds"]:.2f}')
        for row in lp["rows"][:4]:
            print("    ", row)
    print("  errors:", d.get("logprob_errors"))
if not want or "contention" in want:
    print("== contention ==", json.dumps(d.get("contention")))
print("== section_errors ==", d.get("section_errors"))
