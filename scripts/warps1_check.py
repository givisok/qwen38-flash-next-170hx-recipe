#!/usr/bin/env python3
# Repo copy of the rig's runs/nd/extra/warps1_check.py (2026-12-06).
"""warps1_check.py - the canonical-order kernel launched with one warp
against four (the Triton default it had until 2026-12-06), bitwise, over
seeds and routings; the tree it is run against supplies the kernel.

For every (M, routing, seed) the alignment goes through the kernel with
num_warps 1, 2 and 4, each into a buffer prefilled with -7 (no real entry can
hold it: entries are token-expert slots or num_tokens), and the three outputs
must be equal. Also equal to what the tree's canonical_token_order() returns.
Blocks 8-48 are compared too, for information: production keeps four warps
there and the check shows one warp is not *wrong* there, only unchosen.
"""
import sys

import torch
import triton
from vllm.model_executor.layers.fused_moe.experts import marlin_moe as mm
from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
    moe_align_block_size,
)

E, TOPK = 512, 10
DEV = "cuda"


def route(m, kind, seed):
    g = torch.Generator(device=DEV)
    g.manual_seed(1234 + 7919 * seed + m)
    if kind == "one":  # every token to the same expert
        return torch.zeros(m, TOPK, dtype=torch.int32, device=DEV)
    if kind == "uniform":  # spread evenly, the same top-k weight
        ids = (torch.arange(m, device=DEV)[:, None] + torch.arange(TOPK, device=DEV)[None]) % E
        return ids.to(torch.int32)
    bias = {"rig": 1.0, "skew": 3.0}[kind]
    logits = torch.randn(m, E, generator=g, device=DEV) + bias * torch.randn(
        E, generator=g, device=DEV
    )
    _, ids = torch.topk(torch.softmax(logits.float(), -1), TOPK, dim=-1)
    return ids.to(torch.int32)


def run(st, ei, post, b, numel, nw):
    out = torch.full_like(st, -7)
    mm._canonical_order_kernel[(ei.numel(),)](
        st,
        ei,
        post,
        out,
        numel,
        ei.numel(),
        st.numel(),
        BLOCK=b,
        PAD=triton.next_power_of_2(b),
        num_warps=nw,
    )
    return out


def main():
    p = torch.cuda.get_device_properties(0)
    print(f"{p.name}, {p.multi_processor_count} SMs")
    plan = []
    for m in (2212, 2213, 2304, 2500, 2949, 3300, 3456, 4000, 5000, 6000, 6912, 8000, 8192):
        for kind in ("rig", "skew"):
            for seed in range(10):
                plan.append((m, kind, seed))
    for m in (2304, 3456, 6912, 8192):
        for kind in ("one", "uniform"):
            for seed in range(3):
                plan.append((m, kind, seed))
    for m in (500, 1100, 1476, 1730, 2000, 2211):
        for kind in ("rig", "skew"):
            for seed in range(5):
                plan.append((m, kind, seed))
    bad = 0
    seen = {}
    for m, kind, seed in plan:
        b = next((bs for bs in (8, 16, 32, 48, 64) if m * TOPK / E / bs < 0.9), 64)
        ti = route(m, kind, seed)
        st, ei, post = moe_align_block_size(ti, b, E, None, False, ignore_invalid_experts=True)
        numel = m * TOPK
        outs = [run(st, ei, post, b, numel, nw) for nw in (1, 2, 4)]
        torch.cuda.synchronize()
        whole = mm.canonical_token_order(st, ei, post, b, numel)
        ok = (
            torch.equal(outs[0], outs[2])
            and torch.equal(outs[1], outs[2])
            and torch.equal(whole, outs[2])
            and not any((o == -7).any().item() for o in outs)
        )
        nb = int(post.item()) // b
        seen[b] = seen.get(b, 0) + 1
        if not ok:
            bad += 1
            d = (outs[0] != outs[2]).sum().item()
            print(f"MISMATCH M {m} {kind} seed {seed} block {b}: nw1 vs nw4 differs in {d} entries")
    print(f"checked {len(plan)} alignments: " + ", ".join(f"block {b} x {n}" for b, n in sorted(seen.items())))
    print("ALL EQUAL" if bad == 0 else f"{bad} MISMATCHES")
    sys.exit(1 if bad else 0)


main()
