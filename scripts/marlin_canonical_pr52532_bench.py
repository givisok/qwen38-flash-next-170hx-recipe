#!/usr/bin/env python3
"""marlin_canonical_pr52532_bench.py <M ...> - upstream PR #52532's
canonicalization ("Canonicalize Marlin MoE token order", head e8a07dcccf; its
function copied verbatim: torch ops) against the fork's kernel on the GPU the
container sees: whether they give the same order on the active prefix, and
the time per call - launched back to back (what a host-bound eager step
pays) and inside a CUDA graph (what a replayed decode step pays) - with the
kernel launches per call. Random skewed routing as in
marlin_moe_order_bench.py. Run it through tree_run.sh beside the serving
container. On a CMP 170HX (2026-12-06): the same order everywhere; at the
decode sizes 99-140 us for the PR against 2.6-5.5 us for the kernel."""
import sys
import time

import torch  # noqa: E402
from vllm.model_executor.layers.fused_moe.experts import marlin_moe as mm  # noqa: E402
from vllm.model_executor.layers.fused_moe.moe_align_block_size import (  # noqa: E402
    moe_align_block_size,
)

E, TOPK = 512, 10
BIAS = 3.0


def _canonicalize_marlin_moe_token_order(
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    block_size_m: int,
    num_valid_tokens: int,
) -> torch.Tensor:
    """verbatim from PR #52532 (head e8a07dcccf)"""
    block_experts = expert_ids.to(dtype=torch.int64)
    block_positions = torch.arange(
        expert_ids.numel(),
        device=expert_ids.device,
        dtype=torch.int64,
    )
    active_blocks = (
        block_positions * block_size_m < num_tokens_post_padded
    )

    region_starts = torch.cat(
        (
            torch.ones_like(block_experts[:1], dtype=torch.bool),
            (block_experts[1:] != block_experts[:-1])
            | (active_blocks[1:] != active_blocks[:-1]),
        ),
        dim=0,
    )
    block_regions = (
        torch.cumsum(region_starts.to(dtype=torch.int64), dim=0) - 1
    )

    slot_regions = torch.repeat_interleave(
        block_regions,
        block_size_m,
    )[: sorted_token_ids.numel()]

    slot_positions = torch.arange(
        sorted_token_ids.numel(),
        device=sorted_token_ids.device,
        dtype=torch.int64,
    )
    active_slots = slot_positions < num_tokens_post_padded

    token_ids = sorted_token_ids.to(dtype=torch.int64)
    key_stride = num_valid_tokens + 1

    token_key = torch.where(
        active_slots,
        token_ids,
        torch.zeros_like(token_ids),
    )
    sort_key = slot_regions * key_stride + token_key

    order = torch.argsort(sort_key)
    return sorted_token_ids.index_select(0, order)


def route(M, dev):
    g = torch.Generator(device=dev)
    g.manual_seed(1234 + 7919 * M)
    logits = torch.randn(M, E, generator=g, device=dev) + BIAS * torch.randn(E, generator=g, device=dev)
    w, ids = torch.topk(torch.softmax(logits.float(), -1), TOPK, dim=-1)
    return ids.to(torch.int32)


def timed(fn, calls=200):
    """microseconds per call, launched back to back (host time included)"""
    for _ in range(20):
        fn()
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    t0 = time.time()
    a.record()
    for _ in range(calls):
        fn()
    b.record()
    torch.cuda.synchronize()
    return (time.time() - t0) * 1e6 / calls, a.elapsed_time(b) * 1000 / calls


def graph_time(fn, calls=48):
    s0 = torch.cuda.Stream()
    s0.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s0):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(s0)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(calls):
            fn()
    for _ in range(3):
        g.replay()
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(20):
        g.replay()
    b.record()
    torch.cuda.synchronize()
    return a.elapsed_time(b) * 1000 / (20 * calls)


def kernels(fn):
    """CUDA kernel launches of one call, by a profiler"""
    from torch.profiler import ProfilerActivity, profile

    try:
        fn()
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CUDA]) as p:
            fn()
            torch.cuda.synchronize()
        return sum(1 for e in p.key_averages() if e.device_type == torch.autograd.DeviceType.CUDA and "memcpy" not in e.key.lower())
    except Exception as ex:  # the profiler's shape differs across torch versions
        return -1


def main():
    dev = "cuda"
    p = torch.cuda.get_device_properties(0)
    print(f"{p.name}, {p.multi_processor_count} SMs; us per call: launched back to back (wall / GPU) | in a CUDA graph; kernel launches per call")
    for m in (int(x) for x in sys.argv[1:]):
        b = next((bs for bs in (8, 16, 32, 48, 64) if m * TOPK / E / bs < 0.9), 64)
        ti = route(m, dev)
        st, ei, post = moe_align_block_size(ti, b, E, None, False, ignore_invalid_experts=True)
        numel = m * TOPK
        n = st.numel()
        padded = int(post.item())
        ours = lambda: mm.canonical_token_order(st, ei, post, b, numel)  # noqa: E731
        theirs = lambda: _canonicalize_marlin_moe_token_order(st, ei, post, b, numel)  # noqa: E731
        a, c = ours(), theirs()
        same = torch.equal(a[:padded], c[:padded])
        # the same order over arrival orders: three more alignments
        stable = True
        for _ in range(3):
            s2, e2, p2 = moe_align_block_size(ti, b, E, None, False, ignore_invalid_experts=True)
            stable = stable and torch.equal(_canonicalize_marlin_moe_token_order(s2, e2, p2, b, numel)[:padded], c[:padded])
        wa, ga = timed(ours)
        wt, gt = timed(theirs)
        ka, kt = kernels(ours), kernels(theirs)
        print(
            f"M {m:5d} (block {b}, buffer {n}): the same order on the active prefix: {same}; "
            f"theirs stable over 4 arrival orders: {stable} | "
            f"fork kernel: {wa:7.1f} / {ga:6.1f} | {graph_time(ours):7.1f} us, {ka} launches | "
            f"PR 52532: {wt:7.1f} / {gt:6.1f} | {graph_time(theirs):7.1f} us, {kt} launches"
        )
        sys.stdout.flush()


main()
