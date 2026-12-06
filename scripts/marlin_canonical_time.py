#!/usr/bin/env python3
"""marlin_canonical_time.py <M ...> - time of the canonical-order Triton kernel
alone on the GPU the container sees, per MoE call, in a CUDA graph, for the
launch's num_warps, plus the compile time of its first call in the container
(a cold Triton cache). Random skewed routing as in marlin_moe_order_bench.py.

Run it against a fork tree that has the kernel (the fix of 2026-12-06 or
later), beside the serving container, through tree_run.sh.
"""
import os
import sys
import time

import torch  # noqa: E402
import triton  # noqa: E402
from vllm.model_executor.layers.fused_moe.experts import marlin_moe as mm  # noqa: E402
from vllm.model_executor.layers.fused_moe.moe_align_block_size import (  # noqa: E402
    moe_align_block_size,
)

E, K, TOPK = 512, 2560, 10
BIAS = float(os.environ.get("BIAS", "3"))


def route(M, dev, seed=0):
    g = torch.Generator(device=dev)
    g.manual_seed(1234 + 7919 * seed + M)
    logits = torch.randn(M, E, generator=g, device=dev) + BIAS * torch.randn(E, generator=g, device=dev)
    w, ids = torch.topk(torch.softmax(logits.float(), -1), TOPK, dim=-1)
    return ids.to(torch.int32)


def graph_time(fn, calls=48):
    """microseconds per call when the calls are captured in one CUDA graph"""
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


def main():
    dev = "cuda"
    p = torch.cuda.get_device_properties(0)
    print(f"{p.name}, {p.multi_processor_count} SMs; BIAS {BIAS}; us per call in a CUDA graph")
    for m in (int(x) for x in sys.argv[1:]):
        b = next((bs for bs in (8, 16, 32, 48, 64) if m * TOPK / E / bs < 0.9), 64)
        ti = route(m, dev)
        st, ei, post = moe_align_block_size(ti, b, E, None, False, ignore_invalid_experts=True)
        n, numel = st.numel(), m * TOPK
        nb = int(post.item()) // b

        def kern(nw):
            out = torch.empty_like(st)
            mm._canonical_order_kernel[(ei.numel(),)](
                st,
                ei,
                post,
                out,
                numel,  # num_tokens: the real (token, expert) slots
                ei.numel(),  # num_blocks
                n,  # numel: the buffer's length
                BLOCK=b,
                PAD=triton.next_power_of_2(b),
                num_warps=nw,
            )
            return out

        def whole():
            return mm.canonical_token_order(st, ei, post, b, numel)

        t0 = time.time()
        ref = whole()
        torch.cuda.synchronize()
        first = time.time() - t0  # a cold Triton cache in this container: the compile
        line = []
        for nw in (1, 2, 4, 8):
            ok = all(torch.equal(kern(nw), ref) for _ in range(3))
            line.append(f"nw{nw} {graph_time(lambda: kern(nw)):6.1f}{'' if ok else ' WRONG'}")
        with_expert = sum(1 for v in ei[:nb].tolist() if v >= 0)
        print(
            f"M {m:5d}: block {b}, {nb} blocks ({with_expert} with an expert), buffer {n}; "
            f"first call {first:5.1f} s; canonical_token_order {graph_time(whole):6.1f}; "
            "kernel: " + " | ".join(line)
        )
        sys.stdout.flush()


main()
