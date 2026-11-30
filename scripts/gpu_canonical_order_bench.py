#!/usr/bin/env python3
"""Price of canonical_token_order per call on one GPU: the torch reference
(the argsort path that cost 17 % of the solo decode in the trial of
2026-11-30) against the Triton kernel, launched eagerly and replayed inside a
CUDA graph, which is how decode runs it. Also checks that both give the same
order on moe_align_block_size's real output.

usage: python3 gpu_canonical_order_bench.py <device>
In a throwaway container next to the serving one, with the tree's
marlin_moe.py overlaid on the image's file exactly as the launcher binds it:
  W=<worktree>; V=/usr/local/lib/python3.14/dist-packages/vllm
  docker run --rm --gpus all -e PYTORCH_NVML_BASED_CUDA_CHECK=1 \
    -v $W/vllm/model_executor/layers/fused_moe/experts/marlin_moe.py:$V/model_executor/layers/fused_moe/experts/marlin_moe.py:ro \
    -v $PWD/gpu_canonical_order_bench.py:/g.py:ro --entrypoint python3 vllm-jump-test:70b67cf8 /g.py 0
"""
import sys
import time

import torch

from vllm import _custom_ops as ops  # noqa: F401
from vllm.model_executor.layers.fused_moe.experts import marlin_moe as mm
from vllm.model_executor.layers.fused_moe.moe_align_block_size import moe_align_block_size

dev = torch.device(f"cuda:{sys.argv[1]}")
E, TOPK, LAYERS = 512, 10, 17  # Qwen3.8-Flash-Next: experts, top-k, MoE layers on a PP rank
props = torch.cuda.get_device_properties(dev)
print(f"{props.name} SMs {props.multi_processor_count} torch {torch.__version__} triton path: {hasattr(mm, '_canonical_order_kernel')}")


def block_for(M):
    for b in (8, 16, 32, 48, 64):  # fused_marlin_moe's rule
        if M * TOPK / E / b < 0.9:
            return b
    return 64


def routing(M, seed=0):
    g = torch.Generator(device=dev).manual_seed(seed)
    logits = torch.randn(M, E, device=dev, generator=g) + 3.0 * torch.randn(E, device=dev, generator=g)
    return torch.topk(logits, TOPK, dim=-1).indices.to(torch.int32)


def timed(fn, iters=200, calls=20):
    """(eager us per call, us per call replayed inside a CUDA graph)"""
    s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(calls):
            fn()
    graph.replay()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        graph.replay()
    torch.cuda.synchronize()
    in_graph = (time.perf_counter() - t0) / iters / calls * 1e6
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters * 1e6, in_graph


print(f"{'M':>5} {'block':>5} {'n':>6} {'valid':>6} | {'torch eager':>11} {'in graph':>9} | {'triton eager':>12} {'in graph':>9} | same order")
for M in (4, 16, 64, 112, 720, 2000, 3456):
    topk_ids = routing(M)
    block = block_for(M)
    st, ei, padded = moe_align_block_size(topk_ids, block, E, None, ignore_invalid_experts=True)
    args = (st, ei, padded, block, topk_ids.numel())
    same = torch.equal(mm.canonical_token_order(*args), mm._canonical_token_order_torch(*args))
    te, tg = timed(lambda: mm._canonical_token_order_torch(*args))
    ke, kg = timed(lambda: mm.canonical_token_order(*args))
    print(
        f"{M:5d} {block:5d} {st.numel():6d} {int(padded[0]):6d} | {te:9.1f} us {tg:7.2f} us | {ke:10.1f} us {kg:7.2f} us | {same}"
        f"   x{LAYERS} layers in graph: {tg * LAYERS / 1000:.2f} ms vs {kg * LAYERS / 1000:.2f} ms",
        flush=True,
    )
print("done")
