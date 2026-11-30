#!/usr/bin/env python3
"""Bitwise run-to-run reproducibility of the cuBLAS GEMMs this model runs.

The router of every MoE layer is `torch.mm(bf16, bf16 -> fp32)` with the shape
[M, 2560] x [2560, 256] (GateLinear tier 6, VLLM_QWEN4_ROUTER_FP32=1), the
lm_head is [M, 2560] x [2560, 151936]. Small-N GEMMs are the shapes for which
cuBLAS picks split-K kernels; a split-K reduction done with atomics is not
bitwise reproducible. For each shape the same product is computed `reps`
times and the distinct results are counted (1 = reproducible).

usage: python3 gpu_gemm_determinism.py <device> <reps> [M ...]
Try it with and without CUBLAS_WORKSPACE_CONFIG=:4096:8 in the environment.
"""
import hashlib
import os
import sys

import torch

dev = torch.device(f"cuda:{sys.argv[1]}")
reps = int(sys.argv[2])
Ms = [int(x) for x in sys.argv[3:]] or [5, 16, 64, 720, 2880]
H, E, V = 2560, 256, 151936
props = torch.cuda.get_device_properties(dev)
print(
    f"device {dev} {props.name} SMs {props.multi_processor_count} torch {torch.__version__} "
    f"cuda {torch.version.cuda} CUBLAS_WORKSPACE_CONFIG={os.environ.get('CUBLAS_WORKSPACE_CONFIG')!r} "
    f"reps {reps}"
)
torch.manual_seed(0)


def h(out):
    return hashlib.sha1(out.contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()[:10]


def check(name, fn):
    hs, first, worst = set(), None, 0.0
    for _ in range(reps):
        out = fn()
        torch.cuda.synchronize()
        hs.add(h(out))
        if first is None:
            first = out.clone()
        elif out.shape == first.shape:
            d = (out.float() - first.float()).abs().max().item()
            worst = max(worst, d)
    scale = first.float().abs().max().item()
    print(
        f"  {name:<58} distinct {len(hs)}/{reps}  max|run-run| {worst:.3e}  (|out|max {scale:.3e})",
        flush=True,
    )


with torch.device(dev):
    w_router = torch.randn(E, H, dtype=torch.bfloat16) * 0.02
    w_big = torch.randn(4096, H, dtype=torch.bfloat16) * 0.02
    for M in Ms:
        x = torch.randn(M, H, dtype=torch.bfloat16)
        check(f"router  mm bf16xbf16->fp32  M={M} K={H} N={E}", lambda: torch.mm(x, w_router.T, out_dtype=torch.float32))
        check(f"router  mm bf16->bf16        M={M} K={H} N={E}", lambda: torch.mm(x, w_router.T))
        check(f"router  linear fp32 x fp32   M={M} K={H} N={E}", lambda: torch.nn.functional.linear(x.float(), w_router.float()))
        check(f"hc      mm bf16->bf16        M={M} K={H} N={4096}", lambda: torch.mm(x, w_big.T))
        try:
            w_head = torch.randn(V, H, dtype=torch.bfloat16) * 0.02
            check(f"lm_head mm bf16->bf16        M={M} K={H} N={V}", lambda: torch.mm(x, w_head.T))
            check(f"lm_head mm bf16->fp32        M={M} K={H} N={V}", lambda: torch.mm(x, w_head.T, out_dtype=torch.float32))
            del w_head
        except torch.cuda.OutOfMemoryError:
            print(f"  lm_head M={M}: out of memory, skipped")
            torch.cuda.empty_cache()
print("done")
