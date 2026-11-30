#!/usr/bin/env python3
"""Bitwise run-to-run reproducibility of one small-N GEMM through cuBLAS.

The trace of two identical forwards (nd_fpdiff.py) names the GDN fused B/A
projection of the first linear-attention layer as the first op whose output
differs: `aten.linear` [M, 2560] x [96, 2560]^T in bf16. Small-N products
leave most of the GPU idle, which is where cuBLAS picks split-K kernels.

usage: python3 gpu_linear_determinism.py <device> <reps> <K> <N> [M ...]
Try it with and without CUBLAS_WORKSPACE_CONFIG=:4096:8 in the environment.
"""
import hashlib
import os
import sys

import torch

dev = torch.device(f"cuda:{sys.argv[1]}")
reps, K, N = int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
Ms = [int(x) for x in sys.argv[5:]] or [5, 16, 112, 720, 2880]
props = torch.cuda.get_device_properties(dev)
print(
    f"device {dev} {props.name} SMs {props.multi_processor_count} torch {torch.__version__} cuda {torch.version.cuda} "
    f"CUBLAS_WORKSPACE_CONFIG={os.environ.get('CUBLAS_WORKSPACE_CONFIG')!r} reps {reps} K {K} N {N}"
)
torch.manual_seed(0)
w = (torch.randn(N, K, dtype=torch.bfloat16, device=dev) * 0.02)


def h(t):
    return hashlib.sha1(t.contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()[:10]


for M in Ms:
    x = torch.randn(M, K, dtype=torch.bfloat16, device=dev)
    for name, fn in (
        ("linear bf16", lambda: torch.nn.functional.linear(x, w)),
        ("mm     bf16", lambda: torch.mm(x, w.T)),
        ("mm     bf16->fp32", lambda: torch.mm(x, w.T, out_dtype=torch.float32)),
        ("linear fp32 (reference, x3 cost)", lambda: torch.nn.functional.linear(x.float(), w.float())),
    ):
        hs, first, worst, nd = set(), None, 0.0, 0
        for _ in range(reps):
            out = fn()
            torch.cuda.synchronize()
            hs.add(h(out))
            if first is None:
                first = out
            else:
                worst = max(worst, (out.float() - first.float()).abs().max().item())
                nd = max(nd, int((out != first).sum().item()))
        print(
            f"  {name:<34} M={M:<5} distinct {len(hs)}/{reps}; vs the first call up to {nd}/{first.numel()} elements differ, max |diff| {worst:.3e}",
            flush=True,
        )
print("done")
