#!/usr/bin/env python3
"""Is a plain GEMM on each GPU bit-reproducible run to run? (one-off container)

For decode-like and prefill-like shapes of this model's dense BF16 layers and
LM head: the same matmul 30 times -> how many distinct bit patterns, the
largest gap to an fp32 reference. A deterministic card + cuBLAS give 1.
"""
import hashlib
import sys

import torch

ONLY = [int(x) for x in sys.argv[1:]] or list(range(99))

SHAPES = [(5, 2560, 248320), (5, 2560, 24576), (1728, 2560, 24576), (720, 2560, 32768)]
for dev in range(torch.cuda.device_count()):
    if dev not in ONLY:
        continue
    torch.cuda.set_device(dev)
    free, total = torch.cuda.mem_get_info()
    print(f"gpu{dev} {torch.cuda.get_device_name(dev)} cc={torch.cuda.get_device_capability(dev)} free {free / 2**30:.1f} GiB", flush=True)
    torch.manual_seed(1234 + dev)
    for M, K, N in SHAPES:
        if N * K * 2 + M * N * 16 > free - 1 * 2**30:
            print(f"   {M}x{K}x{N}: skipped (not enough free memory)")
            continue
        A = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
        B = torch.randn(K, N, device="cuda", dtype=torch.bfloat16)
        outs = []
        for _ in range(30):
            outs.append((A @ B).clone())
        torch.cuda.synchronize()
        uniq = {hashlib.sha256(o.view(torch.int16).cpu().contiguous().numpy().tobytes()).hexdigest() for o in outs}
        ref = torch.cat([A.float() @ B[:, j : j + 16384].float() for j in range(0, N, 16384)], dim=1)
        rel = max(((o.float() - ref).abs().max() / ref.abs().max()).item() for o in outs)
        d01 = ((outs[0].float() - outs[1].float()).abs().max() / ref.abs().max()).item()
        print(f"   {M}x{K}x{N}: distinct results {len(uniq)} of 30 | max rel err vs fp32 {rel:.2e} | run0-run1 max rel diff {d01:.2e}", flush=True)
        del A, B, outs, ref
