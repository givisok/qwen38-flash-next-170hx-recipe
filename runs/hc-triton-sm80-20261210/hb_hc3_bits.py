#!/usr/bin/env python3
"""Are the three ways of the HC up-projection the same numbers? For each M:
the Triton kernel against the unfused path, and the small-M kernel against
it - bit for bit, or how many elements differ and by how much. The same
shapes and seeds as hb_hc3.py; one layer's weights are enough (the kernels
do not know one layer from another).

  python3 hb_hc3_bits.py        env HC_MS, HC_TAG
"""
import os
import time

import torch
import torch.nn.functional as F

H, R, S = 2560, 320, 4
MS = [int(m) for m in os.environ.get("HC_MS", "5,16,20,31,32,35,40,80,512,2048,8192").split(",")]
TAG = os.environ.get("HC_TAG", "bits")
dev = torch.device("cuda", 0)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def main():
    torch.cuda.set_per_process_memory_fraction(float(os.environ.get("HC_MEM_FRAC", "0.035")), 0)
    from vllm.models.qwen4_exp.nvidia.ops.hc import hc_gate_mix, hc_up_gate_mix_triton
    from vllm.models.qwen4_exp.nvidia.ops.cute_dsl.hc_up_gate_mix_small_m import hc_up_gate_mix_small_m
    g = torch.Generator(device=dev)
    g.manual_seed(5)
    w = (torch.randn(S * H, R, generator=g, device=dev) / R ** 0.5).to(torch.bfloat16)
    log(f"tag={TAG} dev={torch.cuda.get_device_name(0)} torch {torch.__version__}")
    for m in MS:
        low = torch.randn(m, R, generator=g, device=dev).to(torch.bfloat16)
        xn = torch.randn(m, S * H, generator=g, device=dev).to(torch.bfloat16)
        u = hc_gate_mix(xn, F.linear(low, w), S)
        t = hc_up_gate_mix_triton(low, xn, w)
        same = bool((u == t).all().item())
        n_diff = int((u != t).sum().item())
        line = f"M={m:5d} triton vs unfused: {'BIT-IDENTICAL' if same else f'{n_diff} of {u.numel()} elements differ'}"
        if n_diff:
            line += f", max abs {float((u.float() - t.float()).abs().max()):.5f}"
        if m <= 32:
            s = hc_up_gate_mix_small_m(low, xn, w)
            nd = int((u != s).sum().item())
            line += f" | small_m vs unfused: {nd} of {u.numel()} differ, max abs {float((u.float() - s.float()).abs().max()):.5f}"
        log(line)


if __name__ == "__main__":
    main()
