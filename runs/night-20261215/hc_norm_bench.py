#!/usr/bin/env python3
"""hc_combine_norm on the shapes of this model (hc_count 4, hc_dim 640, BF16):
the kernel of the tree on the PYTHONPATH against float64, and its time.

  python3 hc_norm_bench.py [--rows 1,4,8,16,32,64,256,1024,8192] [--reps 11]
                           [--seed 1] [--selftest]
For every number of rows: seeded random inputs; the kernel's BF16 y against y
computed in float64 with the kernel's own rounding point (the combine result
rounded to BF16 before the norm) - how many outputs are not the correctly
rounded result, their mean distance in BF16 ulps (2^-8 relative), the
largest; the same for the same formula in float32 torch ops (a plain
implementation's share of the same measure); then the time of one call: the
minimum over --reps batches of 20 calls after a warm-up, with the GPU's power
read before every size (an idle CMP 170HX sits at 1140 MHz; a point read
above 90 W is a contended one).
--selftest: the reference against itself in float32 on the CPU, no GPU.
One tree per container: the two kernels are compared by running each tree.
"""

import argparse
import math
import os
import subprocess
import sys

ULP = 2.0 ** -8


def reference(res, block, inj, w, hc, dtype):
    """The kernel's formula in `dtype`: combine, round to BF16, RMS, scale."""
    n, dim = res.shape
    hd = dim // hc
    inj_s = 2.0 * torch.sigmoid(inj.to(dtype) / hc)
    r = res.to(dtype).view(n, hc, hd)
    blk = block.to(dtype).view(n, 1, hd) * inj_s.view(n, hc, 1)   # one block vector a row, scaled by each stream's injection
    out_b = (r + blk).to(torch.bfloat16)
    o = out_b.to(dtype).view(n, hc, hd)
    rrms = torch.rsqrt((o * o).sum(-1, keepdim=True) / hd + EPS)
    ww = w.to(dtype).view(1, 1, hd)
    y = o * rrms
    y = y + y * ww
    return y.to(torch.bfloat16).view(n, dim)


def distances(a, b):
    """(count of differing elements, mean ulps, max ulps) over the differing ones."""
    d = a != b
    cnt = int(d.sum())
    if cnt == 0:
        return 0, 0.0, 0.0
    rel = ((a[d].to(torch.float64) - b[d].to(torch.float64)).abs() / b[d].to(torch.float64).abs().clamp_min(1e-30)) / ULP
    return cnt, float(rel.mean()), float(rel.max())


def inputs(rows, hc, hd, gen, device):
    dim = hc * hd
    res = torch.randn(rows, dim, generator=gen, dtype=torch.float32).to(torch.bfloat16).to(device)
    block = torch.randn(rows, hd, generator=gen, dtype=torch.float32).to(torch.bfloat16).to(device)
    inj = torch.randn(rows, hc, generator=gen, dtype=torch.float32).to(torch.bfloat16).to(device)
    w = (1.0 + 0.1 * torch.randn(hd, generator=gen, dtype=torch.float32)).to(torch.bfloat16).to(device)
    return res, block, inj, w


def power():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=power.draw", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout.split()
        return ",".join(out)
    except Exception:
        return "?"


def main():
    global torch, EPS
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", default="1,4,8,16,32,64,256,1024,8192")
    ap.add_argument("--reps", type=int, default=11)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--hc", type=int, default=4)
    ap.add_argument("--hd", type=int, default=640)
    ap.add_argument("--eps", type=float, default=1e-6)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    EPS = a.eps
    if a.selftest:
        import torch  # CPU only

        torch.manual_seed(a.seed)
        res, block, inj, w = inputs(64, a.hc, a.hd, torch.Generator().manual_seed(a.seed), "cpu")
        y64 = reference(res, block, inj, w, a.hc, torch.float64)
        y32 = reference(res, block, inj, w, a.hc, torch.float32)
        c, m, mx = distances(y32, y64)
        same = c == 0
        print(f"selftest: float32 against float64 on {y64.numel()} outputs: {c} differ, mean {m:.2f} ulps, max {mx:.2f}")
        # the reference is a norm: each stream of y has RMS (1 + w) up to rounding
        rms = y64.view(64, a.hc, a.hd).to(torch.float64).pow(2).mean(-1).sqrt()
        want = (1.0 + w.double()).view(1, a.hc, 1).expand(64, a.hc, 1)
        err = ((rms - want).abs() / want).max().item()
        print(f"selftest: the largest relative error of each stream's RMS against 1 + w: {err:.2e}")
        sys.exit(0 if same and err < 2e-2 else 1)

    import torch  # GPU

    from vllm.models.qwen4_exp.nvidia.ops.hc import hc_combine_norm

    torch.cuda.set_per_process_memory_fraction(0.05)
    dev = torch.cuda.current_device()
    print(f"device {torch.cuda.get_device_name(dev)} capability {torch.cuda.get_device_capability(dev)}; "
          f"hc {a.hc} x {a.hd}; eps {EPS}; kernel {hc_combine_norm.__module__}")
    print("rows   outputs      not rounded: kernel   mean ulps  max ulps | float32 torch  mean ulps  max ulps |   us a call   power W")
    for rows in [int(x) for x in a.rows.split(",") if x]:
        gen = torch.Generator().manual_seed(a.seed * 100003 + rows)
        res, block, inj, w = inputs(rows, a.hc, a.hd, gen, "cuda")
        _, y = hc_combine_norm(res, block, inj, w, EPS, a.hc)
        y64 = reference(res, block, inj, w, a.hc, torch.float64)
        y32 = reference(res, block, inj, w, a.hc, torch.float32)
        ck, mk, xk = distances(y, y64)
        c3, m3, x3 = distances(y32, y64)
        for _ in range(5):
            hc_combine_norm(res, block, inj, w, EPS, a.hc)
        torch.cuda.synchronize()
        best = math.inf
        pw = power()
        for _ in range(a.reps):
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            for _ in range(20):
                hc_combine_norm(res, block, inj, w, EPS, a.hc)
            e1.record()
            torch.cuda.synchronize()
            best = min(best, e0.elapsed_time(e1) / 20 * 1000)
        n_out = y.numel()
        print(f"{rows:5d} {n_out:10d}  {ck:8d} ({100.0 * ck / n_out:6.3f} %) {mk:9.2f} {xk:9.2f} | "
              f"{c3:8d} ({100.0 * c3 / n_out:6.3f} %) {m3:9.2f} {x3:9.2f} | {best:10.1f}   {pw}")
        del res, block, inj, w, y, y64, y32
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
