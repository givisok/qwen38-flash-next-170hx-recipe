#!/usr/bin/env python3
"""hc-triton-bench.py [rank] [width] [M ...] - the HC up projection + gate mix
of Qwen4Exp on this GPU, two ways: the unfused path (F.linear, then the
hc_gate_mix Triton kernel) against the fused Triton kernel that #66791 built
and #71906 lets SM8x take from 32 tokens. Our shapes by default: rank 320,
hidden 2560 x hc_count 4 = 10240 columns, bf16.
lowrank is tried in three layouts: contiguous, and the production one - the
first 320 columns of the down projection's output (320 + 4 + padding to a
multiple of 16 when the combine norm is on), a view whose row stride is wider
than its width. cuBLAS may sum in another order for another leading dimension,
so "bitwise" is per layout.
Per M and layout: bitwise? the largest absolute difference? us per call of
each, launched one by one (wall time, launch overhead included - what a
host-bound step pays) and replayed from a CUDA graph (GPU time only - what a
captured decode step pays); medians of 7 repeats. Runs from a vLLM tree (the
ops module of the tree is what is imported)."""
import os
import statistics
import sys
import time

import torch
import torch.nn.functional as F

import vllm
from vllm.models.qwen4_exp.nvidia.ops.hc import hc_gate_mix, hc_up_gate_mix_triton
from vllm.platforms import current_platform

RANK = int(sys.argv[1]) if len(sys.argv) > 1 else 320
WIDTH = int(sys.argv[2]) if len(sys.argv) > 2 else 10240
MS = [int(m) for m in sys.argv[3:]] or [16, 20, 24, 28, 32, 40, 48, 64, 80, 128, 256,
                                        512, 1024, 2048, 3456, 8192]
HC = 4
LAYOUTS = (("contiguous", 0), ("stride 324", HC + RANK), ("stride 336", 16 * ((HC + RANK + 15) // 16)))

print(f"package {vllm.__file__}")
torch.cuda.set_per_process_memory_fraction(float(os.environ.get("HC_MEM_FRACTION", "0.05")))
dev = torch.device("cuda:0")
prop = torch.cuda.get_device_properties(dev)
print(f"device {prop.name}, capability {torch.cuda.get_device_capability(dev)}, "
      f"{prop.multi_processor_count} SMs, sm80 family "
      f"{current_platform.is_device_capability_family(80)}, torch {torch.__version__}")


def time_us(fn, iters):
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    fn()
    torch.cuda.synchronize()
    reps = []
    for _ in range(7):
        start.record()
        for _ in range(iters):
            fn()
        end.record()
        torch.cuda.synchronize()
        reps.append(start.elapsed_time(end) * 1000 / iters)
    return statistics.median(reps)


def graph_us(fn, iters=10):
    """us per call of fn replayed from a CUDA graph: GPU time, no launches."""
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(iters):
            fn()
    graph.replay()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    reps = []
    for _ in range(7):
        start.record()
        graph.replay()
        end.record()
        torch.cuda.synchronize()
        reps.append(start.elapsed_time(end) * 1000 / iters)
    return statistics.median(reps)


torch.manual_seed(0)
w_up = (torch.randn(WIDTH, RANK, device=dev, dtype=torch.float32) / RANK**0.5).to(torch.bfloat16)
print(f"rank {RANK}, width {WIDTH} (hc_count {HC}), bf16; us per call, medians of 7 repeats")
print(f"{'M':>6} {'lowrank':>11} {'bitwise':>8} {'max |diff|':>11} | {'launched':>23} | {'cuda graph':>23}")
print(f"{'':>6} {'':>11} {'':>8} {'':>11} | {'unfused':>8} {'triton':>7} {'x':>6} | {'unfused':>8} {'triton':>7} {'x':>6}")
jit = None
for m in MS:
    mix = torch.randn(m, LAYOUTS[-1][1], device=dev, dtype=torch.float32).to(torch.bfloat16)
    xn = torch.randn(m, WIDTH, device=dev, dtype=torch.float32).to(torch.bfloat16)
    for name, stride in LAYOUTS:
        base = mix[:, :stride].contiguous() if stride else mix[:, :RANK]
        lowrank = base[:, :RANK]

        def unfused():
            return hc_gate_mix(xn, F.linear(lowrank, w_up), HC)

        def fused():
            return hc_up_gate_mix_triton(lowrank, xn, w_up)

        if jit is None:
            t0 = time.perf_counter()
            fused()
            torch.cuda.synchronize()
            jit = time.perf_counter() - t0
        ref, out = unfused(), fused()
        torch.cuda.synchronize()
        same = torch.equal(ref, out)
        diff = (ref.float() - out.float()).abs().max().item()
        iters = max(5, min(300, 400_000 // m + 5))
        a = time_us(unfused, iters)
        b = time_us(fused, iters)
        ga = graph_us(unfused)
        gb = graph_us(fused)
        print(f"{m:>6} {name:>11} {str(same):>8} {diff:>11.4g} | {a:>8.1f} {b:>7.1f} {a / b:>5.2f}x | "
              f"{ga:>8.1f} {gb:>7.1f} {ga / gb:>5.2f}x")
    sys.stdout.flush()
print(f"first fused call, the JIT included: {jit:.1f} s; "
      f"peak GPU memory of this process {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB")
