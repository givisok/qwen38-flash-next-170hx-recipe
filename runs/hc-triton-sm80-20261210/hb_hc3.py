#!/usr/bin/env python3
"""The HC up-projection + sigmoid gate + 4-stream mean on sm80, three ways, at
the Qwen3.8-Flash-Next shapes (hidden 2560, rank 320, 4 streams, bf16):

  unfused  F.linear + the hc_gate_mix Triton kernel - what production runs
           above 16 tokens and in every prefill (the fork's arm on f8d35134)
  small_m  the CuTe DSL kernel, M <= 32 - production at 16 tokens or fewer;
           the candidate (a7969e711d, upstream's arm since #72822) below 32
  triton   hc_up_gate_mix_triton - the candidate from 32 tokens on (N >= 7
           with MTP-4, and every prefill); on SM90 upstream takes it from 512

The image and the tree are the serving stack's own: the container gets the
image's package with the tree's files over it, as the launcher mounts it.

Decode sizes (M <= 80) are timed inside a CUDA graph: one graph = 48 layer
calls with 48 distinct weights, as in the model; a replay is a step's worth
of this op; the min of 15 batches. The bench's own card is the one it runs
on; whether production was busy on the other cards during a run is read by
run_hc3.sh (their power, every second) and written next to the result. Prefill sizes are timed eagerly, 4 layer
calls an iteration (the outputs of 48 calls at 8192 tokens would not fit
beside production). Accuracy: every way against an fp32 reference, and
against the same math with the gate rounded to bf16 first (what F.linear
does).

  python3 hb_hc3.py            env HC_MS, HC_OUT, HC_TAG, HC_MEM_FRAC
"""
import json
import os
import re
import statistics
import subprocess
import sys
import time
import traceback

import torch
import torch.nn.functional as F

H, R, S, L = 2560, 320, 4, 48
SMALL_M_MAX = 32
GRAPH_MAX_M = 80          # above this the calls are timed eagerly
EAGER_CALLS = 4
MS = [int(m) for m in os.environ.get(
    "HC_MS", "1,5,10,16,20,25,31,32,35,40,45,64,80,512,2048,8192").split(",")]
OUT = os.environ.get("HC_OUT", "/out/result.json")
TAG = os.environ.get("HC_TAG", "hc3")
MEM_FRAC = float(os.environ.get("HC_MEM_FRAC", "0.035"))
dev = torch.device("cuda", 0)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def smi():
    try:
        return subprocess.run(
            ["nvidia-smi", "--query-gpu=index,power.draw,clocks.sm,memory.used,memory.total",
             "--format=csv,noheader"], capture_output=True, text=True, timeout=10,
        ).stdout.strip().replace("\n", " | ")
    except Exception as exc:  # noqa: BLE001
        return str(exc)


def power():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=power.draw", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout
        return max(float(v) for v in re.findall(r"[0-9.]+", out))
    except Exception:  # noqa: BLE001
        return 0.0


def time_graph(fn):
    """us a replay (48 calls), the min and the median of 15 batches."""
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    torch.cuda.synchronize()

    def batch(n):
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e0.record()
        for _ in range(n):
            g.replay()
        e1.record()
        torch.cuda.synchronize()
        return e0.elapsed_time(e1) * 1000 / n

    for _ in range(20):
        g.replay()
    torch.cuda.synchronize()
    probe = batch(20)
    n = max(10, min(2000, int(15_000 / max(probe, 0.01))))
    reps = [batch(n) for _ in range(15)]
    del g
    return {"us_min": round(min(reps), 2), "us_median": round(statistics.median(reps), 2), "n": n}


def time_eager(fn):
    """us an iteration (EAGER_CALLS calls), the min and the median of 15 batches."""
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()

    def batch(n):
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e0.record()
        for _ in range(n):
            fn()
        e1.record()
        torch.cuda.synchronize()
        return e0.elapsed_time(e1) * 1000 / n

    probe = batch(2)
    n = max(2, min(200, int(15_000 / max(probe, 0.01))))
    reps = [batch(n) for _ in range(15)]
    return {"us_min": round(min(reps), 2), "us_median": round(statistics.median(reps), 2), "n": n}


def references(low, xn, w):
    """fp32: (the exact math, the same with the gate rounded to bf16 first)."""
    m = low.shape[0]
    lw = low.float()
    exact = torch.zeros(m, H, device=dev)
    rounded = torch.zeros(m, H, device=dev)
    gate_b = F.linear(low, w).float()
    for s in range(S):
        cols = slice(s * H, (s + 1) * H)
        xs = xn[:, cols].float()
        exact += torch.sigmoid(lw @ w[cols, :].float().T) * xs
        rounded += torch.sigmoid(gate_b[:, cols]) * xs
    return exact / S, rounded / S


def accuracy(outs, lows, xns, ws, layers):
    se = seb = mx = 0.0
    for i in range(layers):
        exact, rounded = references(lows[i], xns[i], ws[i])
        o = outs[i].float()
        se += ((o - exact) ** 2).sum().item()
        seb += ((o - rounded) ** 2).sum().item()
        mx = max(mx, float((o - exact).abs().max()))
    n = layers * lows[0].shape[0] * H
    return {"rel_fp32": round((se / n) ** 0.5, 6), "rel_bf16gate": round((seb / n) ** 0.5, 6), "max_abs": round(mx, 5)}


def main():
    torch.cuda.set_per_process_memory_fraction(MEM_FRAC, 0)
    import triton
    import vllm
    from vllm.models.qwen4_exp.nvidia.ops import hc
    from vllm.models.qwen4_exp.nvidia.ops.hc import hc_gate_mix, hc_up_gate_mix_triton, hc_up_gate_mix_triton_supported
    try:
        from vllm.models.qwen4_exp.nvidia.ops.cute_dsl.hc_up_gate_mix_small_m import hc_up_gate_mix_small_m
    except Exception as exc:  # noqa: BLE001
        hc_up_gate_mix_small_m = None
        log("no small-M kernel in this stack:", repr(exc)[:120])
    prop = torch.cuda.get_device_properties(0)
    log(f"tag={TAG} dev={prop.name} sm_count={prop.multi_processor_count} cap={torch.cuda.get_device_capability(0)}"
        f" torch {torch.__version__} triton {triton.__version__} vllm {getattr(vllm, '__version__', '?')}")
    log(f"ops from {hc.__file__}")
    log(f"smi {smi()}")
    g = torch.Generator(device=dev)
    g.manual_seed(5)
    # 48 layers of weights [4H, R] ~ N(0, 1/sqrt(R)) so the gate is ~ N(0,1)
    ws = [(torch.randn(S * H, R, generator=g, device=dev) / R ** 0.5).to(torch.bfloat16) for _ in range(L)]
    triton_ok = hc_up_gate_mix_triton_supported(ws[0], S)
    log(f"triton supported: {triton_ok}; small-M kernel: {hc_up_gate_mix_small_m is not None}")
    res = {"tag": TAG, "device": prop.name, "sm_count": prop.multi_processor_count, "torch": torch.__version__,
           "triton": triton.__version__, "ops": hc.__file__, "mem_frac": MEM_FRAC,
           "small_m": hc_up_gate_mix_small_m is not None, "triton": triton_ok, "ms": {}}

    def unfused(low, xn, w):
        return hc_gate_mix(xn, F.linear(low, w), S)

    def small_m(low, xn, w):
        return hc_up_gate_mix_small_m(low, xn, w)

    def triton_(low, xn, w):
        return hc_up_gate_mix_triton(low, xn, w)

    for m in MS:
        low = torch.randn(m, R, generator=g, device=dev).to(torch.bfloat16)
        xn = torch.randn(m, S * H, generator=g, device=dev).to(torch.bfloat16)
        ways = {"unfused": unfused}
        if hc_up_gate_mix_small_m is not None and m <= SMALL_M_MAX:
            ways["small_m"] = small_m
        if triton_ok:
            ways["triton"] = triton_
        acc_layers = L if m <= 2048 else EAGER_CALLS
        row = {}
        for name, fn in ways.items():
            t0 = time.perf_counter()
            outs = [fn(low, xn, ws[i]) for i in range(acc_layers)]
            torch.cuda.synchronize()
            first_s = time.perf_counter() - t0
            r = {"first_call_s": round(first_s, 2)}
            r.update(accuracy(outs, [low] * acc_layers, [xn] * acc_layers, ws, acc_layers))
            del outs
            if m <= GRAPH_MAX_M:
                t = time_graph(lambda: [fn(low, xn, ws[i]) for i in range(L)])
                r["us_call"] = round(t["us_min"] / L, 3)
                r["us_step48"] = round(t["us_min"], 1)
            else:
                t = time_eager(lambda: [fn(low, xn, ws[i % L]) for i in range(EAGER_CALLS)])
                r["us_call"] = round(t["us_min"] / EAGER_CALLS, 3)
            r["n"] = t["n"]
            r["own_power_W"] = power()      # this card's power: the bench's own; the other cards are read by run_hc3.sh
            row[name] = r
        res["ms"][m] = row
        parts = [f"{name} {r['us_call']:7.2f} us/call (rel {r['rel_fp32']:.4f})" for name, r in row.items()]
        log(f"M={m:5d} | " + " | ".join(parts) + f" | own card {max(r['own_power_W'] for r in row.values()):.0f} W")
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(res, open(OUT, "w"), indent=1)
    log("done", TAG)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        log("FAILED", TAG)
        sys.exit(1)
