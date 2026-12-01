#!/usr/bin/env python3
"""#70750 on sm80: the fused HC up-projection + sigmoid + 4-stream mean (CuTe
DSL, upstream main 55298a8a22) against the unfused path prod runs today
(F.linear + the hc_gate_mix Triton kernel), at the Qwen3.8-Flash-Next shapes
(hidden 2560, rank 320, 4 streams), synthetic bf16 tensors.

One CUDA graph = 48 layer calls with 48 distinct weights (one per decoder
layer, so every call reads its weights cold, as in the model). Time per replay
is a step's worth of this op; min of batches over replays.
"""
import json, os, statistics, subprocess, sys, time, traceback
import torch

H, R, S, L = 2560, 320, 4, 48
MS = [int(m) for m in os.environ.get("HC_MS", "1,5,10,16,32").split(",")]
OUT = os.environ.get("HC_OUT", "/out/result.json")
TAG = os.environ.get("HC_TAG", "hc")
MEM_FRAC = float(os.environ.get("HC_MEM_FRAC", "0.02"))
dev = torch.device("cuda", 0)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def smi():
    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=power.draw,clocks.sm", "--format=csv,noheader"],
                              capture_output=True, text=True, timeout=10).stdout.strip().replace("\n", " | ")
    except Exception as exc:  # noqa: BLE001
        return str(exc)


def power():
    import re
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=power.draw", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout
        return max(float(v) for v in re.findall(r"[0-9.]+", out))
    except Exception:  # noqa: BLE001
        return 0.0


def gate_mix(xn, gate):
    from vllm.models.qwen4_exp.nvidia.ops.hc import hc_gate_mix
    return hc_gate_mix(xn, gate, S)


def fused(low, xn, w):
    from vllm.models.qwen4_exp.nvidia.ops.cute_dsl.hc_up_gate_mix_small_m import hc_up_gate_mix_small_m
    return hc_up_gate_mix_small_m(low, xn, w)


def time_graph(fn, reps_n=None):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    for _ in range(200):
        g.replay()
    torch.cuda.synchronize()
    # one probe to size the batches (>= 15 ms each)
    e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
    e0.record(); [g.replay() for _ in range(20)]; e1.record(); torch.cuda.synchronize()
    probe = e0.elapsed_time(e1) / 20
    n = max(10, min(2000, int(15_000 / max(probe, 0.01))))
    reps = []
    for _ in range(15):
        e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
        e0.record()
        for _ in range(n):
            g.replay()
        e1.record(); torch.cuda.synchronize()
        reps.append(e0.elapsed_time(e1) * 1000 / n)
    del g
    return {"us_per_replay_min": round(min(reps), 2), "us_per_replay_median": round(statistics.median(reps), 2),
            "n": n, "power_W": power(), "contended": power() > 90}


def main():
    torch.cuda.set_per_process_memory_fraction(MEM_FRAC, 0)
    log(f"tag={TAG} dev={torch.cuda.get_device_name(0)} cap={torch.cuda.get_device_capability(0)} smi {smi()}")
    g = torch.Generator(device=dev); g.manual_seed(5)
    # 48 layers of weights [4H, R] ~ N(0, 1/sqrt(R)) so the gate is ~ N(0,1)
    ws = [(torch.randn(S * H, R, generator=g, device=dev) / R ** 0.5).to(torch.bfloat16) for _ in range(L)]
    res = {"tag": TAG, "device": torch.cuda.get_device_name(0), "ms": {}}
    for m in MS:
        lows = [(torch.randn(m, R, generator=g, device=dev)).to(torch.bfloat16) for _ in range(L)]
        xns = [(torch.randn(m, S * H, generator=g, device=dev)).to(torch.bfloat16) for _ in range(L)]
        t0 = time.perf_counter()
        out_f = [fused(lows[i], xns[i], ws[i]) for i in range(L)]
        torch.cuda.synchronize()
        first_s = time.perf_counter() - t0
        out_u = [gate_mix(xns[i], torch.nn.functional.linear(lows[i], ws[i])) for i in range(L)]
        out_g = [torch.nn.functional.linear(lows[i], ws[i]) for i in range(L)]
        torch.cuda.synchronize()
        # fp32 reference; and the unfused semantics in fp32 (bf16-rounded gate)
        rel_f = rel_u = rel_u32 = 0.0
        maxf = maxu = 0.0
        for i in range(L):
            gate32 = lows[i].float() @ ws[i].float().T
            ref = torch.zeros(m, H, device=dev)
            gb = torch.nn.functional.linear(lows[i], ws[i]).float()
            refb = torch.zeros(m, H, device=dev)
            for s in range(S):
                xs = xns[i][:, s * H:(s + 1) * H].float()
                ref += torch.sigmoid(gate32[:, s * H:(s + 1) * H]) * xs
                refb += torch.sigmoid(gb[:, s * H:(s + 1) * H]) * xs
            ref /= S; refb /= S
            a, b = out_f[i].float(), out_u[i].float()
            rel_f += ((a - ref).norm() ** 2).item(); maxf = max(maxf, float((a - ref).abs().max()))
            rel_u += ((b - ref).norm() ** 2).item(); maxu = max(maxu, float((b - ref).abs().max()))
            rel_u32 += ((b - refb).norm() ** 2).item()
        r = {
            "first_call_s": round(first_s, 2),
            "fused_vs_fp32_rel": round((rel_f / (L * m * H)) ** 0.5, 6),
            "unfused_vs_fp32_rel": round((rel_u / (L * m * H)) ** 0.5, 6),
            "unfused_vs_fp32_bf16gate_rel": round((rel_u32 / (L * m * H)) ** 0.5, 6),
            "fused_max_abs": round(maxf, 5), "unfused_max_abs": round(maxu, 5),
            "fused_vs_unfused_rel": round((sum(((out_f[i].float() - out_u[i].float()).norm() ** 2).item() for i in range(L)) / (L * m * H)) ** 0.5, 6),
        }
        r["fused"] = time_graph(lambda: [fused(lows[i], xns[i], ws[i]) for i in range(L)])
        r["unfused"] = time_graph(lambda: [gate_mix(xns[i], torch.nn.functional.linear(lows[i], ws[i])) for i in range(L)])
        r["gemm_only"] = time_graph(lambda: [torch.nn.functional.linear(lows[i], ws[i]) for i in range(L)])
        r["gate_mix_only"] = time_graph(lambda: [gate_mix(xns[i], out_g[i]) for i in range(L)])
        fu, uf = r["fused"]["us_per_replay_min"], r["unfused"]["us_per_replay_min"]
        r["fused_us_per_call"] = round(fu / L, 3); r["unfused_us_per_call"] = round(uf / L, 3)
        r["delta_us_per_step"] = round(uf - fu, 1)
        res["ms"][m] = r
        log(f"M={m:3d} first {first_s:6.1f}s | fused {fu:8.1f} us/48 calls ({fu/L:5.2f} each) vs unfused {uf:8.1f} ({uf/L:5.2f}) -> {(uf-fu)/L:+.2f} us/call, {(uf-fu):+.0f} us/step"
            f" | gemm {r['gemm_only']['us_per_replay_min']:.0f} + mix {r['gate_mix_only']['us_per_replay_min']:.0f}"
            f" | power {r['fused']['power_W']}/{r['unfused']['power_W']} W contended {r['fused']['contended'] or r['unfused']['contended']}"
            f" | rel vs fp32: fused {r['fused_vs_fp32_rel']} unfused {r['unfused_vs_fp32_rel']} (bf16-gate {r['unfused_vs_fp32_bf16gate_rel']}) f-vs-u {r['fused_vs_unfused_rel']}")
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
