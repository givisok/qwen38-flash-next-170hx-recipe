#!/usr/bin/env python3
"""Marlin (prod path, canonical order) vs Humming MoE at the Qwen3.8-Flash-Next
AWQ-g32 routed-expert shapes: 512 experts, hidden 2560, intermediate 640,
top-k 10, int4 + group-32 scales + AWQ zero points, bf16 activations.

Synthetic weights (seeded), so the two arms get identical tensors and nothing
is read from the 128 GiB checkpoint. The layers are built through vLLM's real
AutoAWQMoEMethod: create_weights -> process_weights_after_loading -> apply,
i.e. the same conversion and kernel selection a server would do.

  bench --backend marlin|humming [--gemm indexed|grouped_contiguous]
  compare

Outputs go to HB_OUT (default /out/<tag>): result.json + outs.pt.
"""

import argparse
import json
import math
import os
import statistics
import sys
import time
import traceback

import torch

E, H, I, TOPK, GS, PACK = 512, 2560, 640, 10, 32, 8
REV = [0, 4, 1, 5, 2, 6, 3, 7]  # vLLM's _REVERSE_AWQ_PACK_ORDER
MS = [int(m) for m in os.environ.get("HB_MS", "5,10,30,40,60,128,512,2048").split(",")]
SAVE_MS = [5, 40, 2048]
MAXTOK = max(MS)
SEED = 1234
MEM_FRAC = float(os.environ.get("HB_MEM_FRAC", "0.055"))
CHUNK = int(os.environ.get("HB_CHUNK", "32"))
OUT_DIR = os.environ.get("HB_OUT", "/out")
TAG = os.path.basename(OUT_DIR.rstrip("/")) or "run"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def mem():
    free, total = torch.cuda.mem_get_info()
    return {
        "free_GiB": round(free / 2**30, 2),
        "total_GiB": round(total / 2**30, 2),
        "peak_alloc_GiB": round(torch.cuda.max_memory_allocated() / 2**30, 2),
        "reserved_GiB": round(torch.cuda.memory_reserved() / 2**30, 2),
    }


def smi_clock():
    """SM clock of the busiest-visible GPU in MHz (None if unknown)."""
    import re
    import subprocess

    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=clocks.sm", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10,
        ).stdout
        vals = [int(v) for v in re.findall(r"[0-9]+", out)]
        return max(vals) if vals else None
    except Exception:  # noqa: BLE001
        return None


def smi_power():
    """Max power draw over all GPUs the container can see, in W (0 if unknown)."""
    import re
    import subprocess

    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=power.draw", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10,
        ).stdout
        vals = [float(v) for v in re.findall(r"[0-9.]+", out)]
        return max(vals) if vals else 0.0
    except Exception:  # noqa: BLE001
        return 0.0


def smi():
    import subprocess

    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,power.draw,clocks.sm,clocks.mem,temperature.gpu",
             "--format=csv,noheader"], capture_output=True, text=True, timeout=10,
        ).stdout.strip().replace("\n", " | ")
        return out
    except Exception as exc:  # noqa: BLE001
        return f"nvidia-smi unavailable: {exc}"


# ---------------------------------------------------------------- layer build


def make_moe_config(backend):
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.config import (
        FusedMoEConfig,
        FusedMoEParallelConfig,
        RoutingMethodType,
    )

    cfg = FusedMoEConfig(
        num_experts=E,
        experts_per_token=TOPK,
        hidden_dim=H,
        intermediate_size=I,
        num_local_experts=E,
        num_logical_experts=E,
        moe_parallel_config=FusedMoEParallelConfig.make_no_parallel(),
        activation=MoEActivation.SILU,
        in_dtype=torch.bfloat16,
        device=torch.device("cuda", 0),
        routing_method=RoutingMethodType.TopK,
        max_num_tokens=MAXTOK,
    )
    cfg.moe_backend = backend
    return cfg


def patch_awq_chunked(chunk=CHUNK):
    """AWQ -> Humming unpacks every expert at once (uint8 copies, ~5 GiB for
    w13 here). Run the same conversion on chunks of experts and concatenate,
    so the side process stays well inside the GPU's free memory."""
    from humming.schema import awq as awq_schema

    awq_cls = awq_schema.AWQWeightSchema
    orig = awq_cls._convert_humming

    def chunked(self, tensors, shape_n_stacks, shape_k_stacks, param_dtype,
                num_experts=None, allow_inplace=False):
        if not num_experts or num_experts <= chunk:
            return orig(self, tensors, shape_n_stacks, shape_k_stacks, param_dtype,
                        num_experts, allow_inplace)
        schema = self.to_humming_schema(param_dtype)
        outs = []
        for c0 in range(0, num_experts, chunk):
            c1 = min(c0 + chunk, num_experts)
            sub = {
                k: (v[c0:c1] if torch.is_tensor(v) and v.dim() == 3 and v.size(0) == num_experts else v)
                for k, v in tensors.items()
            }
            _, out = orig(self, sub, shape_n_stacks, shape_k_stacks, param_dtype,
                          c1 - c0, allow_inplace)
            outs.append(out)
            torch.cuda.empty_cache()  # hand the chunk temporaries back to the driver
        # every converted tensor keeps the expert dim first (weight and zero
        # point end transposed to [E, N..., K...], the scale as [E, N, K/32])
        merged = {k: torch.cat([o[k] for o in outs], dim=0) for k in outs[0]}
        return schema, merged

    awq_cls._convert_humming = chunked
    return orig


def fill(layer, g):
    def rnd_int32(name):
        p = getattr(layer, name)
        for c0 in range(0, E, 128):
            c1 = min(c0 + 128, E)
            tmp = torch.randint(-2**31, 2**31 - 1, (c1 - c0,) + tuple(p.shape[1:]),
                                dtype=torch.int32, device="cuda", generator=g)
            p.data[c0:c1].copy_(tmp)
            del tmp

    def rnd_zp(name):
        # AWQ stores zero_point + 1 in a nibble; keep it in 1..15 (0 = "16")
        p = getattr(layer, name)
        sh = torch.arange(0, 32, 4, dtype=torch.int32, device="cuda")
        for c0 in range(0, E, 128):
            c1 = min(c0 + 128, E)
            tmp = torch.randint(0, 2**31 - 1, (c1 - c0,) + tuple(p.shape[1:]),
                                dtype=torch.int32, device="cuda", generator=g)
            nib = ((tmp.unsqueeze(-1) >> sh) & 0xF) % 15 + 1
            packed = (nib.to(torch.int32) << sh).sum(-1).to(torch.int32)
            p.data[c0:c1].copy_(packed)
            del tmp, nib, packed

    def rnd_scale(name):
        p = getattr(layer, name)
        for c0 in range(0, E, 128):
            c1 = min(c0 + 128, E)
            tmp = torch.rand((c1 - c0,) + tuple(p.shape[1:]), dtype=torch.float32,
                             device="cuda", generator=g) * 0.009 + 0.001
            p.data[c0:c1].copy_(tmp.to(p.dtype))
            del tmp

    rnd_int32("w13_qweight")
    rnd_int32("w2_qweight")
    rnd_scale("w13_scales")
    rnd_scale("w2_scales")
    rnd_zp("w13_qzeros")
    rnd_zp("w2_qzeros")


def build_layer(backend):
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.quantization.auto_awq import (
        AutoAWQConfig,
        AutoAWQMoEMethod,
    )

    torch.manual_seed(SEED)
    vllm_config = VllmConfig()
    with set_current_vllm_config(vllm_config):
        cfg = make_moe_config(backend)
        quant = AutoAWQConfig(4, GS, True, False)
        method = AutoAWQMoEMethod(quant, cfg)
        layer = torch.nn.Module()
        layer.moe_config = cfg
        layer.params_dtype = torch.bfloat16
        layer.layer_name = f"bench.{backend}"
        layer._expert_routing_tables = lambda: (None, None, None)
        layer.activation = MoEActivation.SILU
        layer.global_num_experts = E
        layer.local_num_experts = E
        layer.expert_map = None
        layer.apply_router_weight_on_input = False
        # what RoutedExperts.__init__ sets and the AWQ paths read
        layer.hidden_size = H
        layer.unpadded_hidden_size = H
        layer.intermediate_size_per_partition = I
        layer.group_size = GS
        layer.top_k = TOPK
        layer.renormalize = True
        with torch.device("cuda"):
            method.create_weights(layer, num_experts=E, hidden_size=H,
                                  intermediate_size_per_partition=I,
                                  params_dtype=torch.bfloat16)
        for name, p in layer.named_parameters():
            assert p.is_cuda, name
            log(f"  {name:14s} {tuple(p.shape)} {p.dtype}")
        g = torch.Generator(device="cuda")
        g.manual_seed(SEED)
        fill(layer, g)
        torch.cuda.synchronize()
        log("weights filled", mem())
        t0 = time.perf_counter()
        method.process_weights_after_loading(layer)
        torch.cuda.synchronize()
        info = {
            "backend_selected": str(getattr(method, "wna16_moe_backend", None)),
            "experts_cls": getattr(getattr(method, "experts_cls", None), "__name__", None),
            "process_weights_s": round(time.perf_counter() - t0, 1),
        }
        kernel = getattr(method, "moe_kernel", None)
        if kernel is not None:
            for attr in ("experts", "_experts"):
                obj = getattr(kernel, attr, None)
                if obj is not None:
                    info["kernel_experts"] = type(obj).__name__
                    break
        for name, p in layer.named_parameters():
            log(f"  after: {name:18s} {tuple(p.shape)} {p.dtype}")
        if hasattr(layer, "humming_configs"):
            for k, c in layer.humming_configs.items():
                log(f"  humming config {k}: {c}")
            for k, s in layer.weight_schemas.items():
                log(f"  weight schema {k}: {s}")
        # everything the layer keeps on the GPU after processing: parameters,
        # buffers and tensor attributes (what a server pays per MoE layer)
        seen, total = set(), 0
        rows = []
        for kind, items in (("param", layer.named_parameters()), ("buffer", layer.named_buffers()),
                            ("attr", ((n, v) for n, v in vars(layer).items() if torch.is_tensor(v)))):
            for n, t in items:
                if t.data_ptr() in seen:
                    continue
                seen.add(t.data_ptr())
                total += t.numel() * t.element_size()
                rows.append(f"    {kind:6s} {n:24s} {str(tuple(t.shape)):22s} {str(t.dtype):16s} {t.numel() * t.element_size() / 2**20:9.1f} MiB")
        log("  GPU tensors after processing (total %.0f MiB = %.2f GiB):\n" % (total / 2**20, total / 2**30) + "\n".join(rows))
        info["layer_tensor_GiB"] = round(total / 2**30, 3)
        return layer, method, info


# ------------------------------------------------------------------- reference


def dequant(qw, scales, qz, zp_offset):
    """AWQ-packed int4 [K, N/8] + scales [K/32, N] + qzeros [K/32, N/8] -> fp32 [K, N]."""
    K, Np = qw.shape
    sh = torch.arange(0, 32, 4, dtype=torch.int32, device=qw.device)
    q = ((qw.unsqueeze(-1) >> sh) & 0xF).to(torch.long)[:, :, REV].reshape(K, Np * PACK)
    z = ((qz.unsqueeze(-1) >> sh) & 0xF).to(torch.long)[:, :, REV].reshape(K // GS, Np * PACK)
    zp = (z.float() + zp_offset).repeat_interleave(GS, 0)
    s = scales.float().repeat_interleave(GS, 0)
    return (q.float() - zp) * s


def reference(raw, x, tw, tid, zp_offset):
    """fp32 MoE over the dequantized synthetic weights: sum_k w_k * E_k(x)."""
    outs = torch.zeros(x.shape[0], H, dtype=torch.float32, device=x.device)
    xf = x.float()
    for e in range(E):
        rows = (tid == e)
        if not bool(rows.any()):
            continue
        idx = rows.any(dim=1).nonzero(as_tuple=True)[0]
        wk = tw.float()[rows].reshape(idx.numel(), -1)[:, :1]  # one hit per (row, e)
        w13 = dequant(raw["w13_qweight"][e], raw["w13_scales"][e], raw["w13_qzeros"][e], zp_offset)
        h = xf[idx] @ w13
        act = torch.nn.functional.silu(h[:, :I]) * h[:, I:]
        w2 = dequant(raw["w2_qweight"][e], raw["w2_scales"][e], raw["w2_qzeros"][e], zp_offset)
        outs.index_add_(0, idx, (act @ w2) * wk)
    return outs


# -------------------------------------------------------------------- timing


def time_m(method, layer, x, tw, tid):
    run = lambda: method.apply(layer, x, tw, tid, None, None)  # noqa: E731
    t0 = time.perf_counter()
    out = run()
    torch.cuda.synchronize()
    first_s = time.perf_counter() - t0
    res = {"first_call_s": round(first_s, 3)}
    n = 30
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n):
        run()
    torch.cuda.synchronize()
    res["eager_us"] = round((time.perf_counter() - t0) / n * 1e6, 1)
    try:
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                run()
        torch.cuda.current_stream().wait_stream(s)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            gout = run()
        # An idle CMP 170HX sits at 1140 MHz; under load it runs at ~1410 MHz
        # and faster. Ramp the clocks with ~1.5 s of continuous work, then time
        # back to back (an nvidia-smi call in between lets the clock drop).
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < 1.5:
            for _ in range(50):
                graph.replay()
            torch.cuda.synchronize()
        res["clock_after_ramp_MHz"] = smi_clock()
        reps = []
        n = max(20, min(400, int(20_000 / max(res["eager_us"], 1))))
        for _ in range(15):
            e0 = torch.cuda.Event(enable_timing=True)
            e1 = torch.cuda.Event(enable_timing=True)
            e0.record()
            for _ in range(n):
                graph.replay()
            e1.record()
            torch.cuda.synchronize()
            reps.append(e0.elapsed_time(e1) * 1000 / n)
        res.update({
            "graph_us_min": round(min(reps), 2),
            "graph_us_median": round(statistics.median(reps), 2),
            "graph_reps": [round(r, 2) for r in reps],
            "graph_n_per_rep": n,
            # W drawn by the busiest GPU right after this M was timed: prod
            # sharing the card shows up here (an idle card draws 45-60 W)
            "max_gpu_power_W": smi_power(),
        })
        res["contended"] = bool(res["max_gpu_power_W"] > 90)
        graph.replay()
        torch.cuda.synchronize()
        out = gout.clone()
        # run-to-run reproducibility of the same input
        out_b = None
        graph.replay()
        torch.cuda.synchronize()
        out_b = gout.clone()
        res["rerun_identical"] = bool(torch.equal(out, out_b))
        res["rerun_diff_elems"] = int((out != out_b).sum())
    except Exception as exc:  # noqa: BLE001
        res["graph_error"] = f"{type(exc).__name__}: {exc}"[:300]
        log("graph capture failed:", res["graph_error"])
    return res, out


def perm_test(method, layer, x, tw, tid, out):
    g = torch.Generator(device="cuda")
    g.manual_seed(7)
    perm = torch.randperm(x.shape[0], generator=g, device=x.device)
    out2 = method.apply(layer, x[perm], tw[perm], tid[perm], None, None)
    torch.cuda.synchronize()
    back = torch.empty_like(out2)
    back[perm] = out2
    diff = (back.float() - out.float()).abs()
    ref = out.float().abs().clamp_min(1e-3)
    return {
        "perm_identical": bool(torch.equal(back, out)),
        "perm_diff_elems": int((diff > 0).sum()),
        "perm_max_abs": round(float(diff.max()), 5),
        "perm_max_rel": round(float((diff / ref).max()), 5),
    }


def embed_test(method, layer, x, tw, tid, out, n=40):
    """The same rows inside a bigger batch: other rows share their experts, so
    every expert sees other row counts and block layouts. A kernel whose
    per-token result depends only on its own row is bit-identical here."""
    m = x.shape[0]
    if m >= n:
        return {"embed_identical": None}
    g = torch.Generator(device="cuda")
    g.manual_seed(11)
    k = n - m
    x2 = torch.cat([x, torch.randn(k, H, generator=g, device="cuda", dtype=torch.float32).to(torch.bfloat16)])
    logits = torch.randn(k, E, generator=g, device="cuda", dtype=torch.float32)
    topv, topi = torch.topk(logits, TOPK, dim=1)
    tw2 = torch.cat([tw, torch.softmax(topv, dim=1).to(torch.float32)]).contiguous()
    tid2 = torch.cat([tid, topi.to(torch.int32)]).contiguous()
    out2 = method.apply(layer, x2, tw2, tid2, None, None)
    torch.cuda.synchronize()
    a, b = out[:m].float(), out2[:m].float()
    d = (a - b).abs()
    return {
        "embed_identical": bool(torch.equal(out[:m], out2[:m])),
        "embed_diff_elems": int((d > 0).sum()),
        "embed_max_abs": round(float(d.max()), 5),
        "embed_rel": round(float(d.norm() / a.norm()), 6),
    }


def bench(backend):
    os.makedirs(OUT_DIR, exist_ok=True)
    torch.cuda.set_per_process_memory_fraction(MEM_FRAC, 0)
    log(f"tag={TAG} backend={backend} torch={torch.__version__} dev={torch.cuda.get_device_name(0)}"
        f" cap={torch.cuda.get_device_properties(0).major}.{torch.cuda.get_device_properties(0).minor}"
        f" mem_frac={MEM_FRAC}")
    log("smi before:", smi())
    try:
        from humming.device import DeviceInfo
        DeviceInfo(0).print()
    except Exception as exc:  # noqa: BLE001
        log("DeviceInfo.print failed:", exc)
    if backend == "humming":
        patch_awq_chunked()
    layer, method, info = build_layer(backend)
    log("layer built", json.dumps(info), mem())
    # the modular kernel takes its scratch from the worker's workspace manager
    from vllm.v1.worker.workspace import init_workspace_manager

    init_workspace_manager(torch.device("cuda", 0))

    torch.cuda.empty_cache()
    result = {"tag": TAG, "backend": backend, "info": info, "ms": {}, "mem_after_build": mem()}
    from vllm.config import VllmConfig
    from vllm.forward_context import set_forward_context

    vllm_config = VllmConfig()
    saved = {}
    g = torch.Generator(device="cuda")
    g.manual_seed(99)
    with set_forward_context(None, vllm_config):
        for m in MS:
            x = (torch.randn(m, H, generator=g, device="cuda", dtype=torch.float32) * 1.0).to(torch.bfloat16)
            logits = torch.randn(m, E, generator=g, device="cuda", dtype=torch.float32)
            topv, topi = torch.topk(logits, TOPK, dim=1)
            tw = torch.softmax(topv, dim=1).to(torch.float32).contiguous()
            tid = topi.to(torch.int32).contiguous()
            res, out = time_m(method, layer, x, tw, tid)
            res.update(perm_test(method, layer, x, tw, tid, out))
            res.update(embed_test(method, layer, x, tw, tid, out))
            result["ms"][m] = res
            log(f"M={m:5d} first {res['first_call_s']:7.3f}s eager {res.get('eager_us')} graph_min {res.get('graph_us_min')} us"
                f" median {res.get('graph_us_median')} rerun_identical {res.get('rerun_identical')}"
                f" perm_identical {res['perm_identical']} ({res['perm_diff_elems']} elems, max {res['perm_max_abs']})"
                f" | clock {res.get('clock_after_ramp_MHz')} MHz power {res.get('max_gpu_power_W')} W contended {res.get('contended')}"
                f" | embed_identical {res.get('embed_identical')} ({res.get('embed_diff_elems')} elems, rel {res.get('embed_rel')})")
            if m in SAVE_MS:
                saved[f"x_{m}"], saved[f"tw_{m}"], saved[f"tid_{m}"] = x.cpu(), tw.cpu(), tid.cpu()
                saved[f"out_{m}"] = out.cpu()
            del x, logits, topv, topi, tw, tid, out
    result["mem_peak"] = mem()
    result["smi_after"] = smi()
    del layer, method
    torch.cuda.empty_cache()
    torch.cuda.ipc_collect()
    log("peak", json.dumps(result["mem_peak"]))

    # reference needs the raw AWQ tensors: rebuild them from the seed (cheap,
    # same generator sequence as fill()) without building the kernels.
    with torch.no_grad():
        raw = {}
        with torch.device("cuda"):
            raw["w13_qweight"] = torch.empty(E, H, 2 * I // PACK, dtype=torch.int32)
            raw["w2_qweight"] = torch.empty(E, I, H // PACK, dtype=torch.int32)
            raw["w13_scales"] = torch.empty(E, H // GS, 2 * I, dtype=torch.bfloat16)
            raw["w2_scales"] = torch.empty(E, I // GS, H, dtype=torch.bfloat16)
            raw["w13_qzeros"] = torch.empty(E, H // GS, 2 * I // PACK, dtype=torch.int32)
            raw["w2_qzeros"] = torch.empty(E, I // GS, H // PACK, dtype=torch.int32)

        class _L(torch.nn.Module):
            pass

        lay = _L()
        for k, v in raw.items():
            lay.register_parameter(k, torch.nn.Parameter(v, requires_grad=False))
        gg = torch.Generator(device="cuda")
        gg.manual_seed(SEED)
        fill(lay, gg)
        torch.cuda.synchronize()
        # sanity: the same fill must reproduce the kernel inputs -> compare with
        # what the kernels saw via the reference error (zp offset chosen to fit).
        for m in SAVE_MS:
            x = saved[f"x_{m}"].to("cuda")
            tw = saved[f"tw_{m}"].to("cuda")
            tid = saved[f"tid_{m}"].to("cuda")
            out = saved[f"out_{m}"].to("cuda").float()
            best = None
            for off in (-1.0, 0.0):
                ref = reference(raw, x, tw, tid, off)
                err = (out - ref)
                rel = (err.norm() / ref.norm()).item()
                if best is None or rel < best[1]:
                    best = (off, rel, float(err.abs().max()), ref)
            off, rel, mx, ref = best
            result["ms"][m].update({"ref_zp_offset": off, "ref_rel_err": round(rel, 5),
                                    "ref_max_abs": round(mx, 4),
                                    "ref_exact_frac": round(float((out == ref.to(out.dtype)).float().mean()), 4)})
            log(f"M={m:5d} vs fp32 reference (zp offset {off}): rel {rel:.4f} max_abs {mx:.4f}"
                f" exact_frac {result['ms'][m]['ref_exact_frac']}")
            saved[f"ref_{m}"] = ref.cpu()
            del ref, err
    torch.save(saved, os.path.join(OUT_DIR, "outs.pt"))
    with open(os.path.join(OUT_DIR, "result.json"), "w") as f:
        json.dump(result, f, indent=1)
    log("done", TAG)


def compare():
    import glob

    runs = {}
    for d in sorted(glob.glob(os.path.join(OUT_DIR, "*"))):
        if os.path.isdir(d) and os.path.exists(os.path.join(d, "result.json")):
            with open(os.path.join(d, "result.json")) as f:
                runs[os.path.basename(d)] = json.load(f)
            runs[os.path.basename(d)]["_outs"] = torch.load(os.path.join(d, "outs.pt"), weights_only=False)
    base = next((k for k in runs if k.startswith("marlin")), None)
    if base is None:
        print("no marlin run to compare against")
        return
    print(f"\n== outputs: {base} vs the others (same synthetic weights and inputs)")
    for tag, r in runs.items():
        if tag == base:
            continue
        for m in SAVE_MS:
            if f"out_{m}" not in r["_outs"]:
                continue
            a = runs[base]["_outs"][f"out_{m}"].float()
            b = r["_outs"][f"out_{m}"].float()
            d = (a - b).abs()
            rel = (d.norm() / a.norm()).item()
            print(f"  M={m:5d} {base} vs {tag}: rel {rel:.4f} max_abs {float(d.max()):.4f}"
                  f" exact_frac {float((d == 0).float().mean()):.4f}")
    print("\n== timing (us per layer call, CUDA graph replay, min of 11 batches)")
    tags = [t for t in runs]
    print("  M     " + "".join(f"{t:>24s}" for t in tags))
    for m in MS:
        row = f"  {m:5d} "
        for t in tags:
            v = runs[t]["ms"].get(str(m)) or runs[t]["ms"].get(m) or {}
            row += f"{str(v.get('graph_us_min', 'n/a')):>24s}"
        print(row)
    print("\n== reference error and invariance")
    for t in tags:
        for m in SAVE_MS:
            v = runs[t]["ms"].get(str(m)) or runs[t]["ms"].get(m) or {}
            print(f"  {t:22s} M={m:5d} ref rel {v.get('ref_rel_err')} (zp off {v.get('ref_zp_offset')})"
                  f" rerun_identical {v.get('rerun_identical')} perm_identical {v.get('perm_identical')}"
                  f" perm_diff {v.get('perm_diff_elems')} first_call {v.get('first_call_s')}s")
    print("\n== process weights / peak memory")
    for t in tags:
        print(f"  {t:22s} info {runs[t]['info']} peak {runs[t].get('mem_peak')}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["bench", "compare"])
    ap.add_argument("--backend", default="marlin", choices=["marlin", "humming"])
    args = ap.parse_args()
    try:
        if args.mode == "bench":
            bench(args.backend)
        else:
            compare()
    except Exception:
        traceback.print_exc()
        log("FAILED", TAG)
        try:
            log("mem at failure", mem())
        except Exception:
            pass
        sys.exit(1)
