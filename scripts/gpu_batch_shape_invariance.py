#!/usr/bin/env python3
"""Does a row's result depend on the rows beside it? (offer 55)

A greedy answer is byte-identical alone and changes beside other requests,
on production too (runs/offer54-20261211.txt). Somewhere a kernel gives a
row other bits when the batch around it changes. Here the same first M0
rows are computed alone and with rows APPENDED to M1, and the first M0 rows
of the two results are compared bitwise:

  router   torch.mm bf16 x bf16 -> fp32, and -> bf16: [M, 2560] x [2560, 256]
  hc       torch.mm bf16 -> bf16:                 [M, 2560] x [2560, 4096]
  lm_head  torch.mm bf16 -> fp32:                 [M, 2560] x [2560, 151936]
  moe      Marlin MoE through the model's own entry, fused_marlin_moe
           (512 experts, top-k 10, the canonical token order as the
           environment says: VLLM_MARLIN_MOE_CANONICAL_ORDER); needs the
           fork's tree on the PYTHONPATH, skipped without it

Written 2026-12-11; not yet run on a GPU. Its self-test was run on a CPU.

Each call is repeated REPS times. A result that is not reproducible run to
run says nothing about the batch: said so, not counted.

  holds    reproducible run to run, and no row changed
  DIFFERS  reproducible run to run, and rows changed with the rows beside
  unknown  not reproducible run to run

An op that DIFFERS here changes the model's row too, unless something
before it already fed it other bits; an op that holds is not the carrier on
these shapes. Random weights and inputs: a kernel's rounding does not depend
on the values; the near-ties of a router's top-k are not modelled.

usage: python3 gpu_batch_shape_invariance.py <device> <M0> [<M1> <M2> ...]
       [REPS=3 E=512 K=2560 I=640 TOPK=10 GROUP=32 BITS=4 V=151936]
       default M1 ...: 35 70 140 560 2880 (one stream of MTP-4 is 5 tokens)
       BATCHSELFTEST=1 python3 gpu_batch_shape_invariance.py
           the comparison on three stand-ins, on the CPU; needs torch only
"""
import hashlib
import os
import sys
import types

import torch

H, E, HC = 2560, 256, 4096
OTHERS_DEFAULT = (35, 70, 140, 560, 2880)
HOLDS, DIFFERS, UNKNOWN = "holds", "DIFFERS", "unknown"


def digest(t: torch.Tensor) -> str:
    return hashlib.sha1(t.contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()[:12]


def compare(name, op, x, m0, m1, reps):
    """The first m0 rows of op(x[:m]) at m = m0 and at m = m1, bitwise."""
    seen = {m0: set(), m1: set()}
    first = {}
    for m in (m0, m1):
        for _ in range(reps):
            out = op(x[:m])[:m0].clone()
            if out.device.type == "cuda":
                torch.cuda.synchronize()
            seen[m].add(digest(out))
            first.setdefault(m, out)
    a, b = first[m0], first[m1]
    rows = int((a != b).any(dim=tuple(range(1, a.dim()))).sum().item())
    worst = (a.float() - b.float()).abs().max().item()
    scale = a.float().abs().max().item()
    if len(seen[m0]) != 1 or len(seen[m1]) != 1:
        state = UNKNOWN
    else:
        state = HOLDS if rows == 0 else DIFFERS
    print(
        f"  {name:<26} M0={m0:<5} M1={m1:<5} run to run distinct {len(seen[m0])}/{reps}, "
        f"{len(seen[m1])}/{reps}; rows changed {rows}/{m0}; "
        f"max |diff| {worst:.3e} (|out|max {scale:.3e})  {state}",
        flush=True,
    )
    return state


def selftest() -> int:
    """Three stand-ins on the CPU: what must hold, what must differ, noise."""
    torch.manual_seed(0)
    x, m0, m1 = torch.randn(140, 16), 5, 140
    checks = [
        (
            "a row of its own (x * 2) holds",
            compare("stand-in x * 2", lambda xx: xx * 2, x, m0, m1, 3),
            HOLDS,
        ),
        (
            "a row that reads the batch mean differs in every row",
            compare(
                "stand-in x + batch mean",
                lambda xx: xx + xx.float().mean(0, keepdim=True).to(xx.dtype),
                x,
                m0,
                m1,
                3,
            ),
            DIFFERS,
        ),
        (
            "a result that is not reproducible run to run is unknown",
            compare("stand-in noise", lambda xx: xx + torch.randint(0, 2, xx.shape), x, m0, m1, 3),
            UNKNOWN,
        ),
        (
            "the same batch compared with itself holds",
            compare("stand-in x * 2, M1 = M0", lambda xx: xx * 2, x, m0, m0, 3),
            HOLDS,
        ),
    ]
    failed = [(what, got, want) for what, got, want in checks if got != want]
    for what, got, want in failed:
        print(f"  FAIL  {what}: got {got}, wanted {want}")
    print(f"BATCHSELFTEST: {len(checks)} checks, {len(failed)} failed")
    return 1 if failed else 0


def gemms(dev, x, m0, others, reps, v):
    """The cuBLAS products of the model's shapes; the weights die with the call."""
    with torch.device(dev):
        w_router = torch.randn(E, H, dtype=torch.bfloat16) * 0.02
        w_hc = torch.randn(HC, H, dtype=torch.bfloat16) * 0.02
        w_head = torch.randn(v, H, dtype=torch.bfloat16) * 0.02
    ops = [
        ("router mm bf16 -> fp32", lambda xx: torch.mm(xx, w_router.T, out_dtype=torch.float32)),
        ("router mm bf16 -> bf16", lambda xx: torch.mm(xx, w_router.T)),
        ("hc     mm bf16 -> bf16", lambda xx: torch.mm(xx, w_hc.T)),
        ("lm_head mm bf16 -> fp32", lambda xx: torch.mm(xx, w_head.T, out_dtype=torch.float32)),
    ]
    states: dict[str, list[str]] = {}
    for m1 in others:
        for name, op in ops:
            try:
                states.setdefault(name, []).append(compare(name, op, x, m0, m1, reps))
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                print(f"  {name:<26} M0={m0:<5} M1={m1:<5} out of memory, skipped", flush=True)
    return states


def main() -> int:
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    dev = torch.device(f"cuda:{sys.argv[1]}")
    m0 = int(sys.argv[2])
    others = [int(v) for v in sys.argv[3:]] or list(OTHERS_DEFAULT)
    reps = int(os.environ.get("REPS", "3"))
    if any(m < m0 for m in others):
        sys.exit("the M1 ... are batches WITH rows appended: none may be below M0")
    mmax = max(others)
    v = int(os.environ.get("V", "151936"))
    props = torch.cuda.get_device_properties(dev)
    print(
        f"device {dev} {props.name} SMs {props.multi_processor_count} torch {torch.__version__} "
        f"cuda {torch.version.cuda} CUBLAS_WORKSPACE_CONFIG={os.environ.get('CUBLAS_WORKSPACE_CONFIG')!r} "
        f"M0 {m0}, batches {others}, reps {reps}",
        flush=True,
    )
    torch.manual_seed(0)
    with torch.device(dev):
        x = torch.randn(mmax, H, dtype=torch.bfloat16)
    states = gemms(dev, x, m0, others, reps, v)
    torch.cuda.empty_cache()

    try:
        from vllm.model_executor.layers.fused_moe.experts.marlin_moe import (  # noqa: E402
            fused_marlin_moe,
        )
        from vllm.model_executor.layers.fused_moe.oracle.int_wna16 import (  # noqa: E402
            _process_awq_weights_marlin,
        )
        from vllm.scalar_type import scalar_types  # noqa: E402
    except ImportError as e:
        print(f"moe: skipped, the fork's tree is not importable here ({e.__class__.__name__}: {e})")
    else:
        e_, k_, i_, topk, group, bits = (
            int(os.environ.get(n, d))
            for n, d in (("E", 512), ("K", 2560), ("I", 640), ("TOPK", 10), ("GROUP", 32), ("BITS", 4))
        )
        pack, big = 8, 2**31 - 1
        with torch.device(dev):
            # checkpoint layout: [E, in_features, out_features // 8] int32
            w13_q = torch.randint(-big, big, (e_, k_, 2 * i_ // pack), dtype=torch.int32)
            w2_q = torch.randint(-big, big, (e_, i_, k_ // pack), dtype=torch.int32)
            w13_s = torch.rand(e_, k_ // group, 2 * i_, dtype=torch.float16) * 0.01 + 0.001
            w2_s = torch.rand(e_, i_ // group, k_, dtype=torch.float16) * 0.01 + 0.001
            w13_z = torch.randint(0, big, (e_, k_ // group, 2 * i_ // pack), dtype=torch.int32)
            w2_z = torch.randint(0, big, (e_, i_ // group, k_ // pack), dtype=torch.int32)
        layer = types.SimpleNamespace(intermediate_size_per_partition=i_)
        w1, w2, s1, s2, z1, z2, _, _ = _process_awq_weights_marlin(
            layer, bits, pack, group, w13_q, w2_q, w13_s, w2_s, w13_z, w2_z
        )
        del w13_q, w2_q
        torch.cuda.empty_cache()
        # skewed like real routing: some experts are popular with every token
        logits = torch.randn(mmax, e_, device=dev) + 3.0 * torch.randn(e_, device=dev)
        topk_w, topk_ids = torch.topk(torch.softmax(logits, -1), topk, dim=-1)
        topk_ids = topk_ids.to(torch.int32)
        topk_w = (topk_w / topk_w.sum(-1, keepdim=True)).float()

        def moe(xx):
            n = xx.shape[0]
            return fused_marlin_moe(
                xx,
                w1,
                w2,
                None,
                None,
                s1,
                s2,
                topk_w[:n],
                topk_ids[:n],
                scalar_types.uint4.id,
                w1_zeros=z1,
                w2_zeros=z2,
            )

        print(
            f"moe: Marlin MoE, {e_} experts, K {k_}, I {i_}, top-k {topk}; "
            f"VLLM_MARLIN_MOE_CANONICAL_ORDER={os.environ.get('VLLM_MARLIN_MOE_CANONICAL_ORDER')!r}",
            flush=True,
        )
        for m1 in others:
            states.setdefault("moe", []).append(compare("moe  fused_marlin_moe", moe, x, m0, m1, reps))

    print("summary:")
    for name, got in states.items():
        verdict = DIFFERS if DIFFERS in got else UNKNOWN if UNKNOWN in got else HOLDS
        print(f"  {name:<26} {verdict}  ({', '.join(got)})")
    print("done")
    return 0


if __name__ == "__main__":
    sys.exit(selftest() if os.environ.get("BATCHSELFTEST") else main())
