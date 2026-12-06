#!/usr/bin/env python3
"""marlin_moe_order_bench.py <M ...> - the first Marlin MoE GEMM alone (AWQ 4-bit, group
32, 512 experts, top-10, hidden 2560 -> 1280), the rig's shapes, random
weights, on the GPU the container sees. Per M and routing (env S routings, R
runs each) it separates three things:
  free     - R calls, each with its own moe_align_block_size (the order of
             the tokens inside the expert blocks is the atomic arrival order)
  fixed    - R calls with ONE captured sorted_token_ids (same order every time)
  permuted - one call with the valid entries of every expert reversed
The output buffer is filled with NaN before every call, so a row nobody
writes is seen. A routing counts when any later run differs from the first.
Routing: logits ~ N(0,1) + BIAS * N(0,1) per expert, plus HOTBIAS on a share
HOT of the experts (a few busy ones, the rest thin)."""
import os
import sys
import types

import torch  # noqa: E402
import vllm  # noqa: E402
from vllm import _custom_ops as ops  # noqa: E402
from vllm.model_executor.layers.fused_moe.experts import marlin_moe as mm  # noqa: E402
from vllm.model_executor.layers.fused_moe.moe_align_block_size import (  # noqa: E402
    moe_align_block_size,
)
from vllm.model_executor.layers.fused_moe.oracle.int_wna16 import (  # noqa: E402
    _process_awq_weights_marlin,
)
from vllm.scalar_type import scalar_types  # noqa: E402

E, K, INTER, TOPK, GROUP, PACK = 512, 2560, 640, 10, 32, 8
N2 = 2 * INTER
R = int(os.environ.get("R", "4"))
S = int(os.environ.get("S", "8"))
BIAS = float(os.environ.get("BIAS", "3.0"))
HOT = float(os.environ.get("HOT", "0"))
HOTBIAS = float(os.environ.get("HOTBIAS", "0"))
ANALYZE = os.environ.get("ANALYZE", "1") == "1"
CANON = os.environ.get("CANON", "1") == "1"
CTIME = os.environ.get("CTIME", "1") == "1"


def timed(fn, calls=300):
    """microseconds per call, launched back to back"""
    for _ in range(20):
        fn()
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(calls):
        fn()
    b.record()
    torch.cuda.synchronize()
    return a.elapsed_time(b) * 1000 / calls


def graph_time(fn, calls=48):
    """microseconds per call when the calls are captured in one CUDA graph
    (the way a decode step runs): the graph is replayed 20 times"""
    s0 = torch.cuda.Stream()
    s0.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s0):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(s0)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(calls):
            fn()
    for _ in range(3):
        g.replay()
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(20):
        g.replay()
    b.record()
    torch.cuda.synchronize()
    return a.elapsed_time(b) * 1000 / (20 * calls)
NAN = float("nan")


def make_weights(dev):
    torch.manual_seed(0)
    outs = None
    CH = 128
    for e0 in range(0, E, CH):
        with torch.device(dev):
            q1 = torch.randint(-(2**31), 2**31 - 1, (CH, K, N2 // PACK), dtype=torch.int32)
            q2 = torch.randint(-(2**31), 2**31 - 1, (CH, INTER, K // PACK), dtype=torch.int32)
            a1 = torch.rand(CH, K // GROUP, N2, dtype=torch.float16) * 0.01
            a2 = torch.rand(CH, INTER // GROUP, K, dtype=torch.float16) * 0.01
            r1 = torch.randint(0, 2**31 - 1, (CH, K // GROUP, N2 // PACK), dtype=torch.int32)
            r2 = torch.randint(0, 2**31 - 1, (CH, INTER // GROUP, K // PACK), dtype=torch.int32)
        got = _process_awq_weights_marlin(
            types.SimpleNamespace(intermediate_size_per_partition=INTER), 4, PACK, GROUP,
            q1, q2, a1, a2, r1, r2,
        )[:6]
        del q1, q2, a1, a2, r1, r2
        if outs is None:
            outs = [torch.empty((E, *g.shape[1:]), dtype=g.dtype, device=dev) for g in got]
        for o, g in zip(outs, got):
            o[e0 : e0 + CH].copy_(g)
        del got
        torch.cuda.empty_cache()
    return outs


def route(M, dev, seed=0):
    g = torch.Generator(device=dev)
    g.manual_seed(1234 + 7919 * seed + M)
    bias = BIAS * torch.randn(E, generator=g, device=dev)
    if HOT > 0:
        hot = torch.rand(E, generator=g, device=dev) < HOT
        bias = bias + HOTBIAS * hot.float()
    logits = torch.randn(M, E, generator=g, device=dev) + bias
    w, ids = torch.topk(torch.softmax(logits.float(), -1), TOPK, dim=-1)
    return (w / w.sum(-1, keepdim=True)).float(), ids.to(torch.int32)


def align(ti, b):
    return moe_align_block_size(ti, b, E, None, False, ignore_invalid_experts=True)


def reverse_valid(sorted_ids, expert_ids, post, b, numel):
    """The valid entries of every expert's range in reverse order; the
    padding (numel) stays behind them."""
    out = sorted_ids.clone()
    nb = int(post.item()) // b
    eids = expert_ids[:nb].tolist()
    start = 0
    for i in range(1, nb + 1):
        if i == nb or eids[i] != eids[start]:
            seg = sorted_ids[start * b : i * b]
            real = seg[seg < numel]
            out[start * b : start * b + real.numel()] = real.flip([0])
            start = i
    return out


def gemm(x, c, w1, s1, z1, ws, sorted_ids, eids, post, tw, b, m):
    ops.moe_wna16_marlin_gemm(
        x, c, w1, None, s1, None, z1, ws, sorted_ids, eids, post, tw,
        moe_block_size=b, top_k=TOPK, mul_topk_weights=False,
        b_q_type=scalar_types.uint4, size_m=m, size_n=N2, size_k=K,
        use_atomic_add=False, use_fp32_reduce=True, is_zp_float=False,
    )


def rows_diff(a, b):
    return int((a != b).any(dim=-1).sum())


def worst(first, others):
    return max((rows_diff(first, o) for o in others), default=0)


def analyse(tag, ref, out, s, e_, post, b, ti):
    """Which rows differ between two GEMM outputs and where those rows sit:
    in full or partial blocks, at which position in the block, in which column
    tile, and by how much."""
    rows = (ref != out).any(dim=-1).nonzero().flatten()
    if rows.numel() == 0:
        print(f"    {tag}: identical")
        return
    nb = int(post.item()) // b
    eids = e_[:nb].tolist()
    counts = torch.bincount(ti.flatten().long(), minlength=E).cpu()
    where = torch.empty(nb * b, dtype=torch.int64, device=ref.device)
    where[s[: nb * b].long()] = torch.arange(nb * b, device=ref.device)
    p = where[rows].cpu().tolist()
    blk = [q // b for q in p]
    inblk = [q % b for q in p]
    # the expert's first block: blocks of one expert are contiguous
    first = {}
    for bl in range(nb):
        first.setdefault(eids[bl], bl)
    valid = [min(b, int(counts[eids[bl]]) - (bl - first[eids[bl]]) * b) for bl in blk]
    full = sum(1 for v in valid if v == b)
    cols = ref[rows] != out[rows]
    colidx = cols.any(dim=0).nonzero().flatten().tolist()
    d = (ref[rows].float() - out[rows].float()).abs()
    ncol = cols.sum(-1).tolist()
    # distance in bf16 units of the last place (ULP), ordered integers
    ra = ref[rows].cpu().view(torch.int16).to(torch.int32)
    rb = out[rows].cpu().view(torch.int16).to(torch.int32)
    oa = torch.where(ra < 0, -32768 - ra, ra)
    ob = torch.where(rb < 0, -32768 - rb, rb)
    ulp = (oa - ob).abs()[cols.cpu()]
    refv = ref[rows].float().cpu()[cols.cpu()]
    rel = d.cpu()[cols.cpu()] / refv.abs().clamp_min(1e-30)
    print(
        f"    {tag}: {rows.numel()} rows differ; in FULL blocks {full}, in partial {rows.numel() - full}; "
        f"position in block: min {min(inblk)} median {sorted(inblk)[len(inblk) // 2]} max {max(inblk)}; "
        f"position//16: {[sum(1 for i in inblk if i // 16 == h) for h in range(b // 16)]}; "
        f"column tiles of 256 with differences: {sorted(set(c // 256 for c in colidx))}; "
        f"columns per row: min {min(ncol)} median {sorted(ncol)[len(ncol) // 2]} max {max(ncol)} of {ref.shape[1]}; "
        f"|d| median {d.median().item():.3e} max {d.max().item():.3e}; "
        f"|ref| median {ref[rows].float().abs().median().item():.3e}; "
        f"differing values {ulp.numel()}: ULP distance median {ulp.median().item():.0f} max {int(ulp.max())}, "
        f"share <= 4 ULP {(ulp <= 4).float().mean().item():.3f}, <= 16 ULP {(ulp <= 16).float().mean().item():.3f}; "
        f"relative |d| median {rel.median().item():.2e} max {rel.max().item():.2e}"
    )
    print(
        "      first rows (row, token, slot, block, position in block, valid in block, columns): "
        + "; ".join(
            f"({r}, {r // TOPK}, {r % TOPK}, {bl}, {ib}, {v}, {nc})"
            for r, bl, ib, v, nc in zip(rows[:8].tolist(), blk[:8], inblk[:8], valid[:8], ncol[:8])
        )
    )


def fresh(m, dev):
    return torch.full((m * TOPK, N2), NAN, device=dev, dtype=torch.bfloat16)


def regime(blocks, sms):
    """The kernel's split-K regime for thread_n = 256 and 2 blocks per SM:
    the tiles beyond the grid are split (two-tile SK)."""
    grid = 2 * sms
    tiles = blocks * (N2 // 256)
    part2 = tiles % grid
    if tiles > grid and part2 * 3 <= grid:
        part2 += grid
    iters = -(-(40 * part2) // grid) if tiles > grid else 0
    return f"tiles {tiles}, grid {grid}, part2 {part2}{' (>= grid: lock slot = block id)' if part2 >= grid else ''}, iters {iters}"


def main():
    dev = "cuda"
    p = torch.cuda.get_device_properties(0)
    print(
        f"package {vllm.__file__}; {p.name}, {p.multi_processor_count} SMs; "
        f"BIAS {BIAS} HOT {HOT} HOTBIAS {HOTBIAS}; S {S} R {R}"
    )
    w1, w2, s1, s2, z1, z2 = make_weights(dev)
    ws = torch.zeros(p.multi_processor_count * 4, dtype=torch.int32, device=dev)
    gg = torch.Generator(device=dev)
    gg.manual_seed(99)
    for m in (int(x) for x in sys.argv[1:]):
        b = next((bs for bs in (8, 16, 32, 48, 64) if m * TOPK / E / bs < 0.9), 64)
        x = torch.randn(m, K, generator=gg, device=dev, dtype=torch.float32).to(torch.bfloat16)
        numel = m * TOPK
        free = fixed = perm = nan = orderdiff = canon = 0
        wfree = wfixed = wperm = wcanon = 0
        blocks = None
        analysed = False
        for seed in range(S):
            tw, ti = route(m, dev, seed)
            outs, sids = [], []
            for _ in range(R):
                s, e_, post = align(ti, b)
                c = fresh(m, dev)
                gemm(x, c, w1, s1, z1, ws, s, e_, post, tw, b, m)
                torch.cuda.synchronize()
                outs.append(c)
                sids.append(s)
            blocks = int(post.item()) // b
            orderdiff += int(not all(torch.equal(sids[0], q) for q in sids[1:]))
            wfree = max(wfree, worst(outs[0], outs[1:]))
            free += int(worst(outs[0], outs[1:]) > 0)
            nan += int(any(bool(torch.isnan(o).any()) for o in outs))
            s, e_, post = align(ti, b)
            s, e_, post = s.clone(), e_.clone(), post.clone()
            outs2 = []
            for _ in range(R):
                c = fresh(m, dev)
                gemm(x, c, w1, s1, z1, ws, s, e_, post, tw, b, m)
                torch.cuda.synchronize()
                outs2.append(c)
            wfixed = max(wfixed, worst(outs2[0], outs2[1:]))
            fixed += int(worst(outs2[0], outs2[1:]) > 0)
            if CANON:
                # through canonical_token_order as the MoE calls it
                outs3 = []
                for _ in range(R):
                    s3, e3, post3 = align(ti, b)
                    s3 = mm.canonical_token_order(s3, e3, post3, b, numel)
                    c = fresh(m, dev)
                    gemm(x, c, w1, s1, z1, ws, s3, e3, post3, tw, b, m)
                    torch.cuda.synchronize()
                    outs3.append(c)
                wcanon = max(wcanon, worst(outs3[0], outs3[1:]))
                canon += int(worst(outs3[0], outs3[1:]) > 0)
            sp = reverse_valid(s, e_, post, b, numel)
            c = fresh(m, dev)
            gemm(x, c, w1, s1, z1, ws, sp, e_, post, tw, b, m)
            torch.cuda.synchronize()
            wperm = max(wperm, rows_diff(outs2[0], c))
            perm += int(rows_diff(outs2[0], c) > 0)
            if ANALYZE and rows_diff(outs2[0], c) > 0 and not analysed:
                analysed = True
                analyse("reversed vs fixed order", outs2[0], c, s, e_, post, b, ti)
                # and once more the other way round: the reversed order as the
                # reference against the free orders
                analyse("free run 1 vs fixed order", outs2[0], outs[1], s, e_, post, b, ti)
        timing = ""
        if CTIME and CANON:
            s3, e3, post3 = align(ti, b)
            one = lambda: mm.canonical_token_order(s3, e3, post3, b, numel)  # noqa: E731
            g1 = lambda: gemm(x, fresh(m, dev), w1, s1, z1, ws, s3, e3, post3, tw, b, m)  # noqa: E731
            timing = (
                f"; canonical kernel {timed(one):.1f} us/call eager, {graph_time(one):.2f} us/call in a graph"
                f" (GEMM1 {graph_time(g1, calls=4):.0f} us in a graph)"
            )
        print(
            f"M {m:5d}: block {b}, {blocks} blocks ({regime(blocks, p.multi_processor_count)}); "
            f"free runs: orders differ in {orderdiff} of {S}, OUTPUT DIFFERS in {free} (up to {wfree} rows); "
            f"fixed order: differs in {fixed} (up to {wfixed} rows); "
            f"reversed order: differs in {perm} of {S} (up to {wperm} rows); "
            f"canonical_token_order: differs in {canon} of {S} (up to {wcanon} rows); "
            f"NaN rows in {nan}{timing}"
        )
        sys.stdout.flush()
    del w2, s2, z2
    print("peak memory", f"{torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")


main()
