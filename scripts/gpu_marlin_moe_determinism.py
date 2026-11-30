#!/usr/bin/env python3
"""Is the Marlin MoE kernel bit-reproducible for identical inputs? (upstream #52525)

The model calls Marlin MoE with `sorted_token_ids` from moe_align_block_size,
whose atomic-rank path (many experts) orders the tokens inside an expert by
thread arrival. Three variants, `reps` identical calls each, same weights,
same inputs, same routing:

  stock      a fresh moe_align_block_size before every call (what the model does)
  frozen     one alignment output reused by every call  -> is the kernel itself
             deterministic once the order is fixed?
  canonical  a fresh alignment, then the tokens of every expert sorted ascending
             (what upstream #52532 proposes; not valid for block_size_m 8)

Shapes follow the leoncca AWQ-g32 checkpoint (E K I TOPK GROUP BITS from
the environment: 512 experts, hidden 2560, expert intermediate 640, group
32, top-k 10); the weights are random bytes (the order sensitivity of a
kernel does not depend on the values).

usage: [SKEW=3 E=512 K=2560 I=640 TOPK=10] python3 gpu_marlin_moe_determinism.py <device> <reps> [M ...]
"""
import hashlib
import os
import sys
import types

import torch

dev = torch.device(f"cuda:{sys.argv[1]}")
reps = int(sys.argv[2])
Ms = [int(x) for x in sys.argv[3:]] or [16, 720, 2880]

from vllm import _custom_ops as ops  # noqa: E402
from vllm.model_executor.layers.fused_moe.experts.marlin_moe import (  # noqa: E402
    _fused_marlin_moe,
)
from vllm.model_executor.layers.fused_moe.moe_align_block_size import (  # noqa: E402
    moe_align_block_size,
)
from vllm.model_executor.layers.fused_moe.oracle.int_wna16 import (  # noqa: E402
    _process_awq_weights_marlin,
)
from vllm.scalar_type import scalar_types  # noqa: E402

# leoncca AWQ-g32: 512 experts, hidden 2560, expert intermediate 640, group 32, top-k 10
E, K, I, TOPK, GROUP, BITS = (int(os.environ[x]) for x in ("E", "K", "I", "TOPK", "GROUP", "BITS"))
PACK = 8
props = torch.cuda.get_device_properties(dev)
print(f"device {dev} {props.name} SMs {props.multi_processor_count} torch {torch.__version__} reps {reps}", flush=True)
torch.manual_seed(0)

R = 2**31 - 1
with torch.device(dev):
    # checkpoint layout: [E, in_features, out_features // 8] int32, packed along the output dim
    w13_q = torch.randint(-R, R, (E, K, 2 * I // PACK), dtype=torch.int32)
    w2_q = torch.randint(-R, R, (E, I, K // PACK), dtype=torch.int32)
    w13_s = (torch.rand(E, K // GROUP, 2 * I, dtype=torch.float16) * 0.01 + 0.001)
    w2_s = (torch.rand(E, I // GROUP, K, dtype=torch.float16) * 0.01 + 0.001)
    w13_z = torch.randint(0, R, (E, K // GROUP, 2 * I // PACK), dtype=torch.int32)
    w2_z = torch.randint(0, R, (E, I // GROUP, K // PACK), dtype=torch.int32)
layer = types.SimpleNamespace(intermediate_size_per_partition=I)
w1, w2, s1, s2, z1, z2, _, _ = _process_awq_weights_marlin(
    layer, BITS, PACK, GROUP, w13_q, w2_q, w13_s, w2_s, w13_z, w2_z
)
del w13_q, w2_q
torch.cuda.empty_cache()
print(f"marlin weights w1 {tuple(w1.shape)} {w1.dtype}, w2 {tuple(w2.shape)}, scales {tuple(s1.shape)} {s1.dtype}, zeros {tuple(z1.shape)} {z1.dtype}", flush=True)
QT = scalar_types.uint4


def align(topk_ids, block):
    return moe_align_block_size(topk_ids, block, E, None, ignore_invalid_experts=True)


def canonical(sorted_token_ids, expert_ids, num_tokens_post_padded, block, numel):
    """Inside every expert's range of sorted_token_ids: tokens ascending, padding
    last. The kernel splits the K reduction of a tile by the tile's position in
    the sorted list, so a token that lands in another block of its expert gets
    another reduction tree (#52525); with this order a given routing always
    produces the same sorted_token_ids. Blocks beyond the valid ones keep
    their place at the end (never read). No host sync."""
    n = sorted_token_ids.numel()
    ent = expert_ids.repeat_interleave(block)[:n].to(torch.int64)
    idx = torch.arange(n, device=sorted_token_ids.device, dtype=torch.int64)
    valid_block = (idx // block) < (num_tokens_post_padded.to(torch.int64) // block)
    tok = sorted_token_ids.to(torch.int64).clamp_(max=numel)
    # valid expert block: expert id then token (padding = numel goes last inside
    # the expert); filler block without expert inside the valid range: after the
    # experts; block beyond the valid range: to the very end, original order
    key = torch.where(
        ent >= 0,
        (ent << 40) | tok,
        torch.where(valid_block, (1 << 61) + idx, (1 << 62) + idx),
    )
    key = torch.where(valid_block & (ent >= 0), (ent << 40) | tok, key)
    return sorted_token_ids[torch.argsort(key, stable=True)]


def run(x, topk_w, topk_ids, block, mode, frozen):
    if mode == "frozen":
        st, ei, np_ = frozen
    else:
        st, ei, np_ = align(topk_ids, block)
        if mode == "canonical":
            st = canonical(st, ei, np_, block, topk_ids.numel())
    out = _fused_marlin_moe(
        hidden_states=x,
        w1=w1,
        w2=w2,
        bias1=None,
        bias2=None,
        w1_scale=s1,
        w2_scale=s2,
        topk_weights=topk_w,
        num_topk=TOPK,
        quant_type=QT,
        apply_router_weight_on_input=False,
        expert_map=None,
        block_size_m=block,
        sorted_token_ids=st,
        expert_ids=ei,
        num_tokens_post_padded=np_,
        topk_ids=topk_ids,
        w1_zeros=z1,
        w2_zeros=z2,
    ).view(-1, TOPK, K)
    return out.sum(dim=1)


def h(t):
    return hashlib.sha1(t.contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()[:10]


for M in Ms:
    x = torch.randn(M, K, dtype=torch.bfloat16, device=dev)
    # SKEW > 0: some experts are popular with every token (real routing is
    # skewed; uniform random routing did not show the order sensitivity)
    logits = torch.randn(M, E, device=dev) + float(os.environ.get("SKEW", "0")) * torch.randn(E, device=dev)
    topk_w, topk_ids = torch.topk(torch.softmax(logits, -1), TOPK, dim=-1)
    topk_ids = topk_ids.to(torch.int32)
    topk_w = (topk_w / topk_w.sum(-1, keepdim=True)).float()
    block = 8
    for b in (8, 16, 32, 48, 64):
        if M * TOPK / E / b < 0.9:
            block = b
            break
    frozen = align(topk_ids, block)
    order_same = sum(1 for _ in range(reps) if torch.equal(align(topk_ids, block)[0], frozen[0]))
    print(f"M={M}: block_size_m={block}, tokens post padded {int(frozen[2])}; alignment identical to the first in {order_same}/{reps} calls", flush=True)
    for mode in ("stock", "frozen", "canonical"):
        hs, first, worst, ndiff = set(), None, 0.0, 0
        for _ in range(reps):
            out = run(x, topk_w, topk_ids, block, mode, frozen)
            torch.cuda.synchronize()
            hs.add(h(out))
            if first is None:
                first = out
            else:
                worst = max(worst, (out.float() - first.float()).abs().max().item())
                ndiff = max(ndiff, int((out != first).sum().item()))
        n = first.numel()
        print(
            f"    {mode:<9} distinct results {len(hs)}/{reps}; vs the first call: up to {ndiff}/{n} elements differ "
            f"({ndiff / n:.1%}), max |diff| {worst:.4e}",
            flush=True,
        )
print("done")
