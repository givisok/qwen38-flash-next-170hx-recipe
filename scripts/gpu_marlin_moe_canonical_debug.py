#!/usr/bin/env python3
"""Debug aid: is canonical() a permutation inside each expert's range?

Prints, for one routing, the alignment output and the canonical form, and
compares canonical() with an explicit loop reference. Also checks the kernel
result of the explicit reference against the stock call.

usage: python3 gpu_marlin_moe_canonical_debug.py <device> [M]
"""
import os
import sys
import types

import torch

dev = torch.device(f"cuda:{sys.argv[1]}")
M = int(sys.argv[2]) if len(sys.argv) > 2 else 16
from vllm import _custom_ops as ops  # noqa: E402
from vllm.model_executor.layers.fused_moe.experts.marlin_moe import _fused_marlin_moe  # noqa: E402
from vllm.model_executor.layers.fused_moe.moe_align_block_size import moe_align_block_size  # noqa: E402
from vllm.model_executor.layers.fused_moe.oracle.int_wna16 import _process_awq_weights_marlin  # noqa: E402
from vllm.scalar_type import scalar_types  # noqa: E402

E, K, I, TOPK, GROUP, BITS = 512, 2560, 640, 10, 32, 4
PACK = 8
torch.manual_seed(0)
R = 2**31 - 1
with torch.device(dev):
    w13_q = torch.randint(-R, R, (E, K, 2 * I // PACK), dtype=torch.int32)
    w2_q = torch.randint(-R, R, (E, I, K // PACK), dtype=torch.int32)
    w13_s = torch.rand(E, K // GROUP, 2 * I, dtype=torch.float16) * 0.01 + 0.001
    w2_s = torch.rand(E, I // GROUP, K, dtype=torch.float16) * 0.01 + 0.001
    w13_z = torch.randint(0, R, (E, K // GROUP, 2 * I // PACK), dtype=torch.int32)
    w2_z = torch.randint(0, R, (E, I // GROUP, K // PACK), dtype=torch.int32)
w1, w2, s1, s2, z1, z2, _, _ = _process_awq_weights_marlin(
    types.SimpleNamespace(intermediate_size_per_partition=I), BITS, PACK, GROUP, w13_q, w2_q, w13_s, w2_s, w13_z, w2_z
)
del w13_q, w2_q
torch.cuda.empty_cache()
x = torch.randn(M, K, dtype=torch.bfloat16, device=dev)
logits = torch.randn(M, E, device=dev) + 3.0 * torch.randn(E, device=dev)
topk_w, topk_ids = torch.topk(torch.softmax(logits, -1), TOPK, dim=-1)
topk_ids = topk_ids.to(torch.int32)
topk_w = (topk_w / topk_w.sum(-1, keepdim=True)).float()
block = 8
for b in (8, 16, 32, 48, 64):
    if M * TOPK / E / b < 0.9:
        block = b
        break
st, ei, np_ = moe_align_block_size(topk_ids, block, E, None, ignore_invalid_experts=True)
P = int(np_)
numel = topk_ids.numel()
print(f"M={M} block={block} num_tokens_post_padded={P} st.numel={st.numel()} ei.numel={ei.numel()} numel={numel}")
print("st[:P] head ", st[:40].tolist())
print("st[P:] uniq ", torch.unique(st[P:]).tolist()[:10], "min", int(st[P:].min()), "max", int(st[P:].max()))
print("ei[:P//b]   ", ei[: P // block].tolist())
print("ei[P//b:] uniq", torch.unique(ei[P // block :]).tolist()[:10])
print("count of st==numel in valid:", int((st[:P] == numel).sum()), " st>=numel in valid:", int((st[:P] >= numel).sum()), " st<0:", int((st[:P] < 0).sum()))


def canonical(sorted_token_ids, expert_ids, num_tokens_post_padded, block, numel):
    n = sorted_token_ids.numel()
    ent = expert_ids.repeat_interleave(block)[:n].to(torch.int64)
    idx = torch.arange(n, device=sorted_token_ids.device, dtype=torch.int64)
    valid_block = (idx // block) < (num_tokens_post_padded.to(torch.int64) // block)
    tok = sorted_token_ids.to(torch.int64).clamp_(max=numel)
    key = torch.where(ent >= 0, (ent << 40) | tok, torch.where(valid_block, (1 << 61) + idx, (1 << 62) + idx))
    key = torch.where(valid_block & (ent >= 0), (ent << 40) | tok, key)
    return sorted_token_ids[torch.argsort(key, stable=True)]


def reference(st, ei, P, block):
    out = st.clone()
    pos = 0
    b = 0
    while pos < P:
        e = int(ei[b])
        # the whole contiguous range of this expert
        end_b = b
        while end_b + 1 < P // block and int(ei[end_b + 1]) == e:
            end_b += 1
        lo, hi = b * block, (end_b + 1) * block
        vals = st[lo:hi].tolist()
        valid = sorted(v for v in vals if v < numel)
        out[lo:hi] = torch.tensor(valid + [numel] * (hi - lo - len(valid)), dtype=st.dtype, device=st.device)
        b, pos = end_b + 1, (end_b + 1) * block
    return out


c = canonical(st, ei, np_, block, numel)
r = reference(st, ei, P, block)
print("canonical == reference on the valid range:", bool(torch.equal(c[:P], r[:P])), " beyond:", bool(torch.equal(c[P:], st[P:])))
if not torch.equal(c[:P], r[:P]):
    d = (c[:P] != r[:P]).nonzero().flatten().tolist()
    print("first differing positions:", d[:12], "of", P)
    print("st:", st[: 3 * block].tolist())
    print("c :", c[: 3 * block].tolist())
    print("r :", r[: 3 * block].tolist())
    print("c tail of valid:", c[P - block : P + block].tolist())
    print("r tail of valid:", r[P - block : P + block].tolist())


def run(st_):
    out = _fused_marlin_moe(
        hidden_states=x, w1=w1, w2=w2, bias1=None, bias2=None, w1_scale=s1, w2_scale=s2, topk_weights=topk_w,
        num_topk=TOPK, quant_type=scalar_types.uint4, apply_router_weight_on_input=False, expert_map=None,
        block_size_m=block, sorted_token_ids=st_, expert_ids=ei, num_tokens_post_padded=np_, topk_ids=topk_ids,
        w1_zeros=z1, w2_zeros=z2,
    ).view(-1, TOPK, K)
    return out.sum(dim=1)


a, b_, c_ = run(st), run(r), run(c)
print("stock vs reference-order:", int((a != b_).sum()), "elements differ; stock vs canonical:", int((a != c_).sum()))
