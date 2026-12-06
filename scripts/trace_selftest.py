#!/usr/bin/env python3
"""trace_selftest.py - the debug trace module on a small GPU function: two
traces of a deterministic function are identical line by line, a launch with
a racy accumulation (index_add_ over duplicate rows, many blocks) shows up
as differing checksums, other token counts are not traced, and with
VLLM_QWEN38_DEBUG_TRACE_DUMP the named operations leave their tensors whole."""
import json
import os
import sys
import tempfile

os.environ["VLLM_QWEN38_DEBUG_TRACE"] = "1"
os.environ["VLLM_QWEN38_DEBUG_TRACE_DIR"] = tempfile.mkdtemp()
os.environ["VLLM_QWEN38_DEBUG_TRACE_TOKENS"] = "4"
os.environ["VLLM_QWEN38_DEBUG_TRACE_MAX"] = "4"
os.environ["VLLM_QWEN38_DEBUG_TRACE_DUMP"] = "aten.relu.default"
os.environ["VLLM_QWEN38_DEBUG_TRACE_DUMP_MAX"] = "1"

import torch  # noqa: E402
import triton  # noqa: E402
import triton.language as tl  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import debug_trace  # noqa: E402


@triton.jit
def k_add(x_ptr, y_ptr, o_ptr, n, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = i < n
    tl.store(
        o_ptr + i,
        tl.load(x_ptr + i, mask=m) + tl.load(y_ptr + i, mask=m),
        mask=m,
    )


def plain(x, y, out, w):
    h = torch.nn.functional.linear(x, w).relu()
    k_add[(triton.cdiv(h.numel(), 256),)](
        h.view(-1), y.view(-1), out.view(-1), h.numel(), BLOCK=256
    )
    return out * 2.0


def racy(x, y, out, w, idx, vals):
    h = plain(x, y, out, w)
    acc = torch.zeros(4, 8, device=x.device)
    acc.index_add_(0, idx, vals)
    return h + acc[: x.shape[0]]


def read(name):
    """The lines without the buffer addresses (they differ between runs)."""
    out = []
    with open(os.path.join(debug_trace.DIR, name)) as f:
        for i, l in enumerate(f.read().splitlines()):
            if i == 0:
                out.append("{}")
                continue
            o = json.loads(l)
            o[3] = [t[:4] for t in o[3]]
            out.append(json.dumps(o))
    return out


def main():
    torch.manual_seed(0)
    dev = "cuda"
    w = torch.randn(8, 8, device=dev)
    x = torch.randn(4, 8, device=dev)
    y = torch.randn(32, device=dev)
    idx = torch.tensor([0, 1, 2] * 87381, device=dev)[:262143]
    # mixed magnitudes: the rounding of the sum depends on the order of the adds
    vals = torch.randn(idx.numel(), 8, device=dev) * 10.0 ** torch.randint(
        -4, 5, (idx.numel(), 1), device=dev
    ).float()
    ok = True
    for _ in range(2):
        out = torch.zeros_like(x)
        debug_trace.step("forward", 4, lambda: plain(x, y, out, w))
        debug_trace.part("logits", lambda: out.sum())
    a, b = read("t4_r0_1.jsonl"), read("t4_r0_2.jsonl")
    same = a[1:] == b[1:]  # line 0 is the header with the time
    print(f"1. two traces of a deterministic function identical line by line: {same} ({len(a)} lines)")
    ok &= same
    names = [json.loads(l)[1] for l in a[1:]]
    kinds = {json.loads(l)[0] for l in a[1:]}
    tri = [l for l in a if '"triton"' in l]
    print(
        f"2. kinds {sorted(kinds)}; aten ops {sum(n.startswith('aten.') for n in names)}; "
        f"triton launches {len(tri)}; last line name {names[-1]}"
    )
    ok &= bool(tri) and "out" in kinds and names[-1] == "RESULT"
    print("   triton line:", tri[0][:200] if tri else "NONE")
    print("   logits part:", os.path.exists(os.path.join(debug_trace.DIR, "t4_r0_2.logits.jsonl")))
    ok &= os.path.exists(os.path.join(debug_trace.DIR, "t4_r0_2.logits.jsonl"))

    dumpdir = os.path.join(debug_trace.DIR, "dump")
    dumps = sorted(os.listdir(dumpdir)) if os.path.isdir(dumpdir) else []
    print(f"3. whole tensors of the dumped operations: {dumps} (the first traced step only)")
    ok &= len(dumps) == 1 and dumps[0].startswith("t4_1.op")
    if dumps:
        d = torch.load(os.path.join(dumpdir, dumps[0]), weights_only=True)
        t = d["tensors"]
        good = d["name"] == "aten.relu.default" and len(t) == 2 and all(x.is_cpu for x in t) and torch.equal(t[1], torch.relu(t[0]))
        print(f"   {d['kind']} {d['name']}: {len(t)} tensors {[list(v.shape) for v in t]} on the CPU; the second is relu of the first: {good}")
        ok &= good

    for _ in range(2):
        out = torch.zeros_like(x)
        debug_trace.step("forward", 4, lambda: racy(x, y, out, w, idx, vals))
    c, d = read("t4_r0_3.jsonl"), read("t4_r0_4.jsonl")
    diff = [i for i, (p, q) in enumerate(zip(c[1:], d[1:])) if p != q]
    names_c = [json.loads(l)[1] for l in c[1:]]
    print(
        f"4. a racy accumulation: {len(diff)} differing lines; first differing op "
        f"{names_c[diff[0]] if diff else None}; last {names_c[diff[-1]] if diff else None}"
    )
    ok &= bool(diff) and names_c[diff[0]] == "aten.index_add_.default" and names_c[diff[-1]] == "RESULT"

    out = torch.zeros_like(x)
    debug_trace.step("forward", 5, lambda: plain(x, y, out, w))
    files = sorted(os.listdir(debug_trace.DIR))
    print(f"5. a step with another token count is not traced: files {files}")
    ok &= "t5_r0_1.jsonl" not in files
    print("SELFTEST", "PASS" if ok else "FAIL")


main()
