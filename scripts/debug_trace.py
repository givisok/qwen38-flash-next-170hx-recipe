# SPDX-License-Identifier: Apache-2.0
"""Diagnostic trace of model steps with a given token count (VLLM_QWEN38_DEBUG_TRACE=1).

Every operator call (through TorchDispatchMode) and every Triton launch
(JITFunction.run) of a traced step is written with an order-sensitive checksum
of each CUDA tensor it sees, so two traces of the same step line up operation
by operation and the first one whose numbers differ names the kernel. Only
steps whose token count is in VLLM_QWEN38_DEBUG_TRACE_TOKENS are traced, at
most VLLM_QWEN38_DEBUG_TRACE_MAX per token count and process; the rest of the
serving is not touched. The files go to VLLM_QWEN38_DEBUG_TRACE_DIR as
t<tokens>_r<rank>_<n>.jsonl (one JSON per line). Nothing here is for
production without the switch on: model.py calls step() and part() only
when the switch is on.
"""

from __future__ import annotations

import json
import os
import threading
import time
import traceback

import torch
from torch.utils._python_dispatch import TorchDispatchMode

ON = os.environ.get("VLLM_QWEN38_DEBUG_TRACE", "0") == "1"
DIR = os.environ.get("VLLM_QWEN38_DEBUG_TRACE_DIR", "/root/.triton/trace")
TOKENS = {
    int(x)
    for x in os.environ.get("VLLM_QWEN38_DEBUG_TRACE_TOKENS", "").replace(",", " ").split()
}
MAX = int(os.environ.get("VLLM_QWEN38_DEBUG_TRACE_MAX", "4"))
LOG_MAX = int(os.environ.get("VLLM_QWEN38_DEBUG_TRACE_LOG_MAX", "40"))
# DUMP: operator names whose tensors are also saved whole (CPU copies) for
# the first DUMP_MAX traced steps of every token count on DUMP_RANK;
# on the later ones tensors above DUMP_BIG elements (the weights) are left out.
DUMP = set(os.environ.get("VLLM_QWEN38_DEBUG_TRACE_DUMP", "").split())
DUMP_MAX = int(os.environ.get("VLLM_QWEN38_DEBUG_TRACE_DUMP_MAX", "2"))
DUMP_RANK = int(os.environ.get("VLLM_QWEN38_DEBUG_TRACE_DUMP_RANK", "0"))
DUMP_BIG = 1 << 26
_FULL = 1 << 23  # elements read in full; wider tensors are read strided
_local = threading.local()


def _words(x: torch.Tensor) -> torch.Tensor:
    d = x.dtype
    if d in (torch.bfloat16, torch.float16):
        return x.view(torch.int16)
    if d is torch.float32:
        return x.view(torch.int32)
    if d.is_floating_point:
        return x.float().view(torch.int32)
    if d in (torch.bool, torch.uint8):
        return x.view(torch.int8)
    return x


def _checksum(t: torch.Tensor) -> tuple[int, int]:
    """sum of (i + 1) * word_i over every stride-th element, exact in Python;
    the stride says how the tensor was read (1 = every element)."""
    n = t.numel()
    if n == 0:
        return 0, 0
    x = t.detach().reshape(-1)
    stride = -(-n // _FULL)
    if stride > 1:
        x = x.index_select(0, torch.arange(0, n, stride, device=x.device))
    c = _words(x).to(torch.int64)
    return int((c * torch.arange(1, c.numel() + 1, device=c.device)).sum()), stride


def _flat(obj, out: list) -> None:
    if isinstance(obj, torch.Tensor):
        out.append(obj)
    elif isinstance(obj, (tuple, list)):
        for o in obj:
            _flat(o, out)
    elif isinstance(obj, dict):
        for o in obj.values():
            _flat(o, out)


def _callsite() -> str:
    for fr in reversed(traceback.extract_stack()[:-2]):
        p = fr.filename
        i = p.find("/vllm/")
        if i >= 0 and "debug_trace" not in p:
            return f"{p[i + 1 :]}:{fr.lineno}:{fr.name}"
    return ""


class _Rec:
    def __init__(self, path: str, head: dict) -> None:
        self.f = open(path + ".part", "w")
        self.path = path
        self.f.write(json.dumps(head, separators=(",", ":")) + "\n")
        self.sites: dict[str, str] = {}
        self.n = 0
        self.dump = None
        if DUMP and head.get("rank", -1) == DUMP_RANK and head.get("n", 99) <= DUMP_MAX:
            self.dump = os.path.join(DIR, "dump")
            os.makedirs(self.dump, exist_ok=True)
            self.dump_n = head.get("n", 0)
            self.dump_tag = f"t{head.get('tokens', 0)}_{head.get('n', 0)}"


    def add(self, kind: str, name: str, tensors: list, extra: str = "") -> None:
        seen, ts = set(), []
        raw: list = []
        for t in tensors:
            if not isinstance(t, torch.Tensor) or not t.is_cuda:
                continue
            key = (t.data_ptr(), t.storage_offset(), tuple(t.shape))
            if key in seen:
                continue
            seen.add(key)
            raw.append(t)
            try:
                c, k = _checksum(t)
            except Exception as e:  # a dtype reshape cannot do
                c, k = "ERR " + repr(e)[:60], -1
            # shape, dtype, checksum, read stride, address, storage offset
            ts.append([list(t.shape), str(t.dtype)[6:], c, k, t.data_ptr(), t.storage_offset()])
        first = name not in self.sites
        site = self.sites.get(name)
        if first:
            self.sites[name] = site = _callsite()
        self.f.write(
            json.dumps([kind, name, extra, ts, site if first else ""], separators=(",", ":"))
            + "\n"
        )
        if self.dump is not None and name in DUMP:
            first_dump = self.dump_n <= 1
            path = os.path.join(self.dump, f"{self.dump_tag}.op{self.n:04d}.pt")
            torch.save(
                {
                    "kind": kind,
                    "name": name,
                    "extra": extra,
                    "tensors": [
                        t.detach().to("cpu")
                        for t in raw
                        if first_dump or t.numel() <= DUMP_BIG
                    ],
                    "skipped": 0 if first_dump else sum(t.numel() > DUMP_BIG for t in raw),
                },
                path,
            )
            print(f"debug trace: dump -> {path}", flush=True)
        self.n += 1

    def close(self) -> None:
        self.f.close()
        os.replace(self.path + ".part", self.path)


class _Mode(TorchDispatchMode):
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        rec = getattr(_local, "cur", None)
        if rec is not None and not getattr(_local, "busy", False):
            _local.busy = True
            try:
                ts: list = []
                _flat(args, ts)
                _flat(kwargs, ts)
                _flat(out, ts)
                rec.add("op", str(func), ts)
            except Exception as e:
                rec.add("op", "TRACE-ERROR " + repr(e)[:100], [])
            finally:
                _local.busy = False
        return out


def _patch_triton() -> None:
    from triton.runtime.jit import JITFunction

    orig = JITFunction.run
    if getattr(orig, "_q38_trace", False):
        return

    def run(self, *args, **kwargs):
        out = orig(self, *args, **kwargs)
        rec = getattr(_local, "cur", None)
        if rec is not None and not getattr(_local, "busy", False):
            _local.busy = True
            try:
                grid = kwargs.get("grid")
                if callable(grid):
                    try:
                        grid = grid(meta=None)
                    except TypeError:
                        grid = "<fn>"
                extra = f"grid={grid} " + " ".join(
                    f"{k}={v}" for k, v in kwargs.items() if isinstance(v, (int, bool)) and k != "warmup"
                )
                ts: list = []
                _flat(args, ts)
                _flat(kwargs, ts)
                rec.add("triton", getattr(self, "__name__", "") or "?", ts, extra)
            except Exception as e:
                rec.add("triton", "TRACE-ERROR " + repr(e)[:100], [])
            finally:
                _local.busy = False
        return out

    run._q38_trace = True
    JITFunction.run = run


def _patch_moe() -> None:
    """The MoE custom op's body runs below the step's mode: run it under a
    nested one, so the router GEMM, the top-k, the alignment, the canonical
    order launch and the two Marlin GEMMs are traced too."""
    from vllm.model_executor.layers.fused_moe.runner import moe_runner as mr

    orig = mr.MoERunner._forward_impl
    if getattr(orig, "_q38_trace", False):
        return

    def fwd(self, *args, **kwargs):
        rec = getattr(_local, "cur", None)
        if rec is None:
            return orig(self, *args, **kwargs)
        ts: list = []
        _flat(args, ts)
        rec.add("enter", "MoERunner._forward_impl", ts)
        with _Mode():
            out = orig(self, *args, **kwargs)
        ts = []
        _flat(out, ts)
        rec.add("exit", "MoERunner._forward_impl RETURN", ts)
        return out

    fwd._q38_trace = True
    mr.MoERunner._forward_impl = fwd


def _rank() -> int:
    try:
        return torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
    except Exception:
        return -1


def _run(rec: _Rec, fn):
    _patch_triton()
    _patch_moe()
    _local.cur = rec
    _local.busy = False
    try:
        with _Mode():
            out = fn()
    finally:
        _local.cur = None
    ts: list = []
    _flat(out, ts)
    for t in ts:
        rec.add("out", "RESULT", [t])
    rec.close()
    print(
        f"debug trace: {rec.n} operations -> {rec.path}", flush=True
    )
    return out


def step(label: str, num_tokens: int, fn):
    """Run fn under the trace when this step's token count is requested."""
    if not ON:
        return fn()
    _local.on = False
    seen = getattr(_local, "seen", 0)
    _local.seen = seen + 1
    if seen < LOG_MAX:
        print(f"debug trace: forward #{seen + 1} tokens={num_tokens} label={label}", flush=True)
    k = getattr(_local, "counts", None)
    if k is None:
        k = _local.counts = {}
    if num_tokens not in TOKENS or k.get(num_tokens, 0) >= MAX:
        return fn()
    k[num_tokens] = k.get(num_tokens, 0) + 1
    os.makedirs(DIR, exist_ok=True)
    _local.tokens, _local.k = num_tokens, k[num_tokens]
    path = os.path.join(DIR, f"t{num_tokens}_r{_rank()}_{k[num_tokens]}.jsonl")
    rec = _Rec(path, {"label": label, "tokens": num_tokens, "rank": _rank(), "n": k[num_tokens], "t": time.time()})
    _local.on = True
    return _run(rec, fn)


def part(label: str, fn):
    """Run fn under the trace when the step() before it on this thread was traced."""
    if not ON or not getattr(_local, "on", False):
        return fn()
    _local.on = False
    path = os.path.join(DIR, f"t{getattr(_local, 'tokens', 0)}_r{_rank()}_{getattr(_local, 'k', 0)}.{label}.jsonl")
    return _run(_Rec(path, {"label": label, "t": time.time()}), fn)
