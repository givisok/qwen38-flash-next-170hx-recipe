# SPDX-License-Identifier: Apache-2.0
"""Per-op trace of model forwards: where do two identical forwards diverge?

Installed by sitecustomize.py when ND_TRACE=1 (PYTHONPATH must hold this
directory). Every python process of the server gets an import hook that
patches GPUModelRunner.execute_model once that module is imported; nothing
else changes and nothing is traced until the file <TRACE_DIR>/armed exists.
While it exists, each forward runs under a TorchDispatchMode that hashes the
tensor arguments before and after EVERY torch op (aten and vLLM custom ops)
and, through a wrapper on triton.runtime.jit.JITFunction.run, the tensor
arguments of every Triton launch after it ran. One file per forward:
<TRACE_DIR>/r<rank>_<n>.txt with a header (rank, forward number,
token count, sha1 of the first 8 token ids), then one op per line:

    <i> <op> | in <digests before> | out <args after> -> <returned>

with one digest  <dtype><shape>@<data_ptr hex>=<sha1 of the first 8192 elements>  per
tensor: the address lets scripts/nd_fpdiff.py tell a tensor that is read again
from scratch that is overwritten before anything reads it). Tensors up to 4M
Elements are hashed whole, bigger ones (weights, caches) in their first 8192.

For an op whose "in" digests agree between two identical forwards while its
"out" digests do not, the op itself is the source. Each digest synchronises
the device and copies the tensor to the host: a race between streams that
needs the normal timing may hide, an order-dependent atomic inside a kernel
does not.

Diagnostic boot only, with enforce-eager: inside a replayed CUDA graph or a
torch.compile'd region no op reaches the dispatcher. scripts/nd_diff.py
compares two traces.
"""

import hashlib
import importlib.abc
import importlib.util
import os
import sys
import time

TRACE_DIR = os.environ.get("ND_TRACE_DIR", "/tmp/nd-trace")
ARMED = os.path.join(TRACE_DIR, "armed")
TARGET = "vllm.v1.worker.gpu.model_runner"
# (module, class, method): a custom op is opaque to the mode, so the method
# it calls is wrapped to re-enter the active mode (the fused MoE block)
OPAQUE = ("vllm.model_executor.layers.fused_moe.runner.moe_runner", "MoERunner", "_forward_impl")
LIMIT = 8192  # elements of each tensor that enter the digest ...
WHOLE = 4 << 20  # ... unless the tensor is at most this large: then all of it. A
# divergence that starts in row 4 of a 112-row tensor is invisible to a
# 3-row digest, and the first op that shows it is then a later one.

_ACTIVE = {"mode": None, "busy": 0}  # busy: inside __torch_dispatch__, the mode is off the stack
_HEADER = {}  # token count and first token ids of the forward being traced
_DONE = set()  # target modules already hooked


def log(msg):
    print(f"nd_trace[{os.getpid()}]: {msg}", file=sys.stderr, flush=True)


class _Hook(importlib.abc.MetaPathFinder):
    """Patch the model runner and the MoE runner right after their modules were
    executed."""

    def find_spec(self, fullname, path=None, target=None):
        if fullname not in (TARGET, OPAQUE[0]) or fullname in _DONE:
            return None
        _DONE.add(fullname)
        if len(_DONE) == 2:
            sys.meta_path.remove(self)  # both modules handled
        spec = importlib.util.find_spec(fullname)
        if spec is None or not hasattr(spec.loader, "exec_module"):
            log(f"cannot hook {fullname}")
            return None
        orig = spec.loader.exec_module

        def exec_module(module, _orig=orig, _name=fullname):
            _orig(module)
            try:
                if _name == TARGET:
                    patch_runner(module)
                else:
                    patch_opaque(module, *OPAQUE[1:])
            except Exception as e:  # noqa: BLE001
                log(f"patching failed: {e!r}")

        spec.loader.exec_module = exec_module
        return spec


def patch_opaque(module, cls_name, method_name):
    """Wrap a method that a custom op calls: inside it the active mode is
    pushed back, so the ops of that op are traced too."""
    cls = getattr(module, cls_name, None)
    fn = getattr(cls, method_name, None) if cls is not None else None
    if fn is None:
        log(f"cannot wrap {cls_name}.{method_name}")
        return

    def wrapper(self, *args, **kwargs):
        mode = _ACTIVE["mode"]
        if mode is None:
            return fn(self, *args, **kwargs)
        with mode:  # the mode was popped for the custom op's dispatch: push it back inside
            return fn(self, *args, **kwargs)

    wrapper._nd_reenter = True
    setattr(cls, method_name, wrapper)
    log(f"{cls_name}.{method_name} wrapped (traced inside)")

def _make_digests(torch):
    def short(dtype):
        return str(dtype).replace("torch.", "")[:10]

    def digest(t):
        if not isinstance(t, torch.Tensor) or t.is_meta:
            return "?"
        try:
            if t.numel() == 0:
                return f"{short(t.dtype)}[]=empty"
            if t.is_cuda:
                torch.cuda.synchronize()  # the shared expert runs on another stream
            flat = t.reshape(-1)
            part = flat if t.numel() <= WHOLE else flat[:LIMIT]
            raw = part.contiguous().view(torch.uint8).cpu().numpy().tobytes()
            return f"{short(t.dtype)}{tuple(t.shape)}@{t.data_ptr():x}={hashlib.sha1(raw).hexdigest()[:10]}"
        except Exception as e:  # noqa: BLE001
            return f"?{type(e).__name__}"

    def digests(obj, out, depth=0):
        """append one digest per tensor in obj (recursing into lists/tuples/dicts)"""
        if isinstance(obj, torch.Tensor):
            out.append(digest(obj))
        elif isinstance(obj, (list, tuple)) and depth < 3:
            for x in obj:
                digests(x, out, depth + 1)
        elif isinstance(obj, dict) and depth < 3:
            for x in obj.values():
                digests(x, out, depth + 1)

    return digests


def patch_runner(module):
    """called in every process that imported the model runner"""
    import torch
    from torch.utils._python_dispatch import TorchDispatchMode, _pop_mode_temporarily

    digests = _make_digests(torch)
    globals()["_digests"] = digests

    class TraceMode(TorchDispatchMode):
        def __init__(self, path):
            super().__init__()
            self.path = path
            self.lines = []
            self.i = 0

        def emit(self, name, pre, post, ret):
            self.lines.append(
                f"{self.i} {name} | in {','.join(pre) or '-'} | out {','.join(post) or '-'} -> {','.join(ret) or '-'}\n"
            )
            self.i += 1

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            # ops called from here (the hashing) are not redispatched to this mode
            kwargs = kwargs or {}
            _ACTIVE["busy"] += 1
            try:
                pre, post, ret = [], [], []
                digests(args, pre)
                digests(kwargs.values(), pre)
                out = func(*args, **kwargs)
                digests(args, post)
                digests(kwargs.values(), post)
                digests(out, ret)
                self.emit(str(func), pre, post, ret)
            finally:
                _ACTIVE["busy"] -= 1
            return out

        def close(self, header):
            with open(self.path, "w") as f:
                f.write(f"# {header}\n")
                f.writelines(self.lines)

    from triton.runtime.jit import JITFunction

    if not getattr(JITFunction.run, "_nd_traced", False):

        def run(self, *args, **kwargs):
            out = JITFunction.run._nd_orig(self, *args, **kwargs)
            mode = _ACTIVE["mode"]
            if mode is None:
                return out
            name = getattr(self, "__name__", None) or getattr(self.fn, "__name__", "?")

            def record():
                post = []
                digests(args, post)
                digests(kwargs.values(), post)
                mode.emit("triton:" + name, [], post, [])

            # while a torch op is being dispatched the mode is off the stack and
            # the hashing is not redispatched; from plain code (also inside a
            # re-entered custom op) it has to be popped, or the hashing would be
            # traced as ops.
            if torch._C._len_torch_dispatch_stack() > 0:
                with _pop_mode_temporarily():
                    record()
            else:
                record()
            return out

        run._nd_traced = True
        run._nd_orig = JITFunction.run
        JITFunction.run = run
        log("triton launch hook installed")

    runner = module.GPUModelRunner
    if getattr(runner, "_nd_patched", False):
        return
    orig = runner.execute_model
    state = {"n": 0}

    def execute_model(self, model_input, *args, **kwargs):
        if _ACTIVE["mode"] is not None or not os.path.exists(ARMED):
            return orig(self, model_input, *args, **kwargs)
        try:
            rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
        except Exception:  # noqa: BLE001
            rank = 0
        n = state["n"] + 1
        state["n"] = n
        t0 = time.time()
        _HEADER.update(tokens=-1, first8="?")
        mode = TraceMode(os.path.join(TRACE_DIR, f"r{rank}_{n:04d}.txt"))
        with mode:
            _ACTIVE["mode"] = mode
            try:
                out = orig(self, model_input, *args, **kwargs)
            finally:
                _ACTIVE["mode"] = None
        # the header identifies the forward: its size and its first token ids,
        # so traces of two identical requests can be paired
        mode.close(
            f"rank {rank} forward {n} tokens {_HEADER['tokens']} first8 {_HEADER['first8']} pid {os.getpid()}"
        )
        log(f"traced rank {rank} forward {n}: {mode.i} ops, {_HEADER['tokens']} tokens, {time.time() - t0:.1f} s")
        return out

    runner.execute_model = execute_model
    runner._nd_patched = True

    def pre_hook(module, args, kwargs):
        ids = kwargs.get("input_ids") if kwargs else None
        if ids is None and args:
            ids = args[0]
        try:
            ids = ids.reshape(-1)
            _HEADER["tokens"] = int(ids.shape[0])
            _HEADER["first8"] = hashlib.sha1(ids[:8].detach().cpu().numpy().tobytes()).hexdigest()[:10]
        except Exception:  # noqa: BLE001
            _HEADER.update(tokens=-1, first8="?")
        return None

    _orig_init = runner.__init__

    def init(self, *args, **kwargs):
        _orig_init(self, *args, **kwargs)
        try:
            self.model.register_forward_pre_hook(pre_hook, with_kwargs=True)
        except Exception as e:  # noqa: BLE001
            log(f"forward pre-hook failed: {e!r}")

    runner.__init__ = init
    os.makedirs(TRACE_DIR, exist_ok=True)
    log("model runner patched (traces go to " + TRACE_DIR + ")")


def install():
    os.makedirs(TRACE_DIR, exist_ok=True)
    sys.meta_path.insert(0, _Hook())
    log("import hook armed for " + TARGET + " and " + OPAQUE[0])
