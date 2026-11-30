#!/usr/bin/env python3
"""Self-test of nd_trace.py without vLLM or a GPU: a fake model runner with
two deterministic forwards (the traces must be identical) and one with a
random op (nd_diff.py must name the random op as the source). Triton launches
are stood in for by a plain function, once called from plain code (mode on
the stack) and once from inside a torch custom op (mode off the stack).

usage: python3 selftest.py <dir of nd_trace.py> <dir of nd_diff.py>
"""
import os
import subprocess
import sys
import tempfile
import types

site, tools = sys.argv[1], sys.argv[2]
sys.path.insert(0, site)
import torch  # noqa: E402

import nd_trace  # noqa: E402
from triton.runtime.jit import JITFunction  # noqa: E402

tmp = tempfile.mkdtemp(prefix="nd-selftest-")
nd_trace.TRACE_DIR = tmp
nd_trace.ARMED = os.path.join(tmp, "armed")


# a stand-in for the Triton launcher: "launching" fake_kernel(x) is x + 1
def _kernel(x):
    return x + 1


fake = JITFunction(_kernel)
fake.__name__ = "fake_kernel"


class _Launcher:
    def __call__(self, jitfn, *args, **kwargs):
        return _kernel(*args)


JITFunction.run = _Launcher()


# a torch custom op whose Python body launches the kernel
@torch.library.custom_op("ndtest::launch_inside", mutates_args=())
def launch_inside(x: torch.Tensor) -> torch.Tensor:
    return JITFunction.run(fake, x)


class Fake:
    def execute_model(self, model_input, noise=False):
        y = torch.nn.functional.linear(model_input, torch.eye(4))
        y = JITFunction.run(fake, y)  # launch from plain code
        y = torch.ops.ndtest.launch_inside(y)  # launch inside a torch op
        if noise:
            y = y + torch.rand(1)  # the deliberately non-reproducible op
        return y * 2


nd_trace.patch_runner(types.SimpleNamespace(GPUModelRunner=Fake))
open(nd_trace.ARMED, "w").close()
r, mi = Fake(), torch.ones(2, 4)
r.execute_model(mi)
r.execute_model(mi)
r.execute_model(mi, noise=True)
r.execute_model(mi, noise=True)
os.remove(nd_trace.ARMED)
r.execute_model(mi)  # not traced: no fifth file
files = sorted(f for f in os.listdir(tmp) if f.endswith(".txt"))
print("files:", files)
assert files == [f"r0_000{i}.txt" for i in (1, 2, 3, 4)], files
text = open(os.path.join(tmp, "r0_0001.txt")).read()
print(text)
assert text.count("triton:fake_kernel") == 2, text  # one line per launch site
assert "aten.mm" in text or "aten.linear" in text, text
for a, b, expect in (
    ("r0_0001.txt", "r0_0002.txt", "IDENTICAL"),
    ("r0_0003.txt", "r0_0004.txt", "source"),
):
    out = subprocess.run(
        [sys.executable, os.path.join(tools, "nd_diff.py"), os.path.join(tmp, a), os.path.join(tmp, b)],
        capture_output=True,
        text=True,
    ).stdout
    print(out)
    assert expect in out, (a, b, out)
    if expect == "source":
        assert "aten.rand" in out and "<== source" in out, out
print("SELFTEST OK")
