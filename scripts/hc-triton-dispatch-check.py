#!/usr/bin/env python3
"""hc-triton-dispatch-check.py - which way GatedResidual._up_gate_mix goes on
this GPU for each token count: the fork's small-M CuTe kernel up to 16 tokens
(capability exactly 8.0), main's Triton kernel from 32 (upstream #71906), the
unfused path in between and as the fallback. The three ways are wrapped so
the one taken is counted, and every output is compared with the unfused path.
Runs from the tree that is to be checked (the tree's modules are imported).
Exit status 1 when a way taken is not the expected one, or a Triton output
is not bitwise equal to the unfused path."""
import os
import types

import torch
import torch.nn.functional as F

import vllm
import vllm.models.qwen4_exp.nvidia.hyperconnection as H
import vllm.models.qwen4_exp.nvidia.ops.cute_dsl.hc_up_gate_mix_small_m as cute
from vllm.models.qwen4_exp.nvidia.ops.hc import (
    hc_up_gate_mix_small_m_supported,
    hc_up_gate_mix_triton_supported,
)
from vllm.model_executor.layers.linear import ReplicatedLinear
from vllm.platforms import current_platform

HIDDEN, RANK, HC = 2560, 320, 4
MS = [1, 5, 16, 17, 24, 31, 32, 40, 80, 512, 2048]
exact80 = current_platform.is_device_capability(80)
print(f"package {vllm.__file__}")
dev = torch.device("cuda:0")
torch.cuda.set_per_process_memory_fraction(float(os.environ.get("HC_MEM_FRACTION", "0.05")))
print(f"device {torch.cuda.get_device_name(dev)}, capability "
      f"{torch.cuda.get_device_capability(dev)}, exact sm80 {exact80}, "
      f"family {current_platform.is_device_capability_family(80)}")

taken = []


def wrap(name, fn):
    def wrapper(*args, **kwargs):
        taken.append(name)
        return fn(*args, **kwargs)
    return wrapper


gate_mix = H.hc_gate_mix
H.hc_up_gate_mix_triton = wrap("triton", H.hc_up_gate_mix_triton)
cute.hc_up_gate_mix_small_m = wrap("cute", cute.hc_up_gate_mix_small_m)
H.hc_gate_mix = wrap("unfused", H.hc_gate_mix)


class Linear(ReplicatedLinear):
    """What _up_gate_mix needs of the module: a weight, and the type."""

    def __init__(self, weight):
        torch.nn.Module.__init__(self)
        self.weight = torch.nn.Parameter(weight)

    def forward(self, x):
        return F.linear(x, self.weight)


torch.manual_seed(0)
w_up = (torch.randn(HC * HIDDEN, RANK, device=dev, dtype=torch.float32) * RANK**-0.5).to(torch.bfloat16)
gated = types.SimpleNamespace(
    input_mix_weight_up=Linear(w_up),
    hc_count=HC,
    _use_hc_up_gate_mix_small_m=hc_up_gate_mix_small_m_supported(w_up, HC),
    _use_hc_up_gate_mix_tcgen05=False,
    _use_hc_up_gate_mix_triton=hc_up_gate_mix_triton_supported(w_up, HC),
)
print(f"flags: small_m {gated._use_hc_up_gate_mix_small_m}, triton {gated._use_hc_up_gate_mix_triton}")
bad = 0
print(f"{'M':>6} {'way taken':>10} {'expected':>10} {'bitwise vs unfused':>19}")
for m in MS:
    lowrank = torch.randn(m, RANK, device=dev, dtype=torch.float32).to(torch.bfloat16)
    xn = torch.randn(m, HC * HIDDEN, device=dev, dtype=torch.float32).to(torch.bfloat16)
    taken.clear()
    out = H.GatedResidual._up_gate_mix(gated, lowrank, xn)
    ref = gate_mix(xn, F.linear(lowrank, w_up), HC)
    torch.cuda.synchronize()
    way = taken[-1] if taken else "nothing"
    expected = ("cute" if m <= 16 else "triton" if m >= 32 else "unfused") if exact80 else "n/a"
    same = torch.equal(out, ref)
    ok = not exact80 or (way == expected and (same or way == "cute"))
    bad += not ok
    print(f"{m:>6} {way:>10} {expected:>10} {str(same):>19}{'' if ok else '   <- UNEXPECTED'}")
print(f"## {'ok' if not bad else str(bad) + ' UNEXPECTED'}")
raise SystemExit(1 if bad else 0)
