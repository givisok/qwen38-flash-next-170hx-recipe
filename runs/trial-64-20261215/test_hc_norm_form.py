# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Text copyright contributors to the vLLM project
"""hc_combine_norm keeps production's kernel.

Upstream's #72079 (f279912524) computes the same norm with one tile per
stream - another order of one reduction. On the qwen38 rig (3 x CMP 170HX,
SM80) that moved the teacher-forced logprobs of every corpus by -0.012
nat/token and took 2.8 % of the KV pool (2026-12-10..15; the record
runs/night-20261215.txt in the recipe repo). The fork reverts it at every
port; this test keeps the revert from being lost by the next one. It reads
the source and asks for nothing of the GPU.
"""

import inspect

from vllm.models.qwen4_exp.nvidia.ops import hc as hc_ops


def test_combine_norm_keeps_production_s_kernel():
    # on a GPU a @triton.jit function is a JITFunction: its source hangs on .fn
    # (inspect.getsource refuses the JITFunction itself)
    jit_fn = hc_ops._hc_combine_norm_kernel
    kernel = inspect.getsource(getattr(jit_fn, "fn", jit_fn))
    assert "NUM_TILES: tl.constexpr" in kernel
    assert "tl.sum(tl.sum(out * out, axis=1), axis=0)" in kernel
    wrapper = inspect.getsource(hc_ops.hc_combine_norm)
    assert "BLOCK_SIZE = 512" in wrapper
    assert "VLLM_BATCH_INVARIANT" not in wrapper
