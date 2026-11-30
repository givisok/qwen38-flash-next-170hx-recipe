# SPDX-License-Identifier: Apache-2.0
"""Load the forward tracer when ND_TRACE=1 (PYTHONPATH = this directory).

Nothing is imported beyond the tracer module itself, which only installs an
import hook; torch and vLLM are untouched until the model runner is imported.
Diagnostic boots only: run-qwen38fn-jump-nd.sh sets the variables.
"""

import os
import sys

if os.environ.get("ND_TRACE") == "1":
    try:
        import nd_trace

        nd_trace.install()
    except Exception as e:  # noqa: BLE001
        print(f"nd_trace: install failed: {e!r}", file=sys.stderr, flush=True)
