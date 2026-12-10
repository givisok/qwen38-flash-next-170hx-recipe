#!/usr/bin/env python3
"""dts_spec_check.py <config.yml> - build a serving config's engine config
without a GPU, as scripts/jump-config-check.py does, and print how its
speculative config resolves on the tree that runs: the speculator class and
what it supports, the draft sampling method and the draft temperature scale.
The engram config is dropped first: the CPU platform refuses its disk offload
("disk_offload requires a Qwen4Exp model on CUDA"), and it is no part of the
speculative config. Exit status 0 when the engine config builds.
"""
import os
import sys
import tempfile

import yaml

from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.entrypoints.common.cli_args import make_arg_parser
from vllm.utils.argparse_utils import FlexibleArgumentParser

with open(sys.argv[1]) as f:
    config = yaml.safe_load(f)
config.pop("engram-config", None)
tmp = tempfile.NamedTemporaryFile("w", suffix=".yml", delete=False)  # 0600: the yml carries the key
try:
    yaml.safe_dump(config, tmp)
    tmp.close()
    parser = make_arg_parser(FlexibleArgumentParser("dts-spec-check"))
    args = parser.parse_args(["--config", tmp.name])
    vllm_config = AsyncEngineArgs.from_cli_args(args).create_engine_config()
finally:
    os.unlink(tmp.name)
spec = vllm_config.speculative_config
sc = spec.speculator_config
given = (config.get("speculative-config") or {}).get("draft_temperature_scale", "<not in the yml>")
print(f"speculator {type(sc).__name__}; supports {sorted(sc.supported_options)}")
print(f"method {spec.method} K={spec.num_speculative_tokens} ngram_lookup={spec.ngram_lookup} "
      f"lookup {spec.prompt_lookup_min}..{spec.prompt_lookup_max}")
print(f"draft_sample_method {spec.draft_sample_method}; draft_temperature_scale "
      f"{getattr(spec, 'draft_temperature_scale', '<no such field on this tree>')} "
      f"(the yml gives {given})")
