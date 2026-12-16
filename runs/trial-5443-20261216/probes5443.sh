#!/bin/bash
# probes5443.sh - the four probes and bi_probe on the kept candidate of
# 2026-12-17: the kit's probes44.sh with IMG (the candidate's image) and
# BI_ARGS (bi_probe.py's tag).
IMG=vllm-jump-test:5443de9e BI_ARGS=cand-5443 exec bash /root/qwen38fn/runs/nd/trial-44d1-20261214/probes44.sh
