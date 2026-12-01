#!/bin/bash
# CPU-only: mutual parity of the saved outputs + the timing table
docker run --rm --name hb-compare --network none --memory 3g --cpus 2 -v /root/hb:/bench:ro -v /root/hb/out:/out:ro \
  -e HB_OUT=/out --entrypoint python3 vllm-jump-test:70b67cf8 -I /bench/hb_moe.py compare 2>&1 | grep -v "cpp_extension"
