# w49.env of offer 54, run B (2026-12-11): the tree WITHOUT the fix, the same gated config
FORK49=/root/src/vllm-jump/trial-a796-69899
HEAD49=9ce787768d
YML2=/root/qwen38fn/configs/jump-1m-fp8-ssmbf16-mtp4-ngram-a1-rnull-idx.yml
PROBES49=$'. /root/.qwen38fn_env && timeout 300 python3 -I /root/qwen38fn/runs/nd/trial-a796-69899/w46/greedy-check.py 5 3\n. /root/.qwen38fn_env && timeout 200 python3 -I /root/qwen38fn/runs/nd/trial-a796-69899/w46/greedy-under-load.py\nmkdir -p /root/qwen38fn/runs/nd/trial-a796-69899/w46/cand54b/probes && PROD_IMAGE=vllm-jump-test:a7969e71 BUDGET=240 timeout 400 bash /root/qwen38fn/runs/nd/trial-a796-69899/w46/prod-refs.sh /root/qwen38fn/runs/nd/trial-a796-69899/w46/cand54b/probes /root/qwen38fn/configs/jump-1m-fp8-ssmbf16-mtp4-ngram-a1-rnull-idx.yml'
GUARD_GRACE=1800
BOOT_TIMEOUT=600
PROBE_BUDGET=900
