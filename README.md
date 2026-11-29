# Qwen3.8-Flash-Next (AWQ-g32, Uncensored) on 3× CMP 170HX — the full recipe

> Main version: English. Russian version: [`README.ru.md`](README.ru.md).

Home LLM rig: **Qwen3.8-Flash-Next 180B-A6B (Uncensored, AWQ-g32)** on vLLM with
pipeline parallelism across 3 **CMP 170HX cards (fuse-unlocked to 80 GiB each,
sm80/Ampere — see [cmp-170hx-driver-fuse](https://github.com/givisok/cmp-170hx-driver-fuse))**,
1M-token context, MTP-4 + n-gram speculative decoding, fp8 KV cache.

**Working point (2026-11-29).** Production = **the fork re-ported onto
`main@70b67cf805`** (vLLM `0.34.1rc1.dev319+g70b67cf805`): the nightly image
with the 11 feature branches of `jump/develop` @ `80e6dc034e` bound over it,
published as one diff — `patches/jump-increment-20261129.diff`. The same
serving recipe, MTP-4 + n-gram lookup, in
[`configs/jump-1m-fp8-ssmbf16-mtp4-ngram.yml`](configs/jump-1m-fp8-ssmbf16-mtp4-ngram.yml);
launcher [`scripts/run-qwen38fn-jump.sh`](scripts/run-qwen38fn-jump.sh);
`scripts/switch-stack.sh jump|old` moves between this base and the old stack
(3.5–4 min). KV pool **8,499,071 tokens / 8.11×** (45.16 GiB). Host 96 GB RAM,
CT 72 GiB (64 GiB until 2026-11-29 21:40 MSK, §2): the 47.7 GiB fp8 PLE table
stays in the page cache and is re-warmed automatically after every server
start (§5). Measured on 2026-11-29 against
the old stack (§4, [`runs/base-jump-switch-20261129.txt`](runs/base-jump-switch-20261129.txt)):
a follow-up turn's TTFT −46…−58 %, cold prefill 5.2k → 14–18k tok/s, the 1M
wall 199.6 → 67.9 s, solo decode 189 / 164 / 251 → 224 / 182 / 256 tok/s
(code / prose / structured), concurrent decode equal or better; needles 18/18,
and logprobs over 673k tokens inside the old stack's own run-to-run noise.
The full table of a second arm, measured on the serving server, is in §7
([`runs/perf-20261129.txt`](runs/perf-20261129.txt)). Rollback is one command. The DFlash lane lives on the old stack only.

**Working point (2026-11-28, until 2026-11-29).** Production = **MTP-4 + n-gram lookup**
([`configs/awq-1m-fp8-ssmbf16-mtp4-ngram.yml`](configs/awq-1m-fp8-ssmbf16-mtp4-ngram.yml),
the launcher's default since 2026-11-11) on fork branch
`decode-boundary-states` @ `7ef71fbc98`: pinned upstream `7d0b4e57` + 32 fork
commits, published as one diff — `patches/fork-increment-20261128.diff`. KV pool
**8,141,786 tokens / 7.76×** (44.38 GiB). Host 96 GB RAM, CT 64 GiB: the 47.7 GiB
fp8 PLE table stays in the page cache and is re-warmed automatically after every
server start (§5). Measured on 2026-11-28 (§7): cold prefill ≈ 5.2k tok/s from
32k to 256k tokens, solo decode ≈ 190–200 (code) / 165 (prose) / 250 (structured)
tok/s, needle 1M 18/18, a follow-up turn costs ≈ 0.19 ms per new token — and no
longer re-prefills the previous reply (§4, item 11). Everything dated
2026-11-02 below is history from the 64 GB cards; what changed since is in §2–§7
under 2026-11-03…29.

Working point (2026-11-02 night): **production = MTP-4** (k=4 + bf16
mamba state @ `gpu-memory-utilization: 0.95`, KV pool **5,282,636 / 5.04×**).
DFlash k5 held prod for one evening, then the storm A/B settled the split:
dflash wins CODE hard (solo 255–256 vs 187.7, +36%; N=8 870 vs 645) and the
1M tail (141.7 vs 121.0 tok/s) — but MTP-4 wins RU analysis content
(**124.9 vs 101.3** solo) and multi-agent storms are near-parity
(52.9 vs 57.7, both ~50% of own solo — a stack property, see
`runs/dflash-1m/storm-ab-20261102.txt`). This rig's agent traffic is
RU-analysis-heavy, so MTP-4 came back. The DFlash k5 lane is now full-1M
(rope-table fix, §4) with a k-schedule — one command away
(`SPEC_MODE=dflash`) for code-heavy sessions.

The new base serves one lane, MTP-4 + n-gram. On the old stack, still one
command away (`scripts/switch-stack.sh old`), the ladder was: MTP-4 + n-gram
(what it served, `awq-1m-fp8-ssmbf16-mtp4-ngram.yml`) →
MTP-4 without n-gram (`CONFIG=$PWD/configs/awq-1m-fp8-ssmbf16-mtp4.yml`, the
rollback lane: one launcher variable) → dflash k5 full-1M
(`awq-1m-fp8-ssmbf16-dflash.yml`, `SPEC_MODE=dflash`; the better lane for
code-heavy work) → MTP-3 (base yml `awq-1m-fp8-ssmbf16.yml`); nothing below
the prod runs today.

---

## 1. Sources — what was taken from where

| Component | Source | What was taken |
|---|---|---|
| Base stack (vLLM fork + docker image + launcher) | [clee/qwen3.8-flash-next-3x170hx](https://github.com/clee/qwen3.8-flash-next-3x170hx) | The `vllm-sm80` fork (the `q38fn/stack` line on top of the pinned nightly `7d0b4e57`), the launch script, PLE streaming from NVMe (preadv), YaRN override, KV tiering (later disabled — see §6) |
| Model (checkpoint) | [leoncca/Qwen3.8-Flash-Next-Uncensored-AWQ-g32](https://huggingface.co/leoncca/Qwen3.8-Flash-Next-Uncensored-AWQ-g32) (~137 GB, 87 shards) | AWQ W4A16 **group-32** (group size 32 chosen to fit the 640-wide experts: 640/4 ranks = 160, divisible by 32 but not by 128), damped GPTQ on 169K rows of real activations, KL 0.0214 / top-1 97.08% vs BF16; PLE table in **fp8** (51 GB instead of 95 GB BF16); calibrated QSA KV scales; MTP draft included; uncensored base is [orcarouter](https://huggingface.co/orcarouter/Qwen3.8-Flash-Next-Uncensored) |
| Tuning for the same model family | [mannydelrio/qwen38-flash-next-2x-cmp170hx](https://github.com/mannydelrio/qwen38-flash-next-2x-cmp170hx) | The idea of explicit **cudagraph capture sizes at stride 4** up to 64 (vLLM rounds the MTP batch up to (1+3)=4 tokens; without this, the tail of a 16-stream decode runs without graphs). Their INT4-PLE (tinybeast plugins) is unportable and unnecessary: PLE already streams from NVMe |
| Previous model (for comparison / rollback) | [Intel/Qwen3.8-Flash-Next-W4A16-AutoRound](https://huggingface.co/Intel/Qwen3.8-Flash-Next-W4A16-AutoRound) | Ran without patches; larger (169 GB), PLE in BF16, slower prefill |
| Chat template | the leoncca checkpoint (`chat_template.jinja`) | thinking mode, reasoning effort **xhigh/medium/low** (any other value → the template rejects with 400) |

Alternatives evaluated and rejected: NVFP4 quant (lambsea) — requires Blackwell;
GGUF/MLX/EXL3 — not vLLM; Mochgolf W4A16-INT8PLE — same size, quality unmeasured,
only proven in someone else's SGLang fork.

## 2. Hardware and container

- Proxmox VE host (kernel `7.0.14-29-z2p-pve`), 96 GB RAM, NVMe, with 3× NVIDIA CMP
  170HX after the OTP fuse burn: **80 GiB of HBM2e per card (79 GiB usable),
  106–112 SM, PCIe Gen3, full SM throughput**. Two cards stay strapped as CMP 170HX
  (Gen3 x16), the third is burned/re-strapped as an A100 PCIe 80GB (Gen3 x8 on
  this board). Patched nvidia-open 615.71.09 with `cmp_a100_ss=1 cmp_lmr=0x28b`;
  the burn, the driver, the module options and the boot fixes are documented in
  [givisok/cmp-170hx-driver-fuse](https://github.com/givisok/cmp-170hx-driver-fuse).
  History: 64 GB / 74 SM / Gen2 from the driver alone (the "unlocked to 64 GB"
  of the October notes), 80 GiB after the first burn on 2026-11-20, SMs + Gen3 +
  the A100 re-strap after the commercial burn and rebuild of 2026-11-26/27 —
  every number dated before 2026-11-27 was taken on 64 GB cards with 74 SM.
- LXC container **CT 101** (Debian, unprivileged, `nesting=1 keyctl=1`):
  - memory 73728 (72 GiB since 2026-11-29 21:40 MSK, applied to the running
    container with `pct set 101 --memory 73728` — no restart; 65536 / 64 GiB
    until then, 26000 until 2026-11-14 — the fp8 PLE table is 47.7 GiB and only
    stays in the page cache with RAM to spare, see §5 "PLE autowarm"; why 72:
    §6, item 12),
    **swap: 0** (swapping only hurts inference: the tmpfs/KV tier starts
    spilling to disk; see §6 "swap"),
  - 32 cores, passthrough of `/dev/nvidia0-2`, `nvidiactl`, `nvidia-uvm*`,
    `lxc.prlimit.memlock: unlimited`,
  - `onboot: 1`, 1.4 TB disk.
- The node's RAM budget (2026-11-29): 94.2 GiB visible (6×16 GB). Container
  limits: CT 101 72 GiB + CT 102 (`hermes`) 8 GiB = 80 GiB, so ~14 GiB stay for
  the host even when both run to their limits — no overcommit, and a neighbour
  container cannot squeeze the PLE cache out of CT 101. A limit change applies
  to a running container (`pct set <vmid> --memory <MiB>`), and the real numbers
  live in the host's cgroups, not in `pct status`:
  `/sys/fs/cgroup/lxc/<vmid>/memory.{max,current,events,stat}`.
- Inside: docker, image `vllm-sm80:q38fn` (built from the clee repo's Dockerfile on
  top of the pinned nightly), the fork tree in `/root/src/vllm-sm80`, models in
  `/home/models` (mounted into the container read-only as `/models`).

## 3. Key configuration decisions

Serve config:
[`configs/jump-1m-fp8-ssmbf16-mtp4-ngram.yml`](configs/jump-1m-fp8-ssmbf16-mtp4-ngram.yml)
— **production since 2026-11-29**, on the new base: the decisions below,
minus `mamba-cache-mode` (gone upstream) plus `engram-config: {disk_offload:
true}` (upstream's way of reading the PLE table from the checkpoint files);
the launcher is `./run-qwen38fn-jump.sh`. On the old stack the same recipe is
[`configs/awq-1m-fp8-ssmbf16-mtp4-ngram.yml`](configs/awq-1m-fp8-ssmbf16-mtp4-ngram.yml)
— production from 2026-11-11 to 11-29, `./run-qwen38fn.sh` defaults to it:
[`configs/awq-1m-fp8-ssmbf16-mtp4.yml`](configs/awq-1m-fp8-ssmbf16-mtp4.yml)
(MTP-4 without n-gram — prod from 2026-11-02 to 11-11, now the rollback lane:
`CONFIG=$PWD/configs/awq-1m-fp8-ssmbf16-mtp4.yml ./run-qwen38fn.sh`),
[`configs/awq-1m-fp8-ssmbf16-dflash.yml`](configs/awq-1m-fp8-ssmbf16-dflash.yml)
(DFlash 2 k=5 + bf16 mamba @ 0.95, full-1M, k-schedule — the code lane,
`SPEC_MODE=dflash`) is one command away, and
[`configs/awq-1m-fp8-ssmbf16.yml`](configs/awq-1m-fp8-ssmbf16.yml) (MTP-3) the deeper
rung. The endpoint requires an API key (`api-key:` in the yml; the repo copies
carry the placeholder `<set-on-server>`).

| Parameter | Value | Why |
|---|---|---|
| `pipeline-parallel-size` | 3 | P2P between the cards is broken (DMA glitches on this hardware) → TP is impossible, PP only |
| `VLLM_PP_LAYER_PARTITION` | **17,17,14** | 48 layers. The last rank carries the target `lm_head` + MTP draft + the W4A16 draft head, and the KV planner takes the **min raw bytes across ranks** — PP2 binds the pool. 2026-10-30: one layer off PP2 → pool 4.69×→4.97×, decode neutral (max layers/rank still 17), N=6 aggregate record 402 tok/s. Earlier: 17,16,15 (utilization sweep, +7.5% single-stream vs 16/16/16); 17,18,13 NOT recommended — hits PP0's byte ceiling and unbalances decode |
| `speculative-config` | `method: mtp, model: …/mtp-fp8, num_speculative_tokens: 4` | +75% single-stream (120 vs 66–70 without MTP); ngram_gpu tried — worse. 2026-10-28: switched to the author's FP8 draft (`mtp-fp8/` in the checkpoint dir) — one config line, +8% single-stream, KV pool 4.29×→4.69×. Depth 4 was rejected on 2026-10-28 (−8% on MTP-3-era stack), then re-won on 2026-11-01 at the bf16-mamba state (solo code 195 vs 169, structured 241 vs 206, no depth cost to 1M) → production. Superseded as prod by DFlash k5 on 2026-11-02 evening (same-day A/B: dflash +36% solo code); MTP-4 came back the same night. **2026-11-11: `ngram_lookup: true`, `prompt_lookup_min/max: 12/16`** (vllm#60615) — an n-gram match in the prompt is proposed before the MTP draft: echo/copy turns +24.7%, file-edit +1.9% (noise), code −3.2%, RU −2.7% (the lookup tax); neutral over 222 turns of live agent traffic, so it stayed the default (`…-mtp4-ngram.yml`) |
| `max-num-seqs` | 16 | 8→16 raised aggregate from 360 to ~500–600 tok/s; cards sit at 84–100% utilization |
| `cudagraph_capture_sizes` | `[1, 2, 5, 10, …, 80]` | explicit sizes (idea from the mannydelrio repo): one MTP-4 decode step carries up to 16 seqs × (1 + 4 draft) = 80 tokens; without the full lattice the tail of a batch runs without graphs |
| `kv-cache-dtype` | fp8_e4m3 | software emulation on sm80; KV pool 8.14M tokens / 7.76× on the 80 GiB cards (5.28M / 5.04× on 64 GB) |
| `max-model-len` | 1,048,576 | YaRN ×4 over 262144 (in `hf-overrides`, plus `VLLM_ALLOW_LONG_MAX_MODEL_LEN=1`), `block-size: 1728`, `rope_theta 1e7` |
| `layer_types` override | 3× linear_attention + 1× qwen_sparse_attention ×12 | bridges the transformers rename (full_attention → indexed_attention) |
| `NCCL_P2P_DISABLE=1` + `disable-custom-all-reduce` | | P2P hangs on these cards |
| `gpu-memory-utilization` | **0.95** | 0.94 held from bring-up to 2026-11-01 (pool 5.16M/4.92× on MTP-4). 2026-11-02: 0.94→0.95, A/B'd with llm-assay `ab-deploy` (paired seed, no regressions; `runs/gmu095/`) → pool 5,163,367→**5,282,636 tokens, 5.04×** — first time past 5×. 131k battery: cold prefill 4179 tok/s, follow-up turn TTFT 2.10 s; needle 120k PASS. 2026-11-02 evening: dflash k5 raised to 0.95 too → pool **5,299,239 / 5.05×** (new rig record), N=8 code agg 870.5 (lane record), acceptance 62.3% / 4.11 |
| **kv-transfer-config (tiering)** | **ABSENT (removed)** | see §6 — the source of KV corruption |
| `block-size` / `prefix-match-unit` | 1728 / 16 | the hybrid page (Mamba state + attention KV) is 1728 tokens; prefix hits land on multiples of 16 tokens instead of the block — the g4bwy recipe (the default match floor is the block, 1728, which made every grown prompt re-prefill) |
| `prefix-cache-retention-interval` | 17280 | same recipe: a multiple of the block (10 × 1728); the default 0 keeps almost nothing of a finished prompt. The fork keeps one reachable state per interval ("sparse retention"); the decode-boundary patch keeps each turn's boundary state reachable under it (§4, item 11) |
| `mamba-cache-mode` | `align` | the Mamba/GDN state cache shares the KV block grid — the precondition for prefix caching on this hybrid |
| `async-scheduling` | `true` | the CPU-side scheduling of step N+1 overlaps GPU step N |
| `max-num-batched-tokens` | 8192 | **not a tuning knob on this fork**: every chunk end is floored to the block, so 8192 is really 6912 = 4 × 1728. A/B against 3456 (2026-11-28, baseline measured first): no gain — a follow-up turn costs 0.43 s + 0.19 ms/token in both arms, cold prefill −2% |
| `long-prefill-token-threshold` | 2048 | multi-user decode protection (2026-10-28): beside a running decode a long prefill is cut into chunks and the decode squeezes between them — 8 events during a 31 s prefill (stream frozen) → 74 (bursty but alive); the remaining >1 s stalls were then removed by the bounded prefill (§4, item 8). Ignored for a lone request (`TUNING-2026-10-27.md`) |

## 4. Fork patches for this checkpoint (required)

They live in [`patches/`](patches/) and are baked into the `/root/src/vllm-sm80`
tree (the launcher bind-mounts the fork files over the image):

1. **`mtp-weights-remap.diff`** — the checkpoint ships QSA KV scales
   (`mtp.layers.0.self_attn.{q,k,v}_scale`). AutoWeightsLoader runs them through
   `quant_config.get_cache_scale_mapper()`, which rewrites `X.k_scale` to
   `X.attn.k_scale` (the stock-attention layout) — QSAAttention has no `attn`
   child → crash "no module or parameter named 'attn'". Fix: k/v go to the
   owner's buffers (`_k_scale`/`_v_scale`), q_scale is dropped.
2. **`ple-fp8-staging.diff`** — PLE staging was hardcoded to BF16 rows
   (`head_dim*2` bytes). The fp8 table has `head_dim*1` = 160-byte rows → a
   320-vs-160 crash on the first warmup. Fix: buffer size derived from the table
   dtype; in forward — a view + elementwise fp8→bf16 dequant (a
   cudagraph-capturable kernel).
3. **`VLLM_PLE_SYNC=1`** (env in the launcher) — the fork's own code suspected a
   race ("to isolate whether the corruption is a staging race"): the async H2D
   copy of PLE rows from pinned memory against the start of forward. Moving the
   table to fp8 shifted the timings — the race opened up. Sync closes it.
4. **`qsa-topk-tiefix.diff`** (2026-10-24, port from
   [Morrowmake/vllm-cmp170hx](https://github.com/Morrowmake/vllm-cmp170hx/tree/ampere))
   — canonical top-k for the QSA indexer. The stock `persistent_topk` resolves
   exact score ties at the k-th boundary by atomic arrival order → **the set of
   readable context blocks depends on timing, not on scores** (reproduced on our
   GPUs: 8/8 rows changed their selection across 30 calls). The fix repairs only
   the disputed boundaries (ties → lower indices) and sorts each row ascending in
   the same kernel launch. Launcher knobs: `QSA_CANONICAL=1` / `QSA_SORTED=1` (on
   by default; rollback via `QSA_CANONICAL=0 QSA_SORTED=0 ./switch-to-awq.sh`
   without a rebuild). No speed regression (A/B: ON 113 vs OFF 106 tok/s median —
   sorted indices give better KV read locality). Details and tests:
   `patches/NOTES.md`, `patches/qsa-tiefix-gpu-test.py`.
5. **`qwen4-precision.diff` + `qwen4_precision.py`** (2026-10-24, port of the same
   Morrowmake precision switches) — **router logits FP32 enabled**: GateLinear
   tier 5 (cuBLAS bf16×bf16→fp32, works on sm80 too) gives better score separation
   and fewer exact ties at top-10 — routing closer to the reference. A/B:
   acceptance 50.4% vs 51.1% baseline (within boot noise), speed unchanged. The
   second switch (per-stream MTP norm) — **disabled**: acceptance dropped to
   48.4%; the draft is calibrated with the flat norm. Additionally:
   `VLLM_MOE_SKIP_PADDING=1` (padding rows never reach the experts) is already on
   by default in the fork — no port needed. Details: `patches/NOTES.md`.
6. **`pp-int8-hop.diff`** (2026-10-28, port of
   [g4bwy](https://github.com/g4bwy/qwen3.8-flash-next-cmp-170hx) patch 0006) —
   int8 PP pipeline handoff (`PP_INT8_HOP=1` in the launcher): cold 120K prefill
   **+15–21%**, decode unchanged, KV pool +13K (halved receive buffers). Gates:
   needle through the int8 path OK, greedy A/B 2/3 byte-identical.
7. **`mtp-draft-head-w4a16.diff`** (2026-10-28, port of
   [AlexBrandes/vllm](https://github.com/AlexBrandes/vllm) 14457f89) +
   `scripts/quantize_lm_head.py` — the MTP draft keeps its own W4A16 GPTQ-Marlin
   `lm_head` (int4 g128 sym, built from THIS checkpoint's `lm_head.weight`;
   artifact `draft-lm-head-w4a16-g128.safetensors` next to the model) instead of
   adopting the target's BF16 head: ~0.95 GiB less weight read per draft step.
   Acceptance unchanged; `MTP_DRAFT_HEAD=1`.
8. **`fn12-bounded-prefill.diff`** (2026-10-28, port of AlexBrandes/vllm 31208d20)
   — bounded prefill beside running decodes (`MIXED_PREFILL_CHUNK=864`): decode
   stalls >1 s during a concurrent 120K prefill went **37–38 → 0** (max gap
   1.19 s → 0.75 s) at +10% prefill TTFT. 512 and 1024 measured and rejected.
9. **`pp-head-missing.diff`** (2026-10-30, after
   [Morrowmake/vllm-cmp170hx](https://github.com/Morrowmake/vllm-cmp170hx) f2815b1
   / newer upstream) — non-last PP stages build `PPMissingLayer` instead of a full
   BF16 `lm_head`: −1.17 GiB of dead weight on each of PP0/PP1 (also: no dead-head
   warmup, faster checkpoint load). Note: the KV pool itself is set by the
   raw-byte minimum across ranks (a per-layer-normalized estimate of the pool gain
   was wrong — see TUNING); the pool gain came from the §3 repartition instead.
10. **`qwen4exp-dflash2-target.diff` +
    `configs/awq-1m-fp8-ssmbf16-dflash.yml`** (2026-10-31 port → 2026-11-01
    two fixes → k=7, then k=5+bf16 became **the production lane on 2026-11-02 evening**) — port of the
    inco.ai DFlash 2 drafter target-side via ElectroHobo's recipe.
    `Qwen4ExpModel` gains `EagleModelMixin` + aux-state capture (completed HC
    state entering layers 6/16/26/36/46, hc-mean — exactly what inco.ai
    trained the drafter on); the states ride IntermediateTensors across PP
    ranks; the config guard accepts `dflash`.

    **Fix 1 — pool collapse (2026-11-01).** The draft's SWA block (1728 tok ×
    4096 B/tok bf16 KV × 5 layers = 35.4 MB) quadrupled the pool's
    bytes-per-block on the drafter's rank: num_blocks 3492→939, pool 1.45× of
    1M. Fix: `VLLM_SWA_BLOCK_CAP=432` — the 5-layer draft group page becomes
    8,847,360 B == the GDN group page, pool block stays at the GDN level.
    k3: pool 5.24M / 5.00×; k7: 4.01M / 3.83×.

    **Fix 2 — prefix-cache regression (2026-11-01, found via a live pi
    session).** The draft SWA group made `partial_hash_hits_enabled` return
    False (SlidingWindowManager has no fine-grained lookup), dropping the
    whole engine to block-aligned prefix hits; block-aligned Mamba lookups
    cannot see the partial/checkpoint state hashes align-mode GDN exports, so
    every first resend of a prompt shape re-prefilled from scratch (11–12 s at
    45k context — agents pay it on every turn). Fix:
    `VLLM_SWA_NO_PREFIX_CACHE=1` — the drafter group opts out of prefix
    caching (its 2048-token window KV is recomputed on the resumed tail);
    fine-grained hits stay enabled for the target. Verified:
    `scripts/cache_probe.py` — identical resend 0.26–1.5 s, grown-head resend
    1.59 s (was 11.7 s), grown-tail resend 0.27 s; live pi session cacheRead
    growing to 123k tokens over 28 turns.

    **Lane config.** PRODUCTION: k=5 + `mamba-ssm-cache-dtype: bfloat16` at
    block 1728, chunk 6912 — the bf16 GDN slot (221 KB) lets 6 slots fit the
    1728 page (fp32 maxes at k3; k4 = 2.21 MB > the 1.77 MB page, assert), so
    the pool stays in the MTP-4 band. k7 variant: block 3456 (1+7 fp32
    slots), chunk 10368, schedule `[[1,2,7],[3,4,5],[5,16,3]]`, pool 4.01M.
    All lanes: `attention_backend: FLASH_ATTN` for the drafter (auto-picked
    FlashInfer drops the drafter rank to cudagraph NONE = 3× slower) and
    draft-only `kv_cache_dtype: auto` (FLASH_ATTN rejects fp8 KV on SM80; the
    target keeps fp8_e4m3).

    **Numbers (2026-11-01, sparkDash DecodeBench protocol replica —
    `scripts/sd_bench.py`; per-request medians, real tokens from usage).**

    | lane | solo code / prose / structured | N=8 code agg | pool |
    |---|---|---|---|
    | MTP-3 | 169 / 150 / 206 | 648 | 5.21M |
    | MTP-4 | 195 / 149 / 241 | 686 | 5.16M |
    | dflash k=3 † | 197 / 158 / 206 | 696 | 5.24M |
    | dflash k=7 † | 292–299 / 152–181 / 355–360 | 707–741 | 4.01M |
    | **dflash k=5 + bf16 mamba** † | **253–257 / 173 / 285** | **832** | **5.19M** |

    † dflash depth limit **removed 2026-11-02**: the drafter's RoPE table had
    only 262,144 rows while the speculator feeds real target positions to 1M —
    past the boundary the reads ran off the table (silent garbage angles,
    acceptance 0.01). One config line (drafter `max_position_embeddings`
    262144→1048576, rope untouched) restores **1.79 acc/draft at 512k and 1M**
    with every shallow number unchanged (see the boundary note below and
    `runs/dflash-1m/`).

    2026-11-02: production MTP-4 raised to `gpu-memory-utilization: 0.95`
    → pool **5.28M / 5.04×** (llm-assay A/B, no regressions; `runs/gmu095/`).

    k5+bf16 quality gates: needle 64k and 120k PASS (`scripts/needle_deep.py`),
    prefix cache at 95k = 0.41 s resend (95,584 / 95,600 tokens cached),
    decode flat at 128k depth (code 269 tok/s), acceptance 60.6% / 4.03 tok/step.
    2026-11-02 re-run after the rope-table fix: every gate reproduced
    (solo 255/173/284, acceptance 60.3/4.01, code @128k 268) and depth now
    flat through 1M — code 300 @512k, prose 163.6 @128k → 157.1 @512k,
    needle 1M again 18/18.

    Full-depth gate (`scripts/needle_1m.py`, 2026-11-01): one 1,010,326-token
    record wall, six needles at 5/20/40/60/80/95 % depth, each asked 3× with
    different phrasings — **18/18 PASS**, exact codes, no cross-needle leaks
    (negative control on an absent station came back invented, not leaked).
    Cold prefill 1.01M = 235.6 s = 4,287 tok/s; every resend rode the prefix
    cache at 1M scale — 1,007,424 / 1,010,360 tokens cached, TTFT 4.3–4.5 s
    (~52× vs cold). This is also the SWA cache fix proven at full depth.

    **Boundary caveat (NOTES §19–20) — RESOLVED 2026-11-02**: the drafter
    shipped `max_position_embeddings: 262144, rope_type: default`, so its
    cos/sin table had exactly 262,144 rows while the speculator feeds real
    target positions up to 1M — past the boundary both draft queries and the
    injected target-state keys read **past the end of the table** (Triton
    garbage angles, silently: acc 0.01, decode pinned at ~47 tok/s,
    identical at 512k and 1M). The first diagnosis ("no rope_scaling /
    yarn mismatch") was wrong in the mechanism but right in the location.
    Fix: drafter config.json `max_position_embeddings: 262144 → 1048576`
    with `rope_parameters` **untouched** — RoPE attention depends only on
    relative position, so angles below 262,144 are bit-identical (all
    shallow gates unchanged) and the ×4 table costs no pool (5,185,037 vs
    5,182,071). Do **not** copy the target's yarn block into the drafter:
    yarn blends frequencies at all positions and would break the working
    ≤256k range too (the drafter was trained on plain theta-1e4 rope).
    Post-fix battery (`runs/dflash-1m/battery-20261102.txt`): acc/draft
    1.62 @250k control / **1.79 @512k / 1.79 @1M**, decode 121 / 131.8 /
    **141.7 tok/s** (MTP-4 prod: 134 @1M); code @128k 268 / @512k 300;
    needle 120k PASS; needle 1M 18/18 PASS; battery acceptance 60.3% /
    4.01 (gate 60.6 / 4.03); sparkDash solo 255 / 173 / 284. Production
    stayed on MTP-4 through this fix — switching lanes is a separate
    decision. The MTP head needs none of this: it shares the target's rope
    and was always flat to 1M (1.63 acc/draft, 134 tok/s).

    Under load (N=16/32) all lanes sit in one ~2.8–3.4k chars/s band —
    speculation gains die with batch; the lanes differ at light load, where
    k7 dominates (+50–75 % over MTP solo). Decode at depth is flat 32k→128k
    (code 288–294 tok/s on k7). Prefill exact (prompt_tokens-based): 3.66k
    @13k, 4.35–4.41k @54–110k — parity with MTP. Needle 64k PASS.

    Production state as of 2026-11-02: fork `q38fn/stack-local` @ `3c367a58e5`
    (content = branch `dflash2-pool` @ `9eadcf0a8f`; increment diff of that day
    in `patches/dflash2-pool-increment.diff`, superseded by
    `patches/fork-increment-20261128.diff`), kit `main` @ `f248264`. Both
    lanes boot-tested from this tree. The current production state is below
    item 11.
    Rollback ladder: MTP-4 = the plain default since 2026-11-02 night
    (`./run-qwen38fn.sh`; dflash held prod for one evening, tag
    `prod-dflash-k5-20261102`); dflash k5 = `SPEC_MODE=dflash` (full-1M +
    k-schedule); k3 = block 1728/chunk 6912/k3 (kit history 0a95834).
    Drafter: `incoai/Qwen3.8-Flash-Next-DFlash2` (Apache-2.0, 1.1 GB) at
    `/home/models/qwen38-dflash2-drafter`. Tag: `prod-dflash-k7-20261101`.
11. **`decode-boundary-states.diff`** (2026-11-28, own patch; the idea of
    upstream #67053 done CPU-only) — **the next turn of a conversation resumes
    on the newest 1728-token block boundary the reply closed**, instead of the
    prompt tail. Before, turn N+1 re-prefilled the whole previous reply (the
    fork published a reusable Mamba state only at the prompt tail). Two small
    changes in files the launcher already mounts: `KVCacheCoordinator` marks
    each boundary the decode closes as reachable (sparse retention kept
    dropping that state), and the attention groups key the hash unit right
    above it so the MTP drop of one unit lands on the boundary. Same prompts,
    before → after: reply 3.5k tokens re-prefills 3,447 → 178, reply 5.3k
    2,300 → 50; turn-2 TTFT 1.18 → 0.56 s and 1.02 → 0.54 s. Replies shorter
    than one block past the prompt tail are unchanged.
    Quality: paired against a full prefill of the identical tokens on the same
    server (4 runs, 24 conversations, 144 codes) — 0 hallucinated and 0 missing
    in both; exact sentence quotations and summary overlap sit inside the
    stack's own cold-vs-cold band; decode 120.7 vs 123.0 / 117.2 tok/s, MTP
    tokens per step 2.39 vs 2.44 / 2.32; needles 1M 18/18.
    Needs the client to send the reply back verbatim (reasoning_content and
    tool_calls as returned): English, code and tool calls re-tokenize to the
    same ids; Russian prose sometimes does not, and then the turn falls back
    to the prompt tail as before. Lives on fork branch
    `decode-boundary-states` @ `7ef71fbc98` (local to CT 101, on top of
    `dflash2-pool` f010ce5415). Rollback: `cd /root/src/vllm-sm80 && git
    checkout dflash2-pool && cd /root/qwen38fn && ./run-qwen38fn.sh`.
    Stand tests: `patches/decode-boundary-states-run-tests.sh`,
    `runs/decode-boundary-states-20261128.txt`.

### The rest of the fork increment (2026-11-03 … 11-27, all in production)

These came after the dflash lane and before item 11. Each is a separate diff in
[`patches/`](patches/) with a record in [`runs/`](runs/). Together with items
1–11 they are the whole difference from the pinned upstream base, also published
as one diff: **`patches/fork-increment-20261128.diff`** (base `7d0b4e57` →
`7ef71fbc98`, 48 files, +4,209/−259). Proven on 2026-11-28: it applies to a
pristine export of the base and reproduces the 48 production files byte for
byte.

| Date | Patch | What it does |
|---|---|---|
| 11-03 | `prefix-replay-depth.diff` | port of the upstream vllm#52244 mechanics. The first replay of a just-cached prompt hit only 50–92% of its depth (hard 5,184-token ceiling on long prompts) and the cache was always one send late. After: 100% depth on the first replay at every probe size; pool / acceptance / decode gates unchanged |
| 11-03 | `prefix-replay-cow-fix.diff` | **engine crash #1**: the producer-side copy-on-write assert of that patch killed the engine under replay traffic — once in ~6 h (18:22 UTC; the restart policy brought the container back, the prefix cache was lost). Fixed defensively: both identities are checked before any mutation, an unproven hash is retracted — never fatal |
| 11-04 | `hash-promote-fix.diff` | **engine crash #2**, an independent path: hash promotion in `cache_full_blocks` rejected blocks published at an aligned boundary — once in ~20 h (14:58 UTC). Promotion is now three tolerant cases (no-op / promote / warn-and-re-register). Both crashes were reproduced deterministically on the pre-fix tree and the assert family was audited: no engine-killers left (`runs/repro-cow-promote-20261104.txt`) |
| 11-06 | `gdn-prefill-fusion-66064.diff` | subset port of vllm#66064: the eager GDN prefill state gather/scatter replaced by the shared Triton kernels. True-miss TTFT at 2k tokens −3…−5%, parity at 8k/32k — the PR's per-layer 1.16–1.5× does not transfer end-to-end (MoE dominates). Kept: no regression at any length, decode untouched |
| 11-06 | `partial-cow-vacated-slot.diff` | an empty producer slot with an intact marker means the drafter relocated the block, so the publication is **kept** (≈ 40 valid landing states per day were retracted before) |
| 11-06 | `parser-hardening.diff` | tool-parser hardening (inordic's patches 24–26 on our engine parser): a bare `<function=` stays text, calls to tools that were not offered are dropped (`validate_tool_names`), code-fence suppression with streaming backtick tracking. Unit battery 7/7 (4 phantom calls before) |
| 11-11 | `ngram-60615-port.diff` + the prod yml | vllm#60615: n-gram lookup before the MTP draft (§3). Echo +24.7%, file-edit +1.9% (noise), code −3.2%, RU −2.7%; neutral on 222 turns of live agent traffic. Prod default since then |
| 11-12 | `hermes-67164-port.diff` | vllm#67164: hermes-style JSON tool bodies in `<tool_call>` are recovered as call arguments. Before, the call was swallowed and the agent saw an empty turn — the user's past "pi just stops" sessions. Battery 12/12, probe 7/7 |
| 11-13 | `notools-67427-port.diff` | vllm#67427: a request that declares no tools skips the tool parser, so tool-looking markup stays content instead of being consumed and dropped (`content: null`). Serving-path probe 5/5 |

Measured and **not** taken: vllm#64636 skinny GEMM (cuBLASLt wins our shapes at
every M we run), vllm#65470 QSA compact grid (in noise on our 864-token chunks),
port-gdn-61952 breakable GDN CUDA graphs (solo decode −6…−11%, reverted same day).
Upstream sweep records: `runs/upstream-sweep-*.txt`.

**Production state (2026-11-29).** CT 101's `/root/src/vllm-jump/develop` =
`jump/develop` @ `80e6dc034e` (upstream `main@70b67cf805` + 11 feature
branches, tree `56c576133624`). The launcher
[`scripts/run-qwen38fn-jump.sh`](scripts/run-qwen38fn-jump.sh) binds the 19
changed `vllm/` files over the image `vllm-jump-test:70b67cf8` (the nightly
of that commit plus the tests' own imports; no other version differs).
Nothing is rebuilt. The branch exists in CT 101's fork repo and in the
workstation mirror; its content on GitHub is `patches/jump-increment-20261129.diff`.
Switch and rollback: `scripts/switch-stack.sh jump|old` (≈ 3.5–4 min; it
falls back to the other stack if the asked-for one does not serve). The prod
tags of this repo (`prod-<lane>-<date>`) mark what served when; this state is
`prod-mtp4-ngram-jump-20261129`. The prod of 2026-11-28 (the rollback stack,
`decode-boundary-states` on the pinned base) has no tag of its own; its
content is `patches/fork-increment-20261128.diff` +
`patches/decode-boundary-states.diff`.

**Production state (2026-11-28, until 2026-11-29).** Fork branch `decode-boundary-states` @
`7ef71fbc98` in CT 101's `/root/src/vllm-sm80` = `dflash2-pool` @ `f010ce5415`
(pinned upstream `7d0b4e57` + 31 commits) + item 11. The launcher
(`scripts/run-qwen38fn.sh`, byte-identical to the rig's) bind-mounts the fork
files over the pinned nightly image — nothing is rebuilt. The branch itself is
local to CT 101; its content on GitHub is `patches/fork-increment-20261128.diff`.
Rollback ladders: item 11 off — `cd /root/src/vllm-sm80 && git checkout
dflash2-pool && cd /root/qwen38fn && ./run-qwen38fn.sh` (≈ 4 min); n-gram off —
`CONFIG=$PWD/configs/awq-1m-fp8-ssmbf16-mtp4.yml ./run-qwen38fn.sh`; the dflash
lane — `SPEC_MODE=dflash`.

### The new base: the fork re-ported onto main (2026-11-28/29, in production since 2026-11-29)

Prepared without a GPU on 11-28, tried on the rig and put into production
on 11-29. Records: the prep in
[`runs/base-jump-prep-20261128.txt`](runs/base-jump-prep-20261128.txt), the
first run in [`runs/base-jump-trial-20261129.txt`](runs/base-jump-trial-20261129.txt),
the second look and the switch in
[`runs/base-jump-switch-20261129.txt`](runs/base-jump-switch-20261129.txt).

**Why.** The pinned base is seven weeks and three minor versions old (3,317
commits to the newest wave), and nothing from upstream can be cherry-picked
onto it one by one: every sweep ends in "the jump is the only path". The
dry-run of 11-27 ([`runs/rebase-dryrun-rc0-20261127.txt`](runs/rebase-dryrun-rc0-20261127.txt))
counted the conflicts; this is the work itself. Target `main@70b67cf805`, the
commit of the newest nightly image, with the decode-resume fix `#70068` that
`v0.34.1rc0` lacks. The cutover goes to the `v0.34.1` tag once it exists.

**Where.** In the fork repo on CT 101 (`/root/src/vllm-sm80`; the production
checkout is not touched), one branch per feature, merged `--no-ff`:
`jump/base` is upstream, `jump/develop` is base + 11 branches (33 files,
+3,609/−103), `jump/feat/*` are block-pool-promotion-guard, parser-hardening,
hermes-json, router-fp32, w4a16-draft-head, pp-int8-hop, qsa-tiefix,
fn12-prefill, ngram-mtp, no-tools and stand-tests. Every branch has its tests
and passes ruff. `jump/develop` is checked out in a second worktree,
`/root/src/vllm-jump/develop`.

**What is carried.** N-gram lookup in front of MTP on upstream's
`SpeculatorConfig` architecture; int8 PP handoff; W4A16 draft head; FP32
router logits and the draft's QSA KV-scale mapping; the QSA top-k tie fix;
FN12 bounded prefill; the parser hardening and hermes JSON bodies; the
tools-less guard; the block-pool promotion guard (the assert behind the
2026-11-04 crash is still upstream). Not carried, upstream has it: sm80 fp8
KV, PLE under PP, prefill checkpoints, GDN fusion, PLE staging
(`engram-config: {disk_offload: true}` instead), and the fork's
decode-boundary-states: upstream's `#67053` + `#70068` do the same, pinned
by tests in the rig's geometry.

**Tests.** In the nightly image as a CPU platform, offline, on the
workstation and on CT 101 alike; Triton kernels through the interpreter on
CPU tensors. Comparing failing test ids with the stock tree: zero new
failures on any of the 8 suites (passed: parser 7794 → 7827, core-cache
733 → 745, sched 376, spec 191 → 204, qwen4_exp 93 → 135, config equal; plus
106 fork tests and 36 interpreter tests). The production config builds on
the new base (`scripts/jump-config-check.py`): one key is gone
(`mamba-cache-mode`), everything else is accepted, and the speculator comes
out as `NgramMTPSpeculatorConfig`.

**Two things that changed on the way.** The tools-less guard contradicts 175
upstream tests (a request with no tools still parses tool markup;
`vllm#67427` is open), so it is a switch, `VLLM_PARSER_SKIP_WITHOUT_TOOLS`, off
by default and on in the new launcher. The int8 PP handoff had been missed by
the dry-run (it lives in the DFlash commit); the audit here went by the
launcher's knobs instead.

**The GPU half (11-29, [`runs/base-jump-trial-20261129.txt`](runs/base-jump-trial-20261129.txt)).**
One unattended run of `scripts/jump-trial.sh`, 58 minutes: baseline arm on
the running stack → stop, boot `jump/develop` with
[`scripts/run-qwen38fn-jump.sh`](scripts/run-qwen38fn-jump.sh) and
[`configs/jump-1m-fp8-ssmbf16-mtp4-ngram.yml`](configs/jump-1m-fp8-ssmbf16-mtp4-ngram.yml)
(the production config minus `mamba-cache-mode`, plus the disk-offload
switch) → the same arm → back to `run-qwen38fn.sh` until it serves. The new
base came up in 6 minutes (a first boot: the image's Triton compiles into
`runs/triton-cache`), with every switch of the port in its log, 0 Traceback,
the same block-1728 KV groups and a pool 0.5 % smaller. Against production:
**prefill 2.4–3.4× faster** (turn TTFT −46…−58 % at every rung of the ladder;
a cold 200k prefill 39.6 → 11.8 s; the 1M wall 199.6 → 67.9 s; parallel
turns twice as fast), decode solo +1…+19 %, decode at N=4–6 within noise
(two of five numbers 5–9 % lower, one run each). Quality gates equal:
needles 18/18 with the same codes; the recall gate has one total miss in 12
questions on each stack (the new one on the cold turn; 35/36 codes on the
resumed turn); the logprob gate sits inside production's own resend noise;
greedy ×2 is byte-identical (true; production: false).

**The second look and the switch (11-29, [`runs/base-jump-switch-20261129.txt`](runs/base-jump-switch-20261129.txt)).**
Before switching, the same deep check on both stacks (`scripts/jump-deepcheck.py`:
tool calls plain, streamed, required and at temperature 0; the tools-less
guard; `/v1/messages`; the n-gram copy test; speculation at 64k / 256k / 1M
with CPU and GPU sampling; the cache turnaround; then the kit's resume,
stress, decode and re-tokenization probes) and teacher-forced logprobs by
band (`scripts/deep_logprob.py`: 673k tokens of code, 68k of prose, 16k of
Russian, each stack run twice for its own noise). The port's math and the
tool parser were diffed against the fork function by function and output by
output: identical. Prod → new stays inside each stack's own run-to-run band
on every count. Three things that looked wrong were not: empty answers come
from the model calling a tool the request did not offer (dropped by the
fork's rule on both stacks), the "Rome instead of Paris" difference sits at
positions whose outcome depends on the particular computation of the prefix
(shown with six cold recomputations per stack), and the cold PLE after the
last switch was a race in the autowarm watcher (fixed, with an offline unit
test). Switched at 10:43:47Z. Where the prefill speed-up comes from: during a
long prefill the old stack's GPUs sit at 26–72 % busy while a worker burns
160 % CPU; the new base keeps two of three at 97–100 %.

**When the tag comes:** rebase `jump/develop` onto it, run
`scripts/jump-test-suites.sh` again, the trial and the deep check again, then
`scripts/switch-stack.sh jump`.

## 5. Running and operations

```bash
# on CT 101, from /root/qwen38fn
cd /root/qwen38fn && ./run-qwen38fn-jump.sh        # start the new base (prod since 2026-11-29)
cd /root/qwen38fn && ./switch-stack.sh old|jump    # stop, start the other stack, wait for 200; falls back if it does not serve
cd /root/qwen38fn && IMAGE=vllm-sm80:q38fn FORK=/root/src/vllm-sm80 ./run-qwen38fn.sh   # the old stack by hand (prod until 2026-11-29)
./switch-to-awq.sh    # model switch: rm container, clean /dev/shm + kv-disk, start, restart-policy
./clean-kv.sh         # the KV-corruption remedy (before tiering was disabled): wipe kv-disk + restart
docker logs qwen-intel 2>&1 | grep -cE "partial-cow|hash-promote|Traceback"   # health of the prefix-cache code: must stay 0
python3 /root/qwen38fn/tools/ple_resident.py                                  # PLE residency: 100 % expected (read-only)
```

- Docker RestartPolicy — **unless-stopped** (otherwise the server did not come
  back after a host power-off — the main cause of "it died after a reboot").
- The launcher cleans `/dev/shm/vllm_offload_*.mmap` and psm_* left over from a
  previous kill — an unremoved 8 GB mmap blocks CPU-tier allocation.
- **PLE autowarm** (2026-11-28) — `ple-autowarm.service` in CT 101 (enabled;
  unit and script: `scripts/ple-autowarm.service`, `scripts/ple-autowarm.sh`).
  It watches the container and after every server start — a manual relaunch or
  a reboot — waits for `/v1/models` and runs
  `ple_resident.py --drop-weights --warm`: drops the weight shards from the page
  cache (`posix_fadvise(DONTNEED)` — they are read once into VRAM and never
  again), then reads the 47.7 GiB fp8 PLE table in (≈ 35 s). It re-checks every
  15 min and re-warms below 98 %. Without it a reboot leaves the table cold
  (§6, item 7). Log: `/root/qwen38fn/runs/ple-autowarm.log`. The path through a
  real CT reboot has not been observed yet — after the next one, check the log.
- **Health of the prefix-cache code.** `[partial-cow]` and `[hash-promote]` in
  the log mark the two paths that were engine crashes on 2026-11-03/04. Today
  they degrade — the cache entry is dropped and the request prefills more — so
  the count in the block above is the early warning: 0 is normal; anything
  else means the cache code is being pushed into its emergency paths.
  Since 2026-11-28 this is recorded automatically: `tripwire-log.timer`
  (enabled; `scripts/tripwire-log.{sh,service,timer}`) runs once an hour and
  appends one line to `/root/qwen38fn/runs/tripwire.log` — per-interval and
  total counts, container uptime and restarts, PLE residency, `OK` or `ALERT`.
  The matching lines of an `ALERT` go to `runs/tripwire-alerts.log` (`docker
  logs` dies with the container), and the oneshot unit stays failed until the
  next clean hour (`systemctl --failed`). Quick read: `grep -c ALERT
  /root/qwen38fn/runs/tripwire.log` must be 0. Counter unit test:
  `scripts/tripwire-log-test.sh` (synthetic log, no rig).
- **A/B on the live server.** Measure the unchanged server first, then change
  one thing and repeat: `scripts/ab_run.sh <tag> <yml>` (one arm ≈ 20 min:
  follow-up ladder, concurrency, cold prefill, contention, logprob gate,
  `std_battery`, `sd_bench`, needle 1M), `scripts/ab_compare.py` prints both
  arms. Boot-to-boot noise is a few percent on TTFT. Prefill is not run-to-run
  deterministic, so quality gates pair runs within one boot on identical tokens
  (`scripts/ab_recall.py`: normal request vs `cache_salt` full prefill vs a
  second salted run) and are judged as bands. Details: `scripts/README.md`.
- Endpoint: `http://<ct-ip>:8080/v1`, the model is served as `qwen3.8`. Clients:
  the pi agent (`~/.pi/agent`) and Hermes Agent (CT 102, `reasoning_effort:
  medium` in its `config.yaml`; only xhigh/medium/low are allowed — the template
  rejects anything else).

## 6. Pitfalls we stepped on (and their fixes)

1. **Swap in LXC**: the CT's swap was pegged at 100% (4 GB) — KV/tmpfs spilled to
   disk, latency died. Fix: `pct set 101 --swap 0` + `vm.swappiness=10` on the
   host + `swapoff -a && swapon -a` to drain it. Inference does not need swap.
2. **"Word salad" — multilingual token soup** (`sm exit asset 资产...`):
   - NOT the model, NOT the template, NOT reasoning_effort. Different suspects as
     the investigation went: at first it looked like effort=medium (a masking
     effect: different effort → different prefix hashes → different blocks in the
     tier), then like the PLE race (a real one, closed with sync).
   - **Final root cause: KV offload tiering** (OffloadingConnector: 8 GB CPU + NVMe
     fs tier) — the fork's code returned corrupted blocks for multi-chunk cached
     prefixes. Proven by ablation: the same prompt — 5/5 garbage with tiering,
     6/6 clean without, then 0/32 garbage in an 8-thread battery without tiering.
   - Tiering **removed from the config** (the block text is preserved in
     `patches/NOTES.md`). The GPU prefix cache stays; decode speed unchanged
     (45.0 vs 44.9 tok/s per request). Lost: the warm prefix cache surviving a
     restart. To bring it back — only by fixing the candidates listed in
     `patches/NOTES.md` (lookup/eviction race in fs/manager.py, chunk offsets in
     submit_store, draft-group exclusion in spec.py).
3. **The MTP draft wouldn't load** on the new checkpoint — patch #1 (§4).
4. **PLE in fp8** didn't fit the staging path — patch #2 (§4).
5. **Wipe the kv-disk when switching models**: the fs tier is addressed by tokens,
   but the values come from the old weights (tiering is off now, but keep the rule
   for the future).
6. **OOM stress does not crash the server**: 8×249K and 5×947K tokens (pool
   oversubscription) — everything queues, oom_kill=0; script `scripts/oomtest.py`.
   But exactly this churn pushed the tier into eviction and triggered item 2.
7. **The PLE table is cold after every reboot** (found 2026-11-28): two hours
   after a boot only 28% of it was in the page cache, so early turns waited on
   NVMe for every PLE row. A plain `cat` of the table plateaus at 57% — model
   loading leaves 24–39 GiB of weight shards on the active file LRU, and they
   outlive the boot. Fix: `ple_resident.py --drop-weights --warm` → 100% in
   ≈ 35 s; now automatic (§5). Check residency before judging speed after a
   restart.
8. **A "decode regression" that was not one** (2026-11-14): a battery counted
   SSE chunks as tokens, and the Russian detokenizer coalesces 2.3–3.8 tokens
   per chunk — solo decode "fell" to 47 tok/s while usage-based counts were
   healthy. Only `usage`-based token counts are valid here
   (`runs/decode-slowdown-20261114.txt`).
9. **Prefill is not run-to-run deterministic** on this stack: an identical
   resend moves prompt logprobs by 0.18 on average. Byte-identity of free text
   is not a usable quality gate; use exact recall counts, quotation counts and
   overlap bands, paired within one boot. And check `cached_tokens` in `usage`
   before trusting a cache gate — the first one on 2026-11-28 ran cold in both
   arms, because turn 2 was rendered with another system block.
10. **`max-num-batched-tokens` is a dead knob** on this fork: chunk ends are
    floored to the 1728 block (8192 is really 6912). 3456 vs 8192 measured
    equal (2026-11-28).
11. **Every turn re-prefilled the whole previous reply** until 2026-11-28: the
    fork published a reusable Mamba state only at the prompt tail. Fixed by
    item 11 of §4; what remains is the reply's last partial block (< 1728
    tokens per turn).
12. **CT 101 ran at its memory ceiling** (measured 2026-11-29,
    [`runs/ct101-memory-20261129.txt`](runs/ct101-memory-20261129.txt)): with
    a 64 GiB limit it held 63.6 GiB — anon ≈ 12.4 GiB (vLLM host processes) +
    the 47.7 GiB PLE page cache + kernel ≈ 1.5 GiB — so the kernel kept
    recycling the page cache at the watermark (1.2 TiB reclaimed in 33 h; PLE
    dipped to 96 % and autowarm re-read the table). No OOM risk (`max` and
    `oom_kill` were 0 — the cache is reclaimable), only slower prefill. Fix:
    the limit raised to 72 GiB on the live container — ~8 GiB of headroom for
    the cache. Rule: anything new that lives in RAM inside CT 101 beyond that
    headroom evicts PLE pages first; check PLE residency (`tripwire.log`,
    `ple_resident.py`) before judging speed.

## 7. Measurements

Bring-up era (2026-10-24…26, AWQ-g32 vs Intel AutoRound W4A16):

| Test | Intel W4A16 | AWQ-g32 |
|---|---|---|
| Single stream (TG) | 115–121 tok/s | 117–129 tok/s |
| 16 concurrent, per request | 45.4 | 44.9–45.0 |
| 16 concurrent, aggregate | 561 | 514–604 (generation-length noise) |
| Cold prefill @ 79K tokens | 7,436 tok/s | 7,880–7,920 tok/s |
| Echo (text copying) | 138.2 tok/s | 148.4 tok/s |
| GPU KV pool | 4.45M | 4.57M tokens |
| Checkpoint on disk | 169 GB | 133 GB (PLE 51 GB fp8) |

Current state after the 2026-10-27…30 tuning series (prefix-cache knobs, LPT 2048,
int8 hop, W4A16 draft head, mtp-fp8 draft, FN12 bounded prefill, PPMissingLayer
head fix, PP repartition — every step with A/B data in
[`TUNING-2026-10-27.md`](TUNING-2026-10-27.md)):

| Test | bring-up era | current (2026-10-30) |
|---|---|---|
| Single stream, battery mean (4×2, temp 0) | 117–129 | **132** (105–151; 150-ceiling above every prior cell) |
| 6 concurrent, aggregate | — | **375 / 402 tok/s** (402 = best ever recorded) |
| Cold prefill 120K | ~3.7k tok/s | 3.7–4.5k tok/s (int8 hop +15–21%) |
| GPU KV pool | 4.57M / 4.36× | **5,214,494 / 4.97×** |
| MTP acceptance | 2.35–2.6 tok/step | 2.35–2.75 tok/step |

Production lane (2026-11-01 final, DFlash 2 k=5 + bf16 mamba state — sparkDash
DecodeBench protocol, `scripts/sd_bench.py`; cache from `scripts/cache_probe.py`):

| Test | MTP-4 lane | DFlash 2 k=7 | **DFlash 2 k=5+bf16 (prod)** |
|---|---|---|---|
| Solo code / prose / structured (tok/s) | 195 / 149 / 241 | 292–299 / 152–181 / 355–360 | **253–257 / 173 / 285** |
| N=2/4 code, per-request | 159 / 138 | 245 / 228 | 213 / 175 |
| N=8 code / structured aggregate | 686 / 1119 | 741 / 976 | **832 / 1268** |
| Solo battery (py/rust/edit/sql) | 151 / 179* / 170* / 281* | 160 / 199 / 223 / 371 | 157 / 189 / 205 / 358 |
| Prefix-cache resend, 45k / 95k | 0.26–0.89 s / — | 0.26–1.50 s / — | 0.9 s / **0.41 s** |
| Decode at 32k / 128k depth, code | — | 294 / 288 (flat) | — / 269 (flat) |
| Needle | 64k PASS | 64k PASS | **64k + 120k PASS** |
| Cold prefill (exact, prompt_tokens) | — | 3.66k @13k, 4.35–4.41k @54–110k | same class |
| GPU KV pool | 5.28M / 5.04× (0.95) | 4.01M / 3.83× | **5.30M / 5.05×** (0.95, 11-02 evening) |

(*MTP-4 battery single-run, others 2-round medians.)

2026-11-02 evening, prod switch back to dflash k5 @ 0.95 (pool 5,299,239 /
5.05×): gates on the booted prod — solo 255.5 / 171.2 / 285.6 (band),
**N=8 code agg 870.5 (lane record**, 0.94 gave 795–832), battery acceptance
**62.3% / 4.11** (best on the lane), needle 120k PASS 31.5 s, cold prefill
32k unchanged 2.6k. Full-day evidence: `runs/dflash-1m/`.

Live pi-agent session same-day A/B (pi counts output tokens over full turn
time, prefill included): MTP stretch median ~88 out tok/s (~130 with
reasoning), k7+fix stretch ~100 (~170, peaks 186/293).

Production on 2026-11-28 (80 GiB cards, MTP-4 + n-gram; base arm of the
decode-boundary A/B, measured on the unchanged server before the restart —
`runs/mnbt-ab/compare.txt`, `runs/decode-boundary/compare-base-vs-patched.txt`):

| Test | value |
|---|---|
| Cold prefill, new tokens / TTFT | 4.6–4.7k tok/s @ 8k, 5.2k @ 32k–256k (256k in 85 s; 1.01M in ≈ 200 s) |
| Follow-up turn on a cached prefix | resend 0.43 s; then ≈ 0.19 ms per new token (fit 0.60 s + 0.19 ms/token over 2.4k–27k new tokens: 27k in 5.9 s, ≈ 4.1–4.6k tok/s on the new part) |
| Solo decode, sparkDash protocol (`scripts/sd_bench.py`) | code ≈ 190–200 / prose ≈ 165 / structured ≈ 250 tok/s |
| 4 concurrent, code, aggregate | 450–500 tok/s |
| `std_battery` N=6 aggregate | 590–630 tok/s (a lone reading of 500 = the acceptance lottery) |
| 4 / 8 parallel agent turns | prefill ≈ 4.6–4.8k tok/s aggregate, last TTFT 6.5 s / 12.5 s |
| Decode beside a 200k cold prefill | no stall over 1 s (max gap 0.63–0.84 s) |
| Needle 1M (`scripts/needle_1m.py`) | 18/18 |
| GPU KV pool | 8,141,786 tokens / 7.76× (44.38 GiB) |
| Turn 2 of a conversation (§4, item 11) | re-prefill 3,447 → 178 tokens for a 3.5k-token reply, 2,300 → 50 for 5.3k; TTFT 1.18 → 0.56 s and 1.02 → 0.54 s |

Measured on 2026-11-28 and not worth a restart: `max-num-batched-tokens` 3456
vs 8192 (turn TTFT −0.6…−3.5% = boot noise, cold prefill −2%).

Production on 2026-11-29, the new base (80 GiB cards, MTP-4 + n-gram on
`main@70b67cf805`; arm `prod-jump-20261129T124815Z` measured on the serving
server an hour after the switch, PLE 100 % throughout; the old-base column is
that morning's baseline arm on the same kit, `trial-base-20261129T075944Z`;
[`runs/perf-20261129.txt`](runs/perf-20261129.txt)):

| Test | old base (prod until 2026-11-29) | new base (prod since) |
|---|---|---|
| Cold prefill, new tokens / TTFT | 4.6k tok/s @ 13.7k (2.98 s), 5.2k @ 55k–445k (10.7 s @ 55k, 39.6 s @ 209k, 84.7 s @ 445k); 1.01M in ≈ 200 s | **10.7k tok/s @ 13.7k** (1.27 s), **16–17.7k @ 55k–445k** (3.47 s / 11.8 s / 25.5 s); 1.01M in **68.5 s** |
| Follow-up turn on a cached prefix | resend 0.41 s; ≈ 0.19 ms per new token (fit 0.56 s + 0.193 ms/token): 8k new tokens in 2.90 s, 27k in 5.84 s | resend **0.22 s**; ≈ **0.08 ms** per new token (fit 0.54 s + 0.081 ms/token): 8k in **1.48 s**, 27k in **2.50 s** (−45…−57 % at every rung) |
| Solo decode, sparkDash protocol (`scripts/sd_bench.py`) | code 189 / prose 162 / structured 253 tok/s | **222 / 166 / 255** (222–226 / 166–183 / 255–257 over six arms) |
| 4 concurrent, aggregate | code 446 (446–526) / prose 362 / structured 555 tok/s | code 411 (404–485) / prose 565 (371–565) / structured 542 (542–867) |
| `std_battery` solo py / rust / edit / sql | 159 / 189 / 191 / 293 | 166 / 193 / 200 / 314 |
| `std_battery` N=6 aggregate | 593 tok/s (588–605), acceptance 62 % | 566 tok/s (565–758), acceptance 65–68 % |
| 4 / 8 parallel agent turns, all served | 6.5 s / 12.3 s; 4.6k / 4.9k tok/s aggregate | **2.8 s / 4.8 s**; **8.2k / 9.7k tok/s** |
| Decode beside a 200k cold prefill | no stall over 1 s (max gap 0.65 s); the 500 tokens took 50.0 s; the prefill's TTFT 47.4 s | no stall over 1 s (max gap 0.30 s); 25.9 s; 23.2 s |
| Needle 1M (`scripts/needle_1m.py`) | 18/18 | 18/18 (follow-ups on the cache 2.5–2.6 s, was 4.3 s) |
| 6-turn conversation, 59k first message | turn 1 11.6 s; turns 2–6 0.75–1.13 s; turn 2 re-prefills 3,532 tokens | turn 1 **3.68 s**; turns 2–6 **0.50–0.59 s**; turn 2 re-prefills 1,324 tokens |
| Recall-your-own-reply gate, 6 conversations (turn 2 asked twice: resumed on the cache, and cold = a full re-read) | pass: resumed 24/30 codes, cold 30/30, 0 hallucinated — one report carried no codes in the asked format, and one resumed turn came back with none | pass: 36/36 and 36/36, 0 hallucinated, every turn 2 on a block boundary (the same stack's morning run: 35/36 resumed, 30/36 cold) |
| Greedy ×2 byte-identical | false | **true** |
| GPU KV pool | 8,141,786 tokens / 7.76× | 8,499,071 tokens / 8.11× |

The recall row is a quality gate, not a gain. Each run writes new reports,
and its single whole-conversation miss (the model lists no codes at all)
lands on a different side each time: old base 07:59Z — the resumed turn;
new base 08:34Z — the cold turn; new base 12:48Z — none. One run per point
cannot compare miss rates; what the gate shows is that the resumed turn,
which re-prefills only the tail, loses nothing against the full re-read —
on both bases.

Solo decode is stable; concurrent decode swings with the acceptance lottery
on both bases (code at 4: 404–526 across both) — read a single concurrent
number as ±15 %.

Benchmark scripts: `scripts/verify16.sh` (parallel load + GPU utilization),
`scripts/prefill.py` (PP/TG), `scripts/oomtest.py` (memory stress).
All `scripts/*.py` probes take the endpoint key from the `QWEN38FN_API_KEY`
env var and the base URL from `QWEN38FN_BASE` (default `http://localhost:8080`,
i.e. run them on the CT itself); no secrets live in the repo.
the tuning-series battery: `scripts/bench_draft_ab.py`, `scripts/bench_conc.py`,
`scripts/probe_contention.py` (artifacts in `runs/`).

## 8. Reproducing from scratch (short version)

1. Proxmox: create the CT (§2), pass the cards through, `swap 0`, install docker.
2. The production base since 2026-11-29: the Docker Hub nightly
   `vllm/vllm-openai:nightly-70b67cf80585b671b57ea748232ff6c68e7ba4d7`, loaded
   as `vllm-jump-test:70b67cf8` with the tests' own imports (pytest plugins,
   httpx, cohere, ruff — [`docker/jump-test.Dockerfile`](docker/jump-test.Dockerfile);
   CT 101 cannot pull from Docker Hub, so build elsewhere, `docker save`,
   and `docker load` there), and
   a checkout of `main@70b67cf805` + `git apply
   patches/jump-increment-20261129.diff` in `/root/src/vllm-jump/develop`
   (the same tree as `jump/develop` @ `80e6dc034e`, verified from CT 101 and
   the workstation on 2026-11-29). The old stack stays available: the clee
   repo (Dockerfile) built as `vllm-sm80:q38fn` on the pinned nightly
   `7d0b4e57`, and `/root/src/vllm-sm80` = a checkout of that commit +
   `git apply patches/fork-increment-20261128.diff` (verified on 2026-11-28:
   applies to a pristine export of the base and reproduces all 48 production
   files).
3. Download the leoncca AWQ-g32 checkpoint (137 GB, verify SHA256SUMS) into
   `/home/models/qwen38fn-awq-g32`; chat_template → into the launcher configs.
4. Drop in `configs/` and `scripts/` from this repo: `run-qwen38fn-jump.sh`
   is the launcher and `jump-1m-fp8-ssmbf16-mtp4-ngram.yml` the production
   config (set the real API key on the server — the repo copies carry
   `<set-on-server>`); `run-qwen38fn.sh` + `awq-1m-fp8-ssmbf16-mtp4-ngram.yml`
   start the old stack; `switch-stack.sh` moves between the two.
5. `docker update --restart unless-stopped` after the first start; install the
   PLE autowarm (`scripts/ple-autowarm.sh` → `/root/qwen38fn/tools/`,
   `scripts/ple-autowarm.service` → `/etc/systemd/system/`,
   `systemctl enable --now ple-autowarm`) and the hourly tripwire record
   (`scripts/tripwire-log.sh` → `/root/qwen38fn/tools/`,
   `scripts/tripwire-log.{service,timer}` → `/etc/systemd/system/`,
   `systemctl enable --now tripwire-log.timer`).
6. Verify: single request → N=16 (`verify16.sh`) → prefill (`prefill.py`) →
   long agentic prompts with tools and history (multi-hour runs!) → the
   tripwire count of §5 is 0 and PLE residency is 100%.

## 9. Credits

This recipe stands on the work of others — the starting configuration and most
later improvements were taken from their repos/checkpoints:

- **[clee](https://github.com/clee/qwen3.8-flash-next-3x170hx)** — the whole base
  stack: the `vllm-sm80` fork (`q38fn/stack` line), the docker image, the launcher,
  PLE streaming from NVMe, the YaRN override. Without this there would be no build.
- **[leoncca](https://huggingface.co/leoncca/Qwen3.8-Flash-Next-Uncensored-AWQ-g32)**
  — the AWQ-g32 checkpoint we serve: group-32 quant, damped GPTQ calibration, fp8
  PLE table, calibrated QSA KV scales, the MTP draft included in it.
- **[orcarouter](https://huggingface.co/orcarouter/Qwen3.8-Flash-Next-Uncensored)**
  — the uncensored base model behind the checkpoint.
- **[Morrowmake](https://github.com/Morrowmake/vllm-cmp170hx/tree/ampere)** — the
  source of two ports: the QSA top-k tie fix (`qsa-topk-tiefix.diff`) and the
  Qwen4Exp precision switches (`qwen4-precision.diff` + `qwen4_precision.py`).
- **[mannydelrio](https://github.com/mannydelrio/qwen38-flash-next-2x-cmp170hx)** —
  the cudagraph capture-size lattice (stride 4 up to 64) that lets the tail of
  MTP batches run under graphs.
- **[g4bwy](https://github.com/g4bwy/qwen3.8-flash-next-cmp-170hx)** — the
  prefix-cache knobs in [`TUNING-2026-10-27.md`](TUNING-2026-10-27.md) and the
  int8 PP-handoff patch (their 0006).
- **[AlexBrandes](https://github.com/AlexBrandes/cmp170hx-qwen38-flash-next)** —
  the scheduler/prefill lane: the W4A16 MTP draft lm_head
  ([`AlexBrandes/vllm@14457f89`](https://github.com/AlexBrandes/vllm/commit/14457f89))
  and the FN12 bounded prefill beside decodes
  ([`AlexBrandes/vllm@31208d20`](https://github.com/AlexBrandes/vllm/commit/31208d20)).
- **[Intel](https://huggingface.co/Intel/Qwen3.8-Flash-Next-W4A16-AutoRound)** —
  the model that ran on this hardware before, our comparison baseline.
- **The vLLM project** — the pinned upstream nightly `7d0b4e57` that the fork is
  built on.

Thanks to all of them. Every bug introduced by these ports is ours, not theirs.
