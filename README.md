# Qwen3.8-Flash-Next (AWQ-g32, Uncensored) on 3× CMP 170HX — the recipe

> Main version: English. Russian version: [`README.ru.md`](README.ru.md).

Home LLM rig: **Qwen3.8-Flash-Next 180B-A6B (Uncensored, AWQ-g32)** on vLLM with
pipeline parallelism across 3 **CMP 170HX cards (fuse-unlocked to 80 GiB each,
sm80/Ampere — see [cmp-170hx-driver-fuse](https://github.com/givisok/cmp-170hx-driver-fuse))**,
1M-token context, MTP-4 + n-gram speculative decoding, fp8 KV cache.

## Production (since 2026-11-29; on `main@f8d35134` since 2026-12-05)

| | |
|---|---|
| Base | vLLM `main@f8d3513405` (`0.35.0rc1.dev290+gf8d351340`) |
| Fork | `jump/develop` @ `a2184930ac` (worktree `/root/src/vllm-jump/develop-next`) = base + the fork re-ported + the tool-key parser rule with the spellings the model writes around such a body + text around tool calls kept in non-stream answers (upstream #72084) + the hyperconnection's up projection and gate mix as one Triton kernel from 32 tokens (upstream #71906) + the Marlin MoE canonical token order for every buffer length (its kernel with one warp at the block of 64 since 10:41 MSK 2026-12-06) + the prefix tokenization cache in the API process (since 15:03 MSK 2026-12-06), 31 `vllm/` files. 21 feature branches on `jump/base-next`: two of the old nineteen are upstream's own on this base (#58449, the #66792 exact sampler), four are new (`qwen4-parser`, `parser-tool-key`, `parser-trailing-content`, `hc-triton-sm8x`); plus three branches on `jump/develop` (`fix/marlin-canonical-all-lengths`, `fix/marlin-canonical-block64-warps1`, `feat/prefix-tokenization-cache`, all 2026-12-06). Published as one diff: [`patches/jump-increment-20261206.diff`](patches/jump-increment-20261206.diff) (58 files, +7,059/−168) |
| Image | `vllm-jump-test:f8d35134` — the nightly of that commit + test imports ([`docker/jump-test.Dockerfile`](docker/jump-test.Dockerfile)) |
| Config / launcher | [`configs/jump-1m-fp8-ssmbf16-mtp4-ngram.yml`](configs/jump-1m-fp8-ssmbf16-mtp4-ngram.yml) / [`scripts/run-qwen38fn-jump.sh`](scripts/run-qwen38fn-jump.sh) — the overlay list is read from git |
| KV pool | **8,522,153 tokens / 8.13×** (45.2 GiB); 8,518,855 without the Triton hyperconnection kernel, 8,513,909 on the previous base |
| Switch / rollback | [`scripts/switch-to.sh`](scripts/switch-to.sh) `<launcher> <fallback>` — ≈ 5 min, falls back to the other stack if the asked-for one does not serve; the previous base is one command away (§4, §6). Hardened 2026-12-10: one switch at a time, no switch while docker's nat chain is missing, nothing removed or launched while the system shuts down |

Measured on 2026-11-29 against the old base with the same kit on the same day
(§8, [`runs/perf-20261129.txt`](runs/perf-20261129.txt)): cold prefill
5.2k → 10.7–17.7k tok/s, follow-up turn TTFT −45…−57 %, the 1.01M wall
≈ 200 → 68.5 s, solo decode 189/162/253 → 222/166/255 tok/s
(code / prose / structured); needles 1M 18/18, teacher-forced logprobs over
673k tokens inside the old base's own run-to-run noise, greedy ×2
byte-identical in that run (a coin flip until the canonical token order of
2026-11-30, §9.13). Since that switch single requests are bit-reproducible
— at the prompt lengths whose chunks all met that order's guard, which was
about half of them until 2026-12-06, and at every token count since — at
−1.7 % solo decode (217/170/251 tok/s against 223/171/255 the same
morning without it); since 12:15 MSK the same day the MTP drafter updates
its QSA side-cache metadata in place (upstream #58449, §9.14): solo decode
230/175/259 tok/s, −4.7 % per verification step, same bits. Since 20:22 MSK
2026-12-01 the HC up-projection + gate mix runs upstream #70750's fused small-M
kernel on sm80 (§9.15): inside the noise on the step time (≤ ~1 %), run-to-run
reproducibility unchanged. Since 10:36 MSK 2026-12-02 the GDN causal conv of
the decode and MTP path multiplies in fp32 (upstream #52905, §9.16): prompt
logprobs unchanged (pure prefill is another, fp32 kernel), decode
deterministic, solo speed flat. Since 21:34 MSK the same day a `</think>` quoted
inside a tool-call argument survives the whole-output parse too (upstream #61217,
§9.17) — a parser-side change, nothing for the step time.

Moved onto `main@f8d35134` on 2026-12-05 at 15:59 MSK (§4,
[`runs/base-jump-switch-20261205.txt`](runs/base-jump-switch-20261205.txt)):
faster everywhere at the same temperature-0 outputs — cold prefill
+2.6…+3.7 % (+11…+14 % on the 64k–1M deep-check prompts), the cached-prefix
TTFT intercept 0.600 → 0.507 s, N=8 aggregate code 869 → 987 tok/s, prose
864 → 901, structured 1,379 → 1,413; teacher-forced logprobs: code better,
prose and Russian neutral
([`runs/base-jump-next-20261205.txt`](runs/base-jump-next-20261205.txt)).

Since 17:47 MSK the same day the tool parser takes a JSON body written as
`{"<tool>": {...}}` — the tool's name as the only key, the arguments as the
object under it — as a call to that tool (§4,
[`runs/parser-tool-key-20261205.txt`](runs/parser-tool-key-20261205.txt)).
After a turn written that way the model uses this spelling in 5–40 % of its
sampled answers (by boot; a third of them in the boot of the switch), and
the call used to be dropped — an empty turn. Since 19:14 MSK the same day it
takes the spellings the model writes around such a body too — a `>` glued to
the name, the canonical body nested under the key, markup written into the
call after the closed object — so that of three boots' 600 sampled answers
589 come back as the complete call and the other 11 are bodies the model
itself broke. Speed measured after the fact, on the user's question: the
parser chain's host cost per delta is the same on the trees with and without
the rule, and the battery on the production boot is within −2.6…+2.4 % of
the morning's arm (it sends no tools, so the parser is not on its lanes).
Since 21:03 MSK the same day a non-stream answer also keeps the text a model
writes after a tool call and between two calls — upstream's #72084, taken
before its merge; the battery around the switch is within −2.6…+4.2 % (§4,
[`runs/parser-trailing-content-20261205.txt`](runs/parser-trailing-content-20261205.txt)).
Since 22:40 MSK a hyperconnection layer's up projection and gate mix run as
one Triton kernel from 32 tokens — upstream's #71906, taken before the base
move; bitwise with the unfused path, and its gain is below what the battery
resolves (§4, [`runs/hc-triton-sm8x-20261205.txt`](runs/hc-triton-sm8x-20261205.txt)).
Since 02:51:47 MSK 2026-12-06 the last prefill chunk is reproducible at
every token count: the canonical token order of 11-30 ran only where the
buffer of sorted ids was a multiple of the block size, and the kernel runs
for every length now — of 43 prompt lengths, 34 non-reproducible before and
43 of 43 identical after — at a prefill cost of 0.5–1.3 % on the prompt
lengths that skipped it (§4,
[`runs/marlin-canonical-all-lengths-20261206.txt`](runs/marlin-canonical-all-lengths-20261206.txt)).
The whole usual set ran on it the same night, and again on a fresh boot beside
the tree before the fix: every gate green, the lanes within 0–2.4 % of the base
trial's arm, and a lone greedy reply is stable across boots now (six paired
replies, the same tokens on a used and on a fresh server). Two readings that
looked like findings are not the fix: a long reply without the asked codes is
that prompt's answer at temperature 0 — the tree before the fix writes the
same —, and the stress probe's "misses" are its 900-token cap. The first arm
also ran on a used server: 0.5 % of the PLE table evicted (−2.5…−2.8 % of the
cold prefill, proved on one boot) and cached-prefix turns +7…27 % — half of
it the same evicted table, the rest in the API process (§15–17 of the
record; pitfall 14).

> **The serving container runs the test image.** It is `vllm-jump-test:f8d35134`
> since 2026-12-05 (`vllm-jump-test:70b67cf8` from 2026-11-29) — never
> `docker stop` / `docker rm` it as a "test container": that **is** production.
> Stack changes go through `switch-to.sh`.

> **Fixed since 2026-11-30 08:25 MSK — the stack was not run-to-run
> reproducible.** Until then two
> identical cold requests differed at ~98 % of the positions (mean |Δlogprob|
> 0.04–0.28 nats, top-1 flips at 1–15 %): `moe_align_block_size` hands the
> Marlin MoE kernel the tokens of every expert in a random order, and that
> kernel's reduction tree depends on the tile position (upstream #52525). An
> op-level trace of the production model pins it to the first differing op
> ([`runs/nondeterminism-20261130.txt`](runs/nondeterminism-20261130.txt), §9.13).
> It is rounding, not corruption (needles, recall and acceptance stay inside
> their band), but it made greedy ×2 a coin flip and set the floor of every
> accuracy measurement (~0.005 nats). The fix — canonical token order,
> `VLLM_MARLIN_MOE_CANONICAL_ORDER=1` in the launcher — is **in production**:
> single requests are now bit-reproducible (6/6 texts, 60/60 repeats, the
> resumed turn gives the cold turn's answer). What remains is batch
> composition: a request decoded while others share its steps is rounded as
> their presence dictates. The first form (one argsort per MoE layer) cost
> 17.5 % of the solo decode for an hour; the one-kernel form in production
> since 09:28 costs 1.7 %
> ([`runs/marlin-order-trial-20261130.txt`](runs/marlin-order-trial-20261130.txt), §9.13).

> **Fixed since 2026-12-06 02:51:47 MSK — the last prefill chunk was not
> reproducible at about half of the prompt lengths.** The order of 11-30
> was made only when the buffer of sorted ids had a length that is a
> multiple of the block size, which by the scheduler's chunk plan is not so
> for 48.3 % of the prompt lengths from 1 to 6,912 (99.7 % in 1,729–3,456);
> there the kernel's order dependence came through until this day. It is
> rounding, not corruption — 1–6 values in 0.3–4 % of a GEMM's rows,
> 93–99 % of them within 4 bf16 ULP — grown through the 48 layers
> into another top-1 token at 1.3 % of such a chunk's teacher-forced
> positions; the first token of a greedy answer differed in 1 of 74
> samples. The fix — the fork's kernel runs for every buffer length, one
> `vllm/` file — is **in production**: 43 of 43 prompt lengths identical
> over three runs, two runs of the 673k-token code corpus identical at
> every position, speed inside the lanes' bands, deep check 0 FAIL
> ([`runs/marlin-canonical-all-lengths-20261206.txt`](runs/marlin-canonical-all-lengths-20261206.txt), §9.13).

Next planned step: the fork is one merge-tree dry run away from any newer
main (§4; every sweep since 2026-12-05 reports "to deploy" and "prep
available" separately). When `v0.35.0` final is tagged, move onto it the same
way — rebase the feature line, re-run the suites, the trial and the deep
check, then switch; the arm to beat is `trial-new-20261205T101856Z`. The
DFlash lane lives on the old stack only (§5).

### Contents

1. [Sources](#1-sources)
2. [Hardware and container](#2-hardware-and-container)
3. [Configuration](#3-configuration)
4. [Production base: the fork on main](#4-production-base-the-fork-on-main)
5. [The old stack: rollback and the DFlash lane](#5-the-old-stack-rollback-and-the-dflash-lane)
6. [Running and operations](#6-running-and-operations)
7. [Tests and benchmarks](#7-tests-and-benchmarks)
8. [Measurements](#8-measurements)
9. [Pitfalls we stepped on](#9-pitfalls-we-stepped-on-and-their-fixes)
10. [Reproducing from scratch](#10-reproducing-from-scratch-short-version)
11. [History](#11-history)
12. [Credits](#12-credits)

## 1. Sources

| Component | Source | What was taken |
|---|---|---|
| Base stack (vLLM fork + docker image + launcher) | [clee/qwen3.8-flash-next-3x170hx](https://github.com/clee/qwen3.8-flash-next-3x170hx) | The `vllm-sm80` fork (the `q38fn/stack` line on top of the pinned nightly `7d0b4e57`), the launch script, PLE streaming from NVMe (preadv), YaRN override, KV tiering (later disabled — §9) |
| Model (checkpoint) | [leoncca/Qwen3.8-Flash-Next-Uncensored-AWQ-g32](https://huggingface.co/leoncca/Qwen3.8-Flash-Next-Uncensored-AWQ-g32) (~137 GB, 87 shards) | AWQ W4A16 **group-32** (group size 32 chosen to fit the 640-wide experts: 640/4 ranks = 160, divisible by 32 but not by 128), damped GPTQ on 169K rows of real activations, KL 0.0214 / top-1 97.08% vs BF16; PLE table in **fp8** (51 GB instead of 95 GB BF16); calibrated QSA KV scales; MTP draft included; uncensored base is [orcarouter](https://huggingface.co/orcarouter/Qwen3.8-Flash-Next-Uncensored) |
| Tuning for the same model family | [mannydelrio/qwen38-flash-next-2x-cmp170hx](https://github.com/mannydelrio/qwen38-flash-next-2x-cmp170hx) | The idea of explicit **cudagraph capture sizes at stride 4** up to 64 (vLLM rounds the MTP batch up to (1+3)=4 tokens; without this, the tail of a 16-stream decode runs without graphs). Their INT4-PLE (tinybeast plugins) is unportable and unnecessary: PLE already streams from NVMe |
| Previous model (comparison / rollback) | [Intel/Qwen3.8-Flash-Next-W4A16-AutoRound](https://huggingface.co/Intel/Qwen3.8-Flash-Next-W4A16-AutoRound) | Ran without patches; larger (169 GB), PLE in BF16, slower prefill |
| Chat template | the leoncca checkpoint (`chat_template.jinja`) | thinking mode, reasoning effort **xhigh/medium/low** (any other value → the template rejects with 400) |

Alternatives evaluated and rejected: NVFP4 quant (lambsea) — requires Blackwell;
GGUF/MLX/EXL3 — not vLLM; Mochgolf W4A16-INT8PLE — same size, quality unmeasured,
only proven in someone else's SGLang fork.

## 2. Hardware and container

- Proxmox VE host (kernel `7.0.14-31-z2p-pve`), 96 GB RAM, NVMe, with 3× NVIDIA CMP
  170HX after the OTP fuse burn: **80 GiB of HBM2e per card (79 GiB usable),
  106–112 SM, PCIe Gen3, full SM throughput**. Two cards stay strapped as CMP 170HX
  (Gen3 x16), the third is burned/re-strapped as an A100 PCIe 80GB (Gen3 x8 on
  this board — a card-side lane defect, lanes 0–7 only). Patched nvidia-open
  615.71.09 with `cmp_a100_ss=1 cmp_lmr=0x28b`; the burn, the driver, the module
  options and the boot fixes are documented in
  [givisok/cmp-170hx-driver-fuse](https://github.com/givisok/cmp-170hx-driver-fuse).
  Every number dated before 2026-11-27 was taken on 64 GB cards with 74 SM.
- LXC container **CT 101** (Debian, unprivileged, `nesting=1 keyctl=1`):
  - memory 73728 (**72 GiB** again since 2026-12-06 13:30 MSK; the 78 GiB of
    09:56 MSK that day were headroom and are withdrawn). The 47.7 GiB fp8 PLE
    table does not depend on free RAM any more: **mlocked since 13:23:49 MSK**
    by `ple-lock.service` ([`runs/ple-lock-20261206.txt`](runs/ple-lock-20261206.txt),
    §6 "PLE autowarm", §9 item 12); 72 GiB from 2026-11-29 21:40 MSK before
    that, 64 GiB earlier, 26 GiB until 2026-11-14,
    **swap: 0** (swapping only hurts inference — §9 item 1),
  - 32 cores, passthrough of `/dev/nvidia0-2`, `nvidiactl`, `nvidia-uvm*`,
    `lxc.prlimit.memlock: unlimited`, `onboot: 1`, 1.4 TB disk.
- Node RAM budget (2026-12-06): 94.2 GiB visible (6×16 GB). Container limits:
  CT 101 72 GiB + CT 102 (`hermes`) 8 GiB = 80 GiB — ~14 GiB stay for the
  host even at both limits, no overcommit (a dev container of 8 GiB still
  fits: 88, about 6 for the host), and nothing can squeeze the PLE table out
  of CT 101: it is locked. A limit change applies to a running container
  (`pct set <vmid> --memory <MiB>`); the real numbers live in the host's
  cgroups, not in `pct status`:
  `/sys/fs/cgroup/lxc/<vmid>/memory.{max,current,events,stat}`.
- Inside: docker; the fork trees in `/root/src/vllm-sm80` (the pinned base of
  the old stack), `/root/src/vllm-jump/develop-next` (production,
  `jump/develop`), `/root/src/vllm-jump/prod-trailing`
  (`jump/prod-nonstream-text-20261205`, the tree before the Triton
  hyperconnection kernel — its rollback), `/root/src/vllm-jump/prod-toolkey2`
  (`jump/prod-tool-key-spellings-20261205`, before the non-stream text fix),
  `/root/src/vllm-jump/next` (`jump/on-main`, the tree of the base move
  before the tool-key rule) and
  `/root/src/vllm-jump/develop` (the previous base, the rollback
  line); models in `/home/models` (mounted into the container read-only as
  `/models`).

## 3. Configuration

Production config:
[`configs/jump-1m-fp8-ssmbf16-mtp4-ngram.yml`](configs/jump-1m-fp8-ssmbf16-mtp4-ngram.yml)
(new base, `./run-qwen38fn-jump.sh`). The old stack serves the same recipe from
[`configs/awq-1m-fp8-ssmbf16-mtp4-ngram.yml`](configs/awq-1m-fp8-ssmbf16-mtp4-ngram.yml)
(`./run-qwen38fn.sh`, its default since 2026-11-11). The endpoint requires an
API key (`api-key:` in the yml; the repo copies carry the placeholder
`<set-on-server>`).

| Parameter | Value | Why |
|---|---|---|
| `pipeline-parallel-size` | 3 | P2P between the cards is broken (DMA glitches on this hardware) → TP is impossible, PP only |
| `VLLM_PP_LAYER_PARTITION` | **17,17,14** | 48 layers; the KV planner takes the **min raw bytes across ranks** and the last rank also carries the target `lm_head` + MTP draft, so PP2 binds the pool: one layer off it → pool 4.69×→4.97×, decode neutral (2026-10-30, N=6 aggregate record 402 tok/s). `17,18,13` NOT recommended — hits PP0's byte ceiling and unbalances decode |
| `speculative-config` | `method: mtp, model: …/mtp-fp8, num_speculative_tokens: 4` | MTP-4 with the author's FP8 draft: +75% single-stream vs no MTP; the FP8 draft (2026-10-28) adds +8% and pool 4.29×→4.69×; depth 4 wins at the bf16-mamba state (2026-11-01: code 195 vs 169, structured 241 vs 206, flat to 1M). **Since 2026-11-11: `ngram_lookup: true`, `prompt_lookup_min/max: 12/16`** (vllm#60615) — a prompt n-gram is proposed before the MTP draft: echo/copy +24.7%, file-edit +1.9% (noise), code −3.2%, RU −2.7% (the lookup tax); neutral over 222 turns of live agent traffic. **Since 2026-12-10: `draft_sample_method: probabilistic`** — the drafts are sampled from the draft distribution under the request's own parameters instead of taken by argmax; the step costs the same and under the agents' sampling 3.9 pp more draft tokens survive (53.7 → 57.6 %): 207 → 211 tok/s a request at N=1, the T=0 output and the sampled distribution unchanged ([`runs/draft-temperature-20261209.txt`](runs/draft-temperature-20261209.txt)) |
| `max-num-seqs` | 16 | 8→16 raised aggregate from 360 to ~500–600 tok/s; cards sit at 84–100% utilization |
| `cudagraph_capture_sizes` | `[1, 2, 5, 10, …, 80]` | one MTP-4 decode step carries up to 16 seqs × (1 + 4 draft) = 80 tokens; without the full lattice the tail of a batch runs without graphs |
| `kv-cache-dtype` | fp8_e4m3 | software emulation on sm80; KV pool 8.50M tokens / 8.10× on the 80 GiB cards (5.28M / 5.04× on 64 GB) |
| `max-model-len` | 1,048,576 | YaRN ×4 over 262144 (in `hf-overrides`, plus `VLLM_ALLOW_LONG_MAX_MODEL_LEN=1`), `block-size: 1728`, `rope_theta 1e7` |
| `layer_types` override | 3× linear_attention + 1× qwen_sparse_attention ×12 | bridges the transformers rename (full_attention → indexed_attention) |
| `NCCL_P2P_DISABLE=1` + `disable-custom-all-reduce` | | P2P hangs on these cards |
| `gpu-memory-utilization` | **0.95** | 0.94→0.95 on 2026-11-02, A/B'd with paired seeds (`runs/gmu095/`): no regressions, pool 5.16M→5.28M on the 64 GB cards |
| **kv-transfer-config (tiering)** | **ABSENT (removed)** | the source of KV corruption — §9 item 2 |
| `block-size` / `prefix-match-unit` | 1728 / 16 | the hybrid page (Mamba state + attention KV) is 1728 tokens; prefix hits land on multiples of 16 tokens instead of the block (the g4bwy recipe — the default match floor of the block made every grown prompt re-prefill) |
| `prefix-cache-retention-interval` | 17280 | a multiple of the block (10 × 1728); the default 0 keeps almost nothing of a finished prompt. The fork keeps one reachable state per interval ("sparse retention"); `decode-boundary-states` keeps each turn's boundary state reachable under it (§5). **The next base takes only 0 or None here** (upstream #72081, merged 2026-12-05): on it 17280 is refused at startup. Candidates for the base trial: [`configs/jump-1m-fp8-ssmbf16-mtp4-ngram-r0.yml`](configs/jump-1m-fp8-ssmbf16-mtp4-ngram-r0.yml) and [`configs/jump-1m-fp8-ssmbf16-mtp4-ngram-rnone.yml`](configs/jump-1m-fp8-ssmbf16-mtp4-ngram-rnone.yml) — the production config with the interval at 0 and left out; which one costs less is measured on the candidate with `probes/retention-branch.sh` ([`runs/upstream-sweep-20261205b.txt`](runs/upstream-sweep-20261205b.txt)) |
| `mamba-cache-mode` | `align` | **old stack only** — the Mamba/GDN state cache shares the KV block grid, the precondition for prefix caching on this hybrid; removed upstream, the new base needs no key |
| `async-scheduling` | `true` | the CPU-side scheduling of step N+1 overlaps GPU step N |
| `max-num-batched-tokens` | 8192 | **a dead knob on this fork**: every chunk end is floored to the block, so 8192 is really 6912 = 4 × 1728. A/B against 3456 (2026-11-28, baseline measured first): no gain — a follow-up turn costs 0.43 s + 0.19 ms/token in both arms |
| `long-prefill-token-threshold` | 2048 | multi-user decode protection: beside a running decode a long prefill is cut into chunks and the decode squeezes between them (8 events during a 31 s prefill → 74, bursty but alive); the remaining >1 s stalls were removed by the FN12 bounded prefill (§5). Ignored for a lone request |

## 4. Production base: the fork on main

**Second move, 2026-12-05** ([`runs/base-jump-next-20261205.txt`](runs/base-jump-next-20261205.txt),
[`runs/base-jump-switch-20261205.txt`](runs/base-jump-switch-20261205.txt)).
Production runs `main@f8d35134`, the newest commit with a nightly image
(#71659 Qwen4 MoE, #70919, #70994 among others): the image
`vllm-jump-test:f8d35134` and the fork tree `jump/on-main` @ `28206625dd` in
`/root/src/vllm-jump/next` (15:59–17:03 MSK; production is `jump/develop` in
`/root/src/vllm-jump/develop-next` since — the tool-key rule below), 25
`vllm/` files bound, the list read from git by the launcher. The increment
was re-ported first (5 conflicted files; one
semantic conflict that only the CPU suites caught: the new `parser/qwen4.py`
deleted a transition this fork had removed long ago — KeyError on
constructing the Qwen4 parser, fixed in `qwen4-parser`), then the history:
`jump/develop` @ `0a702de3e1` on `jump/base-next` (at the switch) is the old
line replayed with `git rebase --rebase-merges --empty=drop` (7 conflict
stops) and had the identical tree. Two features are upstream's own on this
base and left the fork (`qsa-draft-meta`, `sampler-exact`); `qwen4-parser` is
new. Verified:
CPU suites with zero fork-only failing ids, GPU test sets identical to the
stock tree's, a server-down trial and two diagnostic windows — faster
everywhere (cold prefill +2.6…+3.7 %, +11…+14 % on 64k–1M prompts; N=8
aggregate code 869 → 987 tok/s, prose 864 → 901), temperature-0 outputs
identical, teacher-forced logprobs code better / prose and Russian neutral.
On the new production the parser's verdicts on eight fixed tool-call bodies
(stream and non-stream) are identical to the old base's, and so are its
temperature-0 tool calls. The content is one diff:
**[`patches/jump-increment-20261206.diff`](patches/jump-increment-20261206.diff)**
(55 files, +5,819/−166 with the tool-key rule and, since 2026-12-06, the
canonical token order for every buffer length and its kernel's one warp at
the block of 64; applies cleanly on a pristine `f8d3513405`, and base +
patch is file for file the production tree, re-checked 2026-12-06.) The previous line stays as the
rollback: `jump/develop-70b67cf8` @ `9031ecf54f` in
`/root/src/vllm-jump/develop`, the image `vllm-jump-test:70b67cf8`, and the
launcher as it was — on the rig as
`runs/nd/run-qwen38fn-jump.sh.before-f8d35134`.

**Tool-key rule, 2026-12-05**
([`runs/parser-tool-key-20261205.txt`](runs/parser-tool-key-20261205.txt)).
Production was `jump/develop` @ `a5313cee17` in
`/root/src/vllm-jump/develop-next` from 19:14 MSK (until 21:03 MSK — the
paragraph after this one): the same base, one rule more in
`vllm/parser/qwen3.py` (branch `parser-tool-key`). After a
hermes-style turn — an earlier assistant turn written as JSON, "format tool
calls exactly as in the earlier turn" — the model writes the call in two
spellings, chosen at one knife-edge token whose probability depends on the
computation path and the boot: `{"name": …, "arguments": …}` or
`{"<tool>": {…}}`. The second one — 5–40 % of a boot's sampled answers — was
dropped by the parser on both bases: `finish=stop`, no call, empty content,
an empty turn for an agent. The rule: a JSON object with exactly one key that
is a tool of the request and an object under it is a call to that tool;
more than one key, a key that is not an offered tool, another kind of value
or no tools offered go on to the other rules (the image's stock parser
recovers no JSON body at all — that part is the fork's). Written test-first
(red 12 → green on the branch), the suites on two trees with zero fork-only
failing ids, deployed 17:03 MSK. The regex-forced live check then showed a
defect the model's own output never triggers: forced with a regex the model
spells `</tool_call>` out as three text tokens instead of its one special
token, and the streaming engine takes a closing tag for a terminal only when
it arrives as its own token — the tag went into the JSON body and the
streamed arguments came back cut (the canonical body too). Fixed in the
converter within the hour (a tag at the end of the body's text is dropped;
canary red → green, suites clean, redeployed 17:45 MSK). On the new
production the eight fixed bodies stream and non-stream alike, the deep
check is 0 FAIL, 113 of 120 answers to the hermes-style prompt are a
complete call; the 5 without one are bodies the model itself broke.
**The spellings around the body, the same evening** (on the user's word):
the model writes `{"get_weather>": {…}}` — a `>` glued to the name, 12.5 %
of that boot's sampled bodies —, nests the canonical body under the key
(`{"<tool>": {"name": "<tool>", "arguments": {…}}}`), and goes on writing
into the call after the closed object (`\n</parameter>\n</function>`,
sometimes with the object's own closing brace left out). The parser now
takes the key minus a trailing `>`, unwraps the nested body when it is
exactly the canonical body of the same tool (an object with a parameter
merely called `arguments` stays a plain call), and reads the body up to
its first complete JSON value, supplying a missing closing brace only at
the end of a call and only when markup follows it (a body cut off at a
brace is no call). Before, that markup broke the parse at the tool-call
close — a canonical body lost the tail of its streamed arguments too.
Test-first (20 red → green, 111 canaries), suites on two trees with zero
fork-only failing ids, and the model's own raw bodies of two boots (200
each) replayed through the serving chain three ways: 21 and 24 not a
complete call before, 3 and 5 after, the rest bodies the model itself
broke. Deployed 19:14 MSK; on that boot 116 of 120 answers are the complete
call, and 197 of its 200 raw bodies. Not done: markup inside the key, a
string where the object should be, a call left open before the next one.

**Text after a tool call, 2026-12-05**
([`runs/parser-trailing-content-20261205.txt`](runs/parser-trailing-content-20261205.txt)).
Production was `jump/develop` @ `acba59344a` in
`/root/src/vllm-jump/develop-next` from 21:03 MSK to 22:40 MSK (the next
paragraph adds a kernel on top): the tree above plus
upstream PR #72084's commit as it is (branch `parser-trailing-content`,
cherry-picked before the PR merged). The parser engine defers a text chunk
that follows a tool event to the next streaming delta, and a non-stream
answer has no next delta — so everything a model wrote after its first
tool call was dropped in `stream: false` (streamed answers always had it).
Found in sweep No.15 and confirmed on production with forced outputs: 1 of
6 answers kept the text. The fix is seven lines in the engine's single-pass
parse (three other parsers' files ride along; the overlay is 29 `vllm/`
files since). The PR's tests red on the production tree (7) and green on
the branch, the suites on two trees with zero fork-only failing ids,
deployed 21:03 MSK: 6 of 6 keep the text, deep check 0 FAIL, the 11 fixed
bodies alike in stream and non-stream, 119 of 120 hermes-style answers a
complete call, the battery within −2.6…+4.2 % of the arm before the
switch. What it is worth on this model: the lost case did not show in
1,560 of its own raw answers — it narrates before a call and stops at it
(`probes/trailing-share.sh`); the fix makes non-stream read what stream
reads, for the outputs that do carry text between or after calls.

**The HC up projection + gate mix as one Triton kernel, 2026-12-05**
([`runs/hc-triton-sm8x-20261205.txt`](runs/hc-triton-sm8x-20261205.txt)).
This went into production as `jump/develop` @ `2cabe59d6e` in
`/root/src/vllm-jump/develop-next` at 22:40 MSK (the same stack back
since 23:45 MSK after the night's A/B; `2dce32109a` since 02:51 MSK
2026-12-06 — this tree plus the canonical token order for every buffer
length, two paragraphs down; `7a0af7b49f` since 10:41 MSK — plus the
kernel's one warp at the block of 64, §9.13): the tree above plus upstream PR
#71906's commit as it is (branch `hc-triton-sm8x`, cherry-picked before
the base move) — four lines in the hyperconnection module. From 32 tokens
up the layer's up projection and gate mix run as the one Triton kernel
#66791 built for SM90; up to 16 tokens the fork's own small-M kernel stays,
17 to 31 tokens run unfused as before. The kernel is bitwise with the
unfused path at 57 token counts and in the production layout of its input,
and cheaper in every mode (12.0 → 10.3 µs a call in a CUDA graph at 40
tokens, a decode step at N=8): 0.3 % of that step and 0.1–0.3 % of a
prefill on this host-bound rig. The dispatch check, the GPU tests and the
suites on two trees with zero fork-only failing ids came first; deployed
22:40 MSK: the reference prompt's 14,843 logprobs bit-identical, deep check
0 FAIL, 6 of 6 forced answers keep their text. The battery around the
switch has its solo lanes within ±0.6 % and its prose lanes in the other
of their modes (N=4 +32 %, N=8 −11 %), so both stacks were booted fresh one
after the other and measured the same way: solo lanes within 0.2 %, the
N=8 lanes inside their own spread — prose 837–980 tok/s without the
kernel and 839–997 with it, ten waves each. That lane is two- or
three-modal on either stack: its eight identical prompts come back as up
to eight different texts, and the texts set the steps per request
(119–124) and the ms per step (27–31).

**A finding of that night, found and fixed the next day: the last prefill
chunk was not reproducible at about half of the prompt lengths** (first
read as "2,040–3,456 tokens"; the same record, §10). Run twice, a lone
request gave different logprobs at nearly every position of such a chunk
— another top-1 token at 1.3 % of them — while everything before it was
bit-identical; the greedy answer after such a prompt came out different
once in three tries. It was on the old stack before the base move. The
cause, found on the user's word the next night: the fork's canonical
token order of 11-30 only ran when the buffer of sorted ids was a multiple
of the block size — which by the scheduler's chunk plan was not so for
48.3 % of the prompt lengths from 1 to 6,912 — so the Marlin kernel's
order dependence (§9.13) came through there. **In production since
02:51:47 MSK 2026-12-06** (`jump/develop` `2dce32109a`, the branch
`jump/fix/marlin-canonical-all-lengths`: one `vllm/` file, +26/−12, plus
its tests). The kernel runs for every length now: of 43 prompt lengths × 3
runs, 34 were non-reproducible before — exactly the ones the rule predicts
— and 43 of 43 are identical after; two runs of the 673k-token code corpus
are identical at every position, and its first 670,464 positions are
identical to the day before's file; the battery around the switch is
inside the lanes' bands, deep check 0 FAIL; the price is 0.5–1.3 % of the
prefill on the prompt lengths that skipped the kernel before (§9.13,
[`runs/marlin-canonical-all-lengths-20261206.txt`](runs/marlin-canonical-all-lengths-20261206.txt)).

**The prefix tokenization cache, 2026-12-06** ([`runs/prefix-tokenization-cache-20261206.txt`](runs/prefix-tokenization-cache-20261206.txt)).
In production as `jump/develop` @ `a2184930ac` since 15:03 MSK (branch
`jump/feat/prefix-tokenization-cache`, two commits; three `vllm/` files more
in the overlay). A growing agent conversation sends its whole history with
every turn, and the API process tokenized all of it again each time — 146 of
a 206 ms turn at 77k tokens, 1.9 of 2.5 s at 1M, the larger part of a cached
turn's TTFT. Now the ids of the unchanged head come from the previous turn
of the same conversation and only the new tail is tokenized: the long cached
turn (76,817 tokens) reaches the headers in 8.6 ms instead of 159.6 and its
first token in 66 ms instead of 219; offline, 970k tokens 3,066 → 29 ms.
Exact by construction — a transformers fast tokenizer splits a text on its
added tokens (`<|im_start|>`, `<|im_end|>`, `<tool_call>`, …) and encodes
every piece on its own, so right after one
`ids(text) == ids(text[:q]) + ids(text[q:])`; an entry is the text up to
such a boundary with its ids, and a later prompt that starts with it is
finished by tokenizing the rest — and checked three ways: per tokenizer
before the first prompt (added tokens that strip whitespace or overlap each
other, specials that depend on the text refuse the cache); in production,
where the first 400 hits of a boot and then every 500th are tokenized again
in full and compared, and on a difference the cache turns itself off (the
full ids are used, an error is logged — no request fails); and by its gates
— 23 tests, the served tokenizer and template offline (283 prompts of 21
conversations, 316 hits, 262 self-checks, 0 differences), and on the live
server (263 chat requests up to 846k tokens: a miss per conversation, a hit
per other turn, 400 self-checks of the boot, 0 failed). One group per
conversation (its last prompt's text, the ids and its last four boundaries),
about 40 bytes a token, the least recently used goes first at 4M tokens /
32M characters. Behind `VLLM_PREFIX_TOKENIZE_CACHE` (0 upstream, 1 in the
launcher; `PREFIX_TOKENIZE_CACHE=0 ./run-qwen38fn-jump.sh` for an A/B);
counters `vllm:prefix_tokenize_cache_*` on `/metrics` — made at the first
hit, not with the cache: the first boot of the feature (`17cfcc4da5`,
14:51–15:03 MSK) worked but showed no counters, because vLLM's stat logger
rebuilds its collectors when the engine is made, after the renderer, and
drops every `vllm:` collector of the registry. The whole usual set on the final
tree (15:33–16:28 MSK, 4,081 requests) is green on every gate of the model
— needles 18/18, recall 35/0/0 twice, quotations 9/9/9, deep check 0 FAIL,
deep logprobs identical to the morning's run — with one line explained: the
parser check's `tools_auto` failed once because that request is sampled (2
of 180 answers pick `search_docs`; at temperature 0 it is 10 of 10). Two
things found on the way. **A miss — a conversation's first request — costs
+20 % of its tokenization** (206 → 249 ms to the headers at 86k tokens)
because it encodes the last 64 KiB once more; the 8 KiB tail that removes
it is prepared, gated and not deployed (offer 9). And **one prompt's greedy
reply is not the same on both of the engine's paths**: measured with the
same token ids, cold (a salted prefix cache) against cached, 2 of 5
reference prompts answered differently from the first token on (48 tokens;
logprobs up to 0.76 apart) and 3 identically; under sampling the odds of
a wrong tool call were 0.7 % cached against 2.6 % cold. Not of today's
branch — it does not touch the engine; open as offer 12. The live gate
compares both sides on the cached path. Searched upstream the same day (§13–14
of [`runs/prefix-tokenization-cache-20261206.txt`](runs/prefix-tokenization-cache-20261206.txt)):
known — root-caused in vLLM's PR #45819 on 12-05 — with every fix still an open
PR (#69488, #55868, #52522; none tested on Ampere, none with MTP), so there is
nothing to take. On quality the gates ask the question themselves: the facts
come out the same on both paths — the recall gate sends every question cold and
cached (35/0/0 both ways) and 17 of the 18 needles ride the cached document —
and the wording does not (summary overlap 0.55 against 1.00 between two cold
runs).

**BF16 Q in the QSA attention: tried and rolled back, 2026-12-07** ([`runs/qsa-bf16-q-sm80-20261206.txt`](runs/qsa-bf16-q-sm80-20261206.txt)).
Found on «А по улучшению качества есть что то ?»: upstream #70349, which
came in with the base move of 12-05, casts the query of the sparse-attention
layers to FP8-e4m3 whenever the KV cache is FP8 — and below sm_89 there is no
FP8 matrix multiply, so the kernel upcasts it again: the same FLOPs with 3
mantissa bits on Q instead of BF16's 8 (the Triton cache: the kernel's Q
pointer `tt.ptr<i8>` in every build since 12-05, `bf16` in the 42 before).
The switch of 11-30 was ported (`VLLM_QWEN4_QSA_FP8_Q`; 169–240× nearer a
float32 reference at the kernel; 54 + 8 tests, the suites equal) and served
from 00:07 to 01:09 MSK: every gate green, and the code battery's MTP
acceptance back at 69.9 % from 64.4 % — 5.5 points that the base move had
taken off unseen (69.8 % until 12-05). But by the model's own likelihood the
rounded query is the better one. The teacher-forced logprobs are
bit-reproducible for fixed numerics on this rig — the control arm, another
boot and another tree, equals the baseline at every one of 757,666
positions — so a difference is the change itself, and with BF16 Q prose
reads −2.0645 per token against −2.0340 with FP8 Q (+3.1 % perplexity) and
−2.0268 on the old base, which had BF16 Q; Russian −1.7295 against −1.7252;
code equal. **Rolled back at 02:51 MSK to `a2184930ac` and the
launcher without the knob** — accuracy has priority; the acceptance is one
switch away (§10 of the record). The state it went back to was then measured
once more in full (02:52–03:48 MSK, 2,216 requests, 0 errors): the
teacher-forced files identical to the baseline's bit for bit, the reference
logprob sha and the battery's 64.4 % / 3.58 the baseline's, every speed lane
inside its band. The trial cost **18 min 41 s of
downtime** (01:09:38–01:28:19): the documented way back, `QSA_FP8_Q=1`, had
never been booted, and did not boot — the warm-up built its Q tensor as an
FP8 pointer, which Triton does not have below sm_89; fixed and proven beside
the serving container (`scripts/qsa_warmcheck.sh`), and the lesson stands:
an A/B knob is a deployable path and gets boot-tested before it is called a
rollback. Left open (offers 18–19 of the record): why the model predicts
prose better with a rounded query while its draft head agrees with it less,
and what in the base move cost prose 0.038 per token with Q held in BF16 —
on prose the old base is still the best of the three.
**The reference evening, 2026-12-07 08:12–08:33 MSK**
([`runs/reference-evening-20261207.txt`](runs/reference-evening-20261207.txt),
on «Делай»): three boots - production with the int8 PP handoff off, with the YaRN
override off, with a BF16 KV cache (the handoff off there too) - each
measured with the bit-reproducible teacher-forced set (72 seconds an arm;
14 min 5 s down in all), then back on production and checked. The int8 PP
handoff costs nothing (0.0000 / +0.0013 / −0.0013 against production); a
BF16 KV cache with Q in BF16 gains nothing (−0.0069 on prose, −0.0046 on
code); without YaRN prose loses 0.0425 between 4k and 50k tokens, and the
server dies on any prompt past 262,143 tokens (the rotary cache is sized by
the config). By that measure production's numerics are the best this base can
run; only the old base scores higher on prose, by 0.0072. Offers 15, 16 and
19a are closed; the quality lever left is the weights (17). The same morning
**`switch-to.sh` stopped waiting on an engine dead in its start-up**: it
reads the container's log and falls back at the second "Engine core
initialization failed" (the night's incident would have been 9 min 37 s
shorter) — tested in a local harness and live, with a boot made to fail.
The whole usual set then ran on the returned production (08:35–09:31 MSK):
the baseline's numerics bit for bit, the speed in its bands, the gates green
but for the parser check's known sampled item (once; clean on the rerun).
**Probabilistic drafts under sampling, 2026-12-09/10**
([`runs/draft-temperature-20261209.txt`](runs/draft-temperature-20261209.txt),
offer 26): the MTP drafts were taken by argmax while the agents sample (T
1.0, top_p 0.95, top_k 20), and on sampled prose and reasoning only 42–47 %
of the draft tokens survived, against 79 % on code. One line of the yml —
`draft_sample_method: probabilistic`, the fork's own knob; upstream #72219's
temperature scale, the reason the offer existed, adds nothing — lifts the
acceptance from 53.7 to 57.6 % at every concurrency and on every content
lane, at the same 17.0–17.5 ms a step: 3.17 → 3.29 tokens a step, 207.3 →
211.3 tok/s a request at N=1. Every gate is bit for bit production's (the
reference sha, `differ 0`, the needle, the greedy texts), and the sampled
output distribution is not moved (132 two-sample tests against the base, 1
below p = 0.01 where 1.3 are expected). **In production since 09:26:27 MSK
on «Делай как считаешь нужным»**, with the whole usual set before the switch
(08:24–09:21) and after it (09:27–10:23), both green: every deterministic
line identical, speed at T=0 within noise (solo 243.1 → 244.2 / 182.2 →
183.2 / 285.5 → 285.7 tok/s); the sampled probe on the production boot gives
57.3–57.6 % and 211 tok/s at N=1 — the trial's A1 lane for lane. The rule
announced before the trial said no to every arm by its letter: its speed
line is the mean of six lane medians, and `sd_bench 8`'s lanes are bimodal —
the structured lane runs at about 180 or about 221 tok/s a request on one
and the same boot (offer 36). The night cost three attempts before the
fourth ran: a driver bug of mine, the stop for the host's reboot (its RAM
went from 6 to 8 modules, and the baseline was measured again), and **an
outage of 9 min 20 s** (23:22–23:31 MSK) — an `apt-get upgrade` in CT 101 at
18:59 had restarted `nftables.service`, whose stop is `nft flush ruleset`:
docker's chains went with the ruleset, the running container kept serving
through docker-proxy, and no new container could publish its port. Out of
that, on the same go-ahead (offers 33 and 34,
[`runs/switch-hardening-20261210.txt`](runs/switch-hardening-20261210.txt)):
**`switch-to.sh` hardened** — one switch at a time (a lock); no switch at all
without docker's nat chain; a kill still brings the fallback back, a system
shutdown removes and launches nothing; it removes only the container it
replaced or launched — tested on a mock rig (19 paths, 81 checks) and live
on this very switch; `nftables.service` disabled in CT 101 and the CT
rebooted for its pending upgrade (08:03–08:07 MSK, production back by
itself).
**The fork onto the nightlies of 2026-12-09 and 12-10**
([`runs/upstream-port-20261210.txt`](runs/upstream-port-20261210.txt), on
«Погнали дальше и затяни новое что есть в ветках новых»): the watch's dry
run has conflicted in five files since #72846, so the port is by hand —
six blocks in five files read against both sides on the nightly of 12-09,
and fifteen minutes on today's `a7969e711d` (117 commits further; 424
past production's base), where that patch applied three-way with two
files to resolve. Today's nightly takes one of the fork's hunks over:
#72822 and #73057 enable the fused small-M hyperconnection kernel and the
CuTe-DSL skinny GEMM on SM80 — the first upstream work for this class of
card on this architecture — so the port keeps upstream's file; one
difference is to be measured at a trial (upstream takes the small-M kernel
below 32 tokens, the fork did below 17). On the rig, beside a serving
container that is not touched: the nightly's image built (vllm
0.35.0rc1.dev714+ga7969e711, torch 2.14.0+cu132, python 3.14.11), the two
trees, lint as ever (75 findings in the fork's own files), the production
yml refused for its retention interval (#72081; the candidates `-r0` and
`-rnone`), and the CPU suites — stopped by the watchdog twice when the
rig was in use again (11:33 and 13:39 MSK) and resumed each time, as they
are built to. The third run (14:40–14:48 MSK) ended **PREP AVAILABLE**:
over the eight suites 0 test ids fail on the fork tree only — the first
candidate since the base move with none — the fork's own suites pass 277
and 85, the QSA warm check is OK, and nothing of production was touched.
A base move stays a server-down trial and a switch by the user's word.

**The server-down trial of 2026-12-10**
([`runs/base-jump-trial-20261210.txt`](runs/base-jump-trial-20261210.txt)):
the nightly `a7969e711d` with the port and #69899 on top, on the user's
word at 15:00 MSK — **the candidate did not boot, and the cause is the
serving yml, not the port.** The yml's `hf-overrides` carry a `layer_types`
bridge that writes the 12 attention layers as `qwen_sparse_attention`; the
old base takes both spellings, the new one (after #71846) takes
`indexed_attention` only, so the first decoder layer of every stage raised
`Invalid layer_type`. Nothing was measured on the candidate. Production
came back by the trial's own path in 36 minutes (18:00–18:36 MSK) and was
verified: the same image, yml and KV pool, teacher-forced logprobs
bit-identical to the baseline arm's. Built the same evening, for the retry:
the **layer-type gate** in `jump-config-check.py` (the trial's config fails
it in 45 s beside production), **`jump-modelcheck.py`** (the target and the
draft model built without weights: the trial's traceback reproduced frame
for frame; with the bridge renamed both build), the config with the bridge
renamed (`…-a1-r0-idx.yml`, on the rig), and the trial's two watchers
**fixed** — their first versions could not read one mark of the real
status file and would not have restored a kept candidate. The fork's
`test_hc_small_m_sm80.py` fails 5 of 27 on the candidate: a test of the
old SM80 rule, which is upstream's own since #72822 (the threshold 32
tokens, not 16).
**The retry of the same evening (offers 39–44, on «делай все предложения» at 20:25 MSK)**
— with the bridge renamed the candidate **booted at once (`NEW healthy in
373 s`)**, passed the suites and the boot line (on the second boot the KV
pool is production's, −0.04 %) and was measured end to end — **and is not
switchable by the rule.** The N=8 aggregate is 5.8 % below production's
(prose −13.6 %; the battery's N=6 −13.9 % with a *higher* draft acceptance;
parallel agent turns −11 % and −19 %); the likelihood of code and prose is
marginally under the floor (−0.0110 and −0.0105 nat/token); one sampled
recall gate went 6/6 → 5/6. Outside the rule: the Hermes probe through the
parser follows the instruction in 40–48 % of its answers against
production's 72 % (the same prompt on both stacks, two boots of the
candidate; the chat rendering did not change between the bases). Alone the
candidate is faster (solo decode +2…+9 %, cold prefill the same, needle
18/18 with the same codes, tool calls identical). Where the parallel loss
sits is not found: the HC small-M kernel is a wash at 17–32 tokens (the
bench of 12-01), and the host path changed in 129 files between the bases.
Two things of mine, recorded as lessons: the candidate's config carried
`retention 0` from the first trial's plan (the next trial uses
`…-ngram-idx.yml`, production's yml with the bridge alone), and the rule had
no line for a sampled agentic probe. Built on the way: `base-trial.sh`
phase 0 (the two gates beside the serving stack before the stop) and the
dead-engine rule (live: a crash-looping candidate is given up after 121 s
instead of 13 min), `second-boot.sh` (a second boot under the same guard,
13 minutes), the fork's SM80 test on upstream's arm, `scripts/corpusd.py`
(the corpus-level likelihood difference), the stock copies synced. Dense
retention on the new base keeps a state at every step boundary of a prefix
(a branch at 34,560 tokens resumes from 32,832). Production came back by the
watchers' own path both times and was verified after each restore: logprobs
byte-identical to the baseline arm's. Downtime of the evening: 36 minutes
with nothing serving, 42 minutes of the candidate in production's place.
**The Triton HC kernel is not where the candidate loses (offer 45, the same night, 23:19–23:23 MSK, beside production, no downtime)**
— `hc_up_gate_mix_triton`, the path the candidate takes from 32 tokens on
(N ≥ 7 with MTP-4, and every prefill), was timed on a CMP 170HX on both
stacks of the day: **faster than the unfused path production runs**
(9.0–12.1 against 9.8–13.3 µs a layer call at 35–80 tokens, 54 against 103
at 512) and **bit-identical to it** at every length tried (5…8,192 tokens).
The whole op is 0.3–0.6 ms of a step, while the candidate's step at N=6 is
about 7 ms the slower (39.6 against 32.5 ms): the parallel loss and the
likelihood movement are not from this kernel. What is left is the host path
of a step; its reading — py-spy on the three workers and the step's time
against N on both stacks — is offer 46 and needs a window. Production's half
of that curve is taken: 17.4–17.8 ms a step at one request, 26–29 ms at six
to eight. Built from the trial's lesson 15: `scripts/prod-refs.sh` — the
window's four probes on the production that is back, run by the window
itself after its restore (live on production at 23:48, 95 s: the Hermes
probe's right call 96 of 120, with 86 twice before it — production's own
spread is 72–80 % against the candidate's 40–48 %). Record:
[`runs/hc-triton-sm80-20261210.txt`](runs/hc-triton-sm80-20261210.txt).
**Where the candidate loses: the hand-off between the stages (offer 46, the py-spy window of 2026-12-11, 00:11–00:59 MSK, 19 minutes of downtime in two windows)**
— the first window (6 min 19 s) was lost to a config of mine that was never gated: the yml named for the next trial kept `retention 17280`, which the new base refuses for a Mamba hybrid. With the gated `…-a1-rnull-idx.yml` the candidate was measured against production on both sides of the window. **In a mixed step — a cold 139k-token prompt beside six decoders — the candidate's stages wait for each other 200 and 224 ms a step (production: 30 and 51), and its first stage waits 197 ms at its one stream sync (production: 18): the step takes 413 ms against 281, the prompt 29.6 s against 15.5.** In pure decode the same hand-off costs 5–9 ms a step at four to six streams in the candidate's slow regime, and nothing at one. No stage's host work is larger on the candidate; its draft path is 3–4 ms a step the lighter. The place to fix is how the port hands the fork's int8 hop to upstream's new transport (send at the end of the step, a blocking receive, `wait_sends`) — offer 49, not yet proven by an experiment. Production was verified after both windows: logprobs byte-identical to the baseline arm's, the step curve before and after within 1.8 ms. The window's wrapper now refuses to stop production without the two gates passed on the very yml. Record: [`runs/pyspy-window-20261211.txt`](runs/pyspy-window-20261211.txt).
**The hand-off found and fixed (offer 49, 2026-12-11, 01:05–03:00 MSK, 31 minutes of downtime in three windows)**
— the GPU trace of the candidate showed its first stage sitting in the stream sync for 108–111 ms of every mixed step, waiting for a ring broadcast that cannot end before the second stage posts the same slot: between `f8d35134` and `a7969e711d` upstream began to defer the sampled-token receive of a non-last rank to the end of step T+pp_size−1 (`PPHandler.receive`), and the fork's first stage syncs its stream at the start of each step — so the pipeline ran two stages wide. **The fix is five lines: post the receive at once on every transport, as production's base does** (branch `jump/fix49-pp-recv-post-at-once`, `72d3dddcf9` on top of the trial tree; 14 of 14 tests pass on it, 3 of them fail without it). With it **a cold 139k-token prompt beside six decoders takes 16.2–16.6 s against 29.6** (production 14.9–15.8 over seven readings), beside eight 15.05–15.48 against 24.0 (production 15.0–15.6); the twelve lane points lie inside production's spread or below it (code at six: 33.4 against 42.3 ms a step without the fix); the trace of the fixed tree shows the three stages at once and an empty sync. Production verified after every window (logprobs identical in every band, storms 14.9–15.8 s). The fix belongs to the fork's increment from now on and has to be carried onto every next base. (Withdrawn at 07:05 MSK the same morning, by the trial below; restored at 09:45 by offer 54.) Left for a word: the full trial on the fix tree with the gated config `…-a1-rnull-idx.yml` (prepared as `trial49.sh`), and the 0.5–0.9 s that remain on the storm beside six. Record: [`runs/offer49-20261211.txt`](runs/offer49-20261211.txt); the patch: [`runs/offer49-20261211/fix49.patch`](runs/offer49-20261211/fix49.patch).
**The full trial on the fix tree — not switchable (offer 50, 2026-12-11, 05:53–06:58 MSK, 24 minutes of downtime)**
([`runs/trial49-20261211.txt`](runs/trial49-20261211.txt)), on «Делай все что надо. Чтоб к 9 утра был готовый для работы сервер» and «Если новая база даёт улучшения то можно переключить. Но это по тестам надо смотреть, чтоб не было регрессии»: `a7969e711d` + #69899 + the fork with the hand-off fix, the gated config `…-a1-rnull-idx.yml`, measured end to end against the baseline arm of 12-10. **The improvements are real** — the draft acceptance at T=0 64.6 → 71.0 %, solo decode +1.6…+4.5 %, the battery's N=6 +2.2 %, the grown-tail TTFT on a cached prefix 2–7 % shorter at every tail, the parallel agent turns at N=8 from −19 % to −5.3 %, recall FIRST/LAST 6/6 — **and two regressions stop the switch** (a third was written down with them and taken back by offer 54): the sd_bench N=8 aggregate −5.9 % (the same mean as without the fix, on another boot); the likelihood of code and prose under the floor with the gated config (−0.0119 and −0.0127 nat/token against −0.010; Russian −0.0026 holds); and **greedy ×2 not byte-identical on the candidate** in the arm's first battery (1188 against 1136 bytes; the baseline arm, and production three times over by hand: identical). That one is not explained — and it is not a shown regression either: offer 54 (next paragraph) found production answering the same greedy request another way beside other requests, and the same arm's second battery identical. **The fix's standing, withdrawn at first, stands again.** The storm beside six decoders, taken for a fourth regression at first, is none: production's own next draw was 16.69 s (its eight passes of the night and morning: 14.9–16.69). Production came back at 06:57:42 and is itself (logprobs bit-identical on four corpora, greedy ×2 identical, the probes and the lanes where the night left them). Three of mine on the way, in the record: the guard started was the first version of 12-10 (it cannot read the driver's marks), the watcher of the kept window had the same defect behind a mock fed un-stamped lines, and the hand script that was to take the four probes made no directory for them — the Hermes probes on the gated config were taken in offer 54's windows instead. The kit is corrected and mocked on the stamped format (red, then green); `guard49.sh` starts the fixed guard by path and sha.
**Offer 54: greedy ×2 — the fix cleared; a greedy answer depends on who decodes beside it, on production too (2026-12-11, 08:56–09:22 MSK, 22 minutes of downtime in two windows)**
([`runs/offer54-20261211.txt`](runs/offer54-20261211.txt)), on «Делай сейчас»: two boots of the candidate of the new base with the gated config — the fix tree and the tree without the fix — each probed with `greedy-check.py` (14 pairs alone: the battery's task, fresh 4k-token prompts cold and cached, two cache salts, a short prompt), `greedy-under-load.py` and the four probes. **Alone, both trees answer the same greedy request identically 14 times out of 14 (1136 bytes); beside other requests the answer changes on both** (window A, by hand beside the probes: 4 pairs of 8 differ; window B: the first pair under six streams). So the fix is not the cause, and its standing stands again. An interim reading of mine — "the new base's decode became batch-dependent, production's did not" — was told to the user at 09:17 and withdrawn at 09:36: **the control on production gave 5 differing pairs out of 5 beside six decoding streams, and 6 identical pairs out of 6 alone.** The stack is not batch-invariant on the old base either; the rule's greedy line asks an idle server, so it never saw this. The trial's "greedy ×2 not byte-identical" (1188 against 1136) is therefore not a shown regression: the same arm's second standard battery, 06:44:58, gave 1136 against 1136, and the lone answer was 1136 bytes on 28 of 28 pairs since; that one answer is unexplained (offer 55: one decode layer's ops in a side container, the same row alone and in a batch of thirty, bit for bit). **A finding of the four probes, the same on both trees:** the candidate's Hermes tool call is right in 49 of 120 (41 %; it repeats the earlier city 56 times) where production's is right in 84 of 120 (70 %), while in raw completions, with the start of the call supplied, the two are equal — the loss sits in the path through the tools; the base and the gated config are not told apart by it. Two leads closed by reading the code: the SM80 skinny GEMM of the new base's head commit matches no shape of our model, and the fork's canonical Marlin order is active on the candidate. `greedy-under-load.py` is corrected after the windows (its first version stopped at the first differing pair) and mocked on a stand-in server (29 checks, red with the old break). Production was back at 09:21:58 and verified by 09:31:40 (logprobs identical in every band, the probes and the storm where production has them). New: [`greedy-check.py`](runs/pyspy-window-20261211/greedy-check.py), [`greedy-under-load.py`](runs/pyspy-window-20261211/greedy-under-load.py), the `POST49` knob of `w49.sh`.
**The host's kernel 7.0.14-33-z2p: built from the wrong commit, refused by its gate (2026-12-11, 10:00–11:40 MSK, nothing changed on the host)**
([`runs/host-kernel-gate-20261211.txt`](runs/host-kernel-gate-20261211.txt)), on «Перегружал сервер чтоб ядро обновилось, и посмотри что там есть из нового»: nothing had been rebooted — the host up since 12-09 18:51 on 7.0.14-32-z2p, production's container since 09:18:37, health 200. The nightly pass had built the twin 7.0.14-33-z2p (31 minutes) and its own pre-reboot gate refused it (`sata_inic162x.ko` in the running kernel's initrd, not in the twin's); both kernels of 7.0.14-33 are parked, GRUB stays on 32-z2p, and a plain reboot would come back on it. **The box needs no such driver** (the root on NVMe, ASMedia SATA controllers on `ahci`, no Initio device). **The cause:** the engine's `release_commit()` takes the newest commit of pve-kernel's master that builds release 33 — master's head of 12-09, where Proxmox had already moved to the kernel source Ubuntu-7.0.0-51.51 for the next release; in that source the driver does not exist. The stock 33 was released on 12-06 from the previous source (d28b7c099). So the twin is master's state under the name of 33. My explanation of 10:05 (the base config) and the first option of 10:13 (the twin on the stock's config) were wrong; corrected in the record. The fix belongs to the engine — the twin keeps the kernel source of its release — and the way is the user's call; the finding is in the kit's repository too (`cmp-170hx-driver-fuse`, `docs/host-kernel-20261211.md`). **Upstream at 10:02:** the nightly unchanged (a7969e711d), main +96 commits, the fork's increment in conflict in six files — port by hand; nothing started.
**Prepared without the GPU: the fork on the nightly b940971320, checked statically (2026-12-11, 12:40–15:10 MSK, nothing rolled out)**
([`runs/prepared-no-gpu-20261211.txt`](runs/prepared-no-gpu-20261211.txt)), on «подготваливай все пока что без раскатки на GPU т.к. сервер запущен»: the fork's increment, with the hand-off fix in it, ported onto the nightly `b940971320` (517 commits past production's base) — `on-main-b940971320-20261211.diff`, 59 files, +7067/−191, no conflict; it applies to a clean tree of the nightly and all 59 Python files compile. **Three checks that need no GPU** ([`scripts/port-checks/`](scripts/port-checks/), self-test of 31 checks) read what `py_compile` cannot — names, signatures and knobs upstream changed: on this port 147 names and 0 missing, 184 calls + 61 overrides + 6 `super()` resolved and 0 suspects, 6 changed and 3 removed upstream signatures with one new upstream call (valid). The six files both sides had changed were read by meaning. Prepared as well and not rolled out: the engine fix for the host's kernel (the kit's repository, main `e907011` — the twin keeps the release's kernel source; not installed on the host), offer 52's upstream text as a draft (each number looked up in the record), and offer 55's probe `gpu_batch_shape_invariance.py` (does a row's result depend on the rows beside it; self-tested on a CPU, not run on a GPU). **What waits for the word:** `install.sh` for the engine, the rig's half of the port (`upstream-run.sh --diff …`, about 1.5 h beside production, the QSA warm check on GPU 1 at its end), the trial with the server down, the probe's minute on GPU 1, sending the text.

**The server-down trial of the nightly 44d15cc43d + the hand port — not switchable (2026-12-14, 16:34–21:15 MSK; the server down 19:09–20:33, 25 minutes)**
([`runs/trial-44d1-20261214.txt`](runs/trial-44d1-20261214.txt)), on «да затягивай новое проанализируй и погнали. сервер можно трогать»: `44d15cc43d` (638 commits past production's base) + the fork's increment as one hand port (`5b7ad70648`), the gated config `…-a1-rnull-idx.yml`. The whole chain ran unattended — the guard, the trial, the kept window (the storm draws, four probes, `bi_probe.py`), the restore by the guard, the post pass — 95 minutes, production back at 20:32:45. **The likelihood fails as on 12-10 and 12-11:** code −0.01194 and prose −0.01272 nat/token, and the candidate's files are byte-identical to the candidate of 12-11's — the 500 commits since `a7969e711d` moved nothing; the loss was made between `f8d35134` and `a7969e711d`, in bands 50,000–150,000 of the code corpus. The Hermes probe through the parser: 64 Paris of 120 against production's 84–96. **What moved:** the sd_bench N=8 mean is above production's for the first time (1088.6 → 1112.6 tok/s, +2.2 %) — and production's own eleven arms span 1065–1189 from boot to boot, so the −5.9 % of the two nights before was read against its fastest boot; the acceptance at T=0 64.6 → 71.0 %, solo decode +2 to +5 %, the battery's N=6 +6.5 %. Three findings around the lines: the fork's small-M dispatch test was red on the port (5 of 27 — the adaptation of 12-11 never reached the increment; carried onto the tree, 27 passed beside production); the cached turn's +21 % is the tokenization cache's self-check of a fresh boot's first 400 hits, which a warm boot no longer pays — not a port defect; the post pass ran `bi_probe.py` without the key under rc=0 (fixed; its rc carries every step's).

**The likelihood loss of every new base is one upstream commit — #72079's `hc_combine_norm` (2026-12-15, 02:03–03:25 MSK; the server down 02:30–02:39 and 02:54–03:05, 19 minutes in two windows)** ([`runs/night-20261215.txt`](runs/night-20261215.txt)), on «можешь делать дальше что надо т.е. можешь проверить что подойдет и использовать на максимум сервер т.к. ночью нет нагрузки». Read first without a GPU: the fork's increment carries the same changed lines on production's base and on the candidate's in 53 of 58 files (the five others are two tests, the small-M arm upstream took over in #72822, the draft head's loading and a docstring), so the port lost nothing that touches the target's numbers and the loss was upstream's; of upstream's commits in the model's directory between the bases one changes what every position computes — f279912524, PR #72079 (merged 12-05 21:40 MSK): the sum of squares of `hc_combine_norm` went from tiles of 512 with a two-level sum to one tile per stream, another association of one FP32 reduction. The test: the 12-14 candidate with that one commit reverted (the tree `jump/w62-r1`, 98b875ffae) in the candidate's image with the gated config, each window `scripts/second-boot.sh` under the fixed guard with the whole post pass after the restore (`runs/night-20261215/w62.sh`, mock `tests/w62-mock-test.sh`, 85 checks). **With production's kernel the new base computes production's teacher-forced numbers:** `ru` byte for byte, prose to the last bits, the code corpus byte for byte — all 673,266 positions — where the candidate read −0.062 and −0.072 nat/token in the bands 50,000–150,000; and the KV pool is production's again (8,515,558 tokens against the candidate's 8,278,144: the 2.8 % attributed to the new image on 12-14 went with this commit too). The kernel bench beside production (`hc_norm_bench.py`: this model's shapes, 4 × 640, BF16, against float64; `runs/night-20261215/data/normbench.txt`) reads the two kernels as equally accurate — 0.002–0.004 % of the outputs not the correctly rounded float64 result in both (892 against 880 of 20,971,520 at 8,192 rows), both a little better than a plain float32 computation — so the loss is a chaotic realization of rounding, not a precision defect; and the call of production's kernel reads faster here (60–66 µs against 66–79 at up to 1,024 rows, equal at 8,192: a launch-overhead reading at idle clocks, for the arm to confirm), so keeping it costs nothing this bench can see. A second thing, read and not explained: in the first window the first run of the code corpus on the fresh boot took 16 s longer and, bit-identical through position 331,776, differed at 99 % of the positions after it (|d| 0.05–0.09 nat a position, 9,057 top-1 flips; the second run was production's file); in the second window four deep runs on the same tree were all the steady state — a stall and a step boundary drawn elsewhere, once; a deep run's first reading is read twice from now on. Production untouched (the same image, tree, launcher and config as before the night; its post pass after each window at 0 failed). **Offer 64:** carry production's kernel through the next base move (the revert of f279912524 re-applied in the hand port; the kernel is upstream's perf change, so the fix tree's speed is the trial's to measure). **Offer 65:** what drew that step boundary at 331,776 and cost 16 s.

**The server-down trial of the fix tree — not switchable: the Hermes line is not the kernel's (2026-12-15, 04:17–06:11 MSK; the server down 04:18–04:45 and 05:52–05:56, 31 minutes)** ([`runs/trial-64-20261215.txt`](runs/trial-64-20261215.txt)), on «все делай без вопросов. У тебя до 9 утра время чтоб сделать все что надо». The candidate: the nightly 44d15cc43d + the hand port + the revert of #72079 + a guard test for it, as one commit (`jump/trial-64` 8315dd3703; its increment as one diff — 61 files, +7129/−238 — sits in `patches/trial-64-increment-20261215.diff`, not committed: the pre-commit hook reads the 20-character function name `_qwen3_tool_key_body` after `key = ` as a secret, as in the diffs of 12-05 and 12-06); the rule written at 03:52, before any number. A pre-flight beside production caught the guard itself: on a GPU a `@triton.jit` kernel is a `JITFunction` and `inspect.getsource` fails on it — green in CPU-only side containers an hour earlier, 1 failed of 28 in the GPU container on a correct tree; the guard now reads through `.fn` and was read both ways on the GPU. **In the trial the suites hold** (28 passed; every fork file green), **the boot holds: the KV pool 8,515,558 tokens, production's, against the 12-14 candidate's 8,278,144, the likelihood holds** — Russian and the code corpus byte for byte against the baseline arm, prose with no flip — **and greedy holds.** **The Hermes probe fails: 42 Paris of 120 against production's 83, with production's model function under teacher forcing and production's sampling parameters.** The sampled answers of every candidate since 12-10 are not production's, and the revert of #72079 does not carry them: what differs lies in the decode path (the drafter changed with the base — the acceptance at T=0 +6.6 points with the same target — or the verify kernels), to be separated by a boot with speculative decoding off (offer 69). The speed lines were not a reading: the host's own `host-update` built a kernel under the candidate's whole battery (04:36–05:09, the load average 37–50; its reboot-when-quiet check does not know a trial chain — offer 67), and ended in its gate's failure, no reboot. The chain ran unattended to its end and the guard restored production at 05:56:43; from 04:57 to 09:59 the rig could not be reached from the workstation (the onboard NIC flapped twice under the build; the host stayed up), and two reports of that morning said production was down when it was up — lesson 91: unreachable is not down. Offers 64 answered; 67–71 open.

**After the verdict: production's decode is not its prefill (2026-12-15, 10:25–11:40 MSK; the server not touched)** (the section after the verdict in [`runs/trial-64-20261215.txt`](runs/trial-64-20261215.txt)). The Hermes prompt is the same on every boot — 462 tokens, the same tail — and the kernel commits between the two bases that act at decode sizes on SM80 are off on this model's shapes (#72080 asks for a weight width divisible by 1024 and the hidden size is 2560; #73057's plans are the shapes of Qwen4-35B-A3B; #73459's fused QSA prepare needs capability 89) or already in production (#72822's small-M kernel, which production's fork dispatches up to 16 tokens — 17 to 31 is the one dispatch that differs). A new probe, **`scripts/probes/decode-consistency.py`**, reads the next-token distributions along a greedy continuation twice on one boot — as decoded and teacher-forced — and the same sixteen positions of the Hermes prompt by prefill chunks of 1 to 64 tokens. On production: decoded against teacher-forced a mean of 0.02 nat over 444 tokens, the largest 0.41, five argmax flips; 34 of the 64 chunk readings move by more than 0.01, the largest 4.24, six flips; a hit in the prefix cache changes a greedy answer. **The teacher-forced gate reads one of the functions the server computes, and generation runs the others** — which is how a candidate can equal production on that gate and sample another model's answers. The window that tells the two apart is prepared, `runs/diag-65-20261215/`: the wrapper of the night's two windows, the fix tree booted as it is for about 18 minutes, five probes, its gates passed on the very config and tree; it waits for a word (offer 69). Offer 72: the gates of a trial read the shapes generation runs at.

**The diagnostic window of the fix tree — its short steps compute another function than production's (2026-12-15, 11:34–12:00 MSK; the server down 11:34:19–11:44:17, 9 min 58 s)** ([`runs/diag-65-20261215.txt`](runs/diag-65-20261215.txt)), on «делай». The kit `runs/diag-65-20261215/` ran as built: the fix tree booted as it is, five probes, production back, a clean post pass (0 steps failed or not run; the step time within −17.4 %…+1.5 % of the pass before). **By the rule written before the numbers it is the first branch — the target changed with the base, not the speculative step** (a chunk after a cached prefix is a prefill step, nothing is drafted in it, and it is there that the two servers part). The readings correct the rule's wording: it is the target's **short prefill steps** that changed, and no chunk size names a kernel. In one step of a whole prompt (462, 464, 480 tokens) the two servers are the same bit for bit — 19 of 19 and 24 of 24 readings; in a short step (2 to 64 tokens: a prompt's tail, a chunk after a cached prefix) the candidate computes others wherever the reading is not already certain — 6 of 9 and 12 of 40 readings, the largest 8.05 (an argmax flip); of the 64 chunk readings 30 differ by more than 0.01, 23 by more than 0.05, the largest 2.50. The Hermes line as a conversation meets it: on the candidate the same prompt asked a second time — its units cached, as every later turn is — answers the previous call (`Rome`, `fahrenheit`; 23 tokens) where production answers Paris in celsius; Hermes raw 117/39/36/8 against 128/37/21/14, through the parser 43-74-3 against 83-37-0. **Not switchable; the kernel is not yet named.** The Marlin MoE path is the same code on both trees; the GDN layer's FlashInfer prefill, ReplaySSM and batch invariance are off on production's path (Triton/FLA); what is on and differs is to be read or measured kernel by kernel — offers 73–75. With it: `runs/diag-65-20261215/read65.sh` (a window's marks, probes and post pass; `collect` packs the evidence — 18 files here) and `tests/read65-mock-test.sh` (31 checks); `chunk_plan_rule.py` no longer prints a phantom tail after a prompt read in one step (`tests/chunk-plan-mock-test.sh`, 25 checks). Lessons 92–93: a reader is written against the real file and its mock fed the real lines before the first use; what is to be read from a candidate's engine is copied before the restore.

Everything below is the first move (2026-11-29) unless it says otherwise.

The pinned base (`7d0b4e57`) was seven weeks and three minor versions old
(3,317 commits behind), and nothing from upstream cherry-picks onto it one by
one — the rebase dry-run of 2026-11-27
([`runs/rebase-dryrun-rc0-20261127.txt`](runs/rebase-dryrun-rc0-20261127.txt))
counted the conflicts, so the whole fork was re-ported instead. Target:
`main@70b67cf805`, the commit of the newest nightly image, with the
decode-resume fix `#70068` that `v0.34.1rc0` lacks.

**Where it lives.** In the fork repo on CT 101 (the production checkout of the
old stack is not touched), one branch per feature, merged `--no-ff`:
`jump/base` is upstream; the line of that base — `jump/develop-70b67cf8` @
`9031ecf54f`, named `jump/develop` until 2026-12-05 — is base + 19 feature
branches (64 files, +7,786/−1,974), checked out in a second worktree,
`/root/src/vllm-jump/develop`. Its content on GitHub is one diff:
**[`patches/jump-increment-20261129.diff`](patches/jump-increment-20261129.diff)**
(verified 2026-11-29 against the CT 101 tree and the workstation mirror;
regenerated 2026-11-30 twice — for the canonical token order and for upstream
#58449 — and 2026-12-01 for the #70750 kernel and 2026-12-02 for the #52905
conv fix and the #61217 parser rule and 2026-12-03 for the #66792 sampler
kernel and 2026-12-04 for the #71642 CoW copy fix, each time re-checked on a
pristine `70b67cf805`; the six patches that
came from upstream are also kept on their own:
[`patches/upstream-58449-qsa-draft-meta.diff`](patches/upstream-58449-qsa-draft-meta.diff),
[`patches/upstream-70750-hc-small-m-sm80.diff`](patches/upstream-70750-hc-small-m-sm80.diff)
— upstream's kernel file verbatim plus our sm80 dispatch and tests — and
[`patches/upstream-52905-gdn-conv-fp32.diff`](patches/upstream-52905-gdn-conv-fp32.diff)
— that PR's diff as it is — and
[`patches/upstream-61217-parser-skipped-span.diff`](patches/upstream-61217-parser-skipped-span.diff)
— that PR's diff plus our chain canaries — and
[`patches/upstream-66792-sampler-exact.diff`](patches/upstream-66792-sampler-exact.diff)
— our port of that PR onto this base: 14 files as they are, the kernel file
whole (its sha equals upstream's post-image), the cpu.py/xpu.py hunks dropped
as no-ops at the base) and
[`patches/upstream-71642-cow-runs.diff`](patches/upstream-71642-cow-runs.diff)
— the issue's stride-sorted merge of the copy runs plus our property tests — and our own changes on their own too: [`patches/ple-mmap-row-reader.diff`](patches/ple-mmap-row-reader.diff),
the PLE disk-offload reader of branch `jump/feat/ple-mmap-reader` (tests
first; reader v2, the branch head and what production runs since 16:27 MSK — v3 was tried 17:34–18:09 MSK, rolled back and taken off the branch; its diff is kept with the record, §9.18).

**How it serves.** The launcher
[`scripts/run-qwen38fn-jump.sh`](scripts/run-qwen38fn-jump.sh) binds every
`vllm/` file the fork changes against its base over the image — 29 over
`vllm-jump-test:f8d35134` since 2026-12-05, 33 over `vllm-jump-test:70b67cf8`
before (27 fork files + the six of the #66792 port) — and reads that list
from git, so a base move cannot leave a new fork file unbound. The image is
the nightly of that commit plus the tests' own imports — no other version
differs. Nothing is rebuilt. The launcher sets `VLLM_PARSER_SKIP_WITHOUT_TOOLS=1` and
`VLLM_MARLIN_MOE_CANONICAL_ORDER=1` (see below).

**What is carried** (branch → what it does → origin):

| Branch | What it carries | Origin |
|---|---|---|
| `ngram-mtp` | n-gram lookup in front of MTP on upstream's `SpeculatorConfig` architecture | vllm#60615 |
| `pp-int8-hop` | int8 PP pipeline handoff | [g4bwy](https://github.com/g4bwy/qwen3.8-flash-next-cmp-170hx) patch 0006 |
| `w4a16-draft-head` | the MTP draft's own W4A16 `lm_head` | [AlexBrandes/vllm](https://github.com/AlexBrandes/vllm) 14457f89 |
| `router-fp32` | FP32 router logits + the draft's QSA KV-scale mapping | [Morrowmake](https://github.com/Morrowmake/vllm-cmp170hx) precision switches |
| `qsa-tiefix` | canonical top-k for the QSA indexer | Morrowmake |
| `fn12-prefill` | bounded prefill beside running decodes | AlexBrandes/vllm 31208d20 |
| `parser-hardening` | tool-parser hardening | inordic patches 24–26 |
| `hermes-json` | hermes-style JSON tool bodies recovered as call arguments | vllm#67164 |
| `no-tools` | tools-less requests skip the tool parser — a switch (`VLLM_PARSER_SKIP_WITHOUT_TOOLS`), see below | vllm#67427 |
| `block-pool-promotion-guard` | tolerant hash promotion (the assert behind the 2026-11-04 engine crash is still upstream) | own |
| `stand-tests` | the rig's own tests | own |
| `marlin-moe-order` | canonical token order inside every expert for the Marlin MoE kernel — for every buffer length since 2026-12-06 — bit-reproducible temp=0 for a lone request (`VLLM_MARLIN_MOE_CANONICAL_ORDER=1`) | own (§9.13) |
| `qsa-draft-meta` | the MTP drafter updates its QSA side-cache metadata in place instead of rebuilding it on the host | upstream #58449 (§9.14) — upstream's own on `f8d35134`, off the fork since 2026-12-05 (the branch stays on the previous line) |
| `hc-small-m-sm80` | upstream's fused small-M HC up-projection + gate mix dispatched on sm80 for M ≤ 16 | upstream #70750's kernel + our capability-80 dispatch (§9.15) |
| `gdn-conv-fp32` | the Triton causal conv kernels multiply in fp32 (decode, MTP rows, mixed prefill chunks) | upstream #52905 as it is (§9.16) |
| `parser-skipped-span` | a non-tool marker inside a skipped tool span (a `</think>` quoted in an argument) is forwarded to the tool pass instead of firing its reasoning transition | upstream #61217 as it is + our chain canaries (§9.17) |
| `ple-mmap-reader` | the disk-offload PLE reader gathers its rows from mappings of the shard files instead of two syscalls per row: one take per contiguous run of shards for any batch size, numpy index maths, a sampled page-cache check; a cold shard keeps upstream's read-ahead hint. In production since 2026-12-03 16:27 MSK as reader v2 (the first version, 13:27–16:23 MSK, cost decode ~3 % and a 1 s check every 30 s): outputs bit-identical, decode 1–2 % above the old reader, prefill −27 % on text the process has read before. Reader v3 (the pages mapped in the background) served 17:34–18:09 MSK and was rolled back: never-read text prefilled at the warm speed (7.40 s against 7.86–8.63 s) and its prefill logprobs were bit-identical to v2's, but decode did not gain and that boot's greedy texts differed in three of four tasks; it was taken off the branch on the user's word (its diff stays with the record) | own (§9.18) |
| `sampler-exact` | upstream's exact Triton top-k/top-p kernel (exactly k, the top-p mass exact to FP32 rounding, ties by the lowest token id) replaces the Qrita pivot/Gaussian approximation on the verification rows of every sampling request; the kernel is 3–9× cheaper (microbench), the step time unchanged within noise; in production since 2026-12-03 22:36 MSK | upstream #66792 ported onto this base (§9.19) — in main since 2026-12-05: off the fork (the branch stays on the previous line) |
| `cow-runs` | `_block_copy_runs` merges the dimensions of a block copy in memory order: one run per LBNHC page instead of 3,456, so the partial-prefix-hit copy-on-write drops from ~11.6 ms to 0.19 ms of GPU time per request (61×, bench at the rig's own geometry); outputs bit-identical, step time unchanged; in production since 2026-12-04 01:41 MSK | upstream issue #71642's fix + our tests (§9.20) |
| `qwen4-parser` | `Qwen4Parser` — new on main `f8d35134` — builds on this fork's `qwen3_config`, which has no bare `<function=` fallback left to drop: the stock constructor raised KeyError, the transition is now dropped only when present (with its test) | own (2026-12-05) |
| `parser-tool-key` | a JSON body written as `{"<tool>": {...}}` — the tool's name as the only key, the arguments as the object under it — is a call to that tool (an exact offered-tool match; `{"name": …, "arguments": …, "<tool>": …}` stays the canonical call; nothing without offered tools); ; a `</tool_call>` the model spells out as text stays out of the JSON body, where it cut the streamed arguments; and the spellings around the body are taken too — a `>` glued to the name, the canonical body nested under the key (exactly that shape), markup written into the call after the closed object, a missing closing brace supplied at the end of a call when markup follows it. In production since 2026-12-05 19:14 MSK | own (2026-12-05) |
| `parser-trailing-content` | in a non-stream answer the text a model writes after a tool call and between two calls is kept, as in streaming — the engine's single-pass parse takes what `_events_to_delta` deferred after a tool event; upstream PR #72084's commit whole (its per-parser hooks in inkling, llama_json, plamo3 included). In production since 2026-12-05 21:03 MSK | upstream #72084 as it is, before its merge (2026-12-05) |
| `hc-triton-sm8x` | on SM8x a hyperconnection layer's up projection and gate mix run as one Triton kernel (upstream #66791's) from 32 tokens; up to 16 tokens the fork's small-M CuTe kernel stays, 17 to 31 run unfused. Bitwise with the unfused path at every token count and layout measured; cheaper per call (12.0 → 10.3 µs in a CUDA graph at 40 tokens). In production since 2026-12-05 22:40 MSK | upstream #71906 as it is, before the base move (2026-12-05) |

**Not carried — upstream has it now:** sm80 fp8 KV, PLE under PP, prefill
checkpoints, GDN fusion, PLE staging (`engram-config: {disk_offload: true}`
reads the table straight from the checkpoint files instead), and the fork's
`decode-boundary-states`: upstream's `#67053` + `#70068` do the same, pinned
by tests in the rig's geometry.

**Two things that changed on the way.** The tools-less guard contradicts 175
upstream tests (a request with no tools still parses tool markup; `vllm#67427`
is open), so it became a switch — off upstream, on in the launcher. The int8
PP handoff had been missed by the dry-run (it lives inside the DFlash commit);
the port audit went by the launcher's knobs instead.

**How it was verified** (details: the prep in
[`runs/base-jump-prep-20261128.txt`](runs/base-jump-prep-20261128.txt), the GPU
trial in [`runs/base-jump-trial-20261129.txt`](runs/base-jump-trial-20261129.txt),
the second look and the switch in
[`runs/base-jump-switch-20261129.txt`](runs/base-jump-switch-20261129.txt)):

- **CPU, offline** (workstation and CT 101 alike, Triton kernels through the
  interpreter): 8 test suites, zero new failing test ids vs the stock tree
  (parser 7794 → 7827, core-cache 733 → 745, sched 376, spec 191 → 204,
  qwen4_exp 93 → 135, config equal; plus 106 fork tests and 36 interpreter
  tests). The production config builds on the new base
  (`scripts/jump-config-check.py`): one key gone (`mamba-cache-mode`),
  everything else accepted, the speculator comes out as
  `NgramMTPSpeculatorConfig`.
- **GPU trial** (2026-11-29, 58 min unattended): first boot in 6 min, 0
  Traceback, same block-1728 KV groups, pool 0.5% smaller. Against production:
  prefill 2.4–3.4× faster (turn TTFT −46…−58 %; cold 200k 39.6 → 11.8 s; 1M
  wall 199.6 → 67.9 s), decode solo +1…+19 %, concurrent within noise. Quality
  gates equal: needles 18/18, recall gate passed on both stacks, logprob gate
  inside the old stack's own noise, greedy ×2 byte-identical in that run
  (§9.13).
- **The second look** before the switch: the deep check (§7) and
  teacher-forced logprobs by band (673k tokens of code, 68k prose, 16k Russian,
  each stack twice for its own noise) — everything inside each stack's own
  band; the port's math and the tool parser diffed function by function:
  identical. Three things that looked wrong were not (a tool the request did
  not offer, chaotic positions at a prefix boundary, an autowarm-watcher race —
  fixed with an offline unit test). Switched 2026-11-29 10:43:47Z. Where the
  prefill speed-up comes from: during a long prefill the old stack's GPUs sit
  at 26–72 % busy while a worker burns 160 % CPU; the new base keeps two of
  three cards at 97–100 %.

## 5. The old stack: rollback and the DFlash lane

Fork branch `decode-boundary-states` @ `7ef71fbc98` in CT 101's
`/root/src/vllm-sm80`: pinned upstream `7d0b4e57` + the fork line (`dflash2-pool`
@ `f010ce5415` + 31 commits) + the decode-boundary patch. The launcher
[`scripts/run-qwen38fn.sh`](scripts/run-qwen38fn.sh) (byte-identical to the
rig's) bind-mounts the fork files over the pinned nightly image
`vllm-sm80:q38fn` — nothing is rebuilt. The branch exists only on CT 101; its
content on GitHub is one diff:
**[`patches/fork-increment-20261128.diff`](patches/fork-increment-20261128.diff)**
(base `7d0b4e57` → `7ef71fbc98`, 48 files, +4,209/−259, decode-boundary
included; that patch also stands alone as
[`patches/decode-boundary-states.diff`](patches/decode-boundary-states.diff)).
Proven on 2026-11-28: the diff applies to a pristine export of the base and
reproduces all 48 production files byte for byte.

### Old-stack patches

| Date | Patch | What it does |
|---|---|---|
| 10-24 | `mtp-weights-remap.diff` | the checkpoint's QSA KV scales crashed AutoWeightsLoader (`X.k_scale` rewritten to `X.attn.k_scale`, QSAAttention has no `attn` child); k/v → the owner's buffers, q_scale dropped |
| 10-24 | `ple-fp8-staging.diff` | PLE staging was hardcoded to 320-byte BF16 rows; the fp8 table has 160-byte rows → crash on the first warmup. Buffer size from the table dtype; a cudagraph-capturable fp8→bf16 dequant view in forward |
| 10-24 | `qsa-topk-tiefix.diff` | canonical QSA top-k (Morrowmake port): exact score ties at the k-th boundary were resolved by atomic arrival order — the readable block set depended on timing (8/8 rows changed across 30 calls); ties → lower indices + the row sorted in the same kernel. Knobs `QSA_CANONICAL` / `QSA_SORTED` (on); ON is faster (better KV read locality) |
| 10-24 | `qwen4-precision.diff` | Morrowmake precision switches: **FP32 router logits ON** (fewer exact ties at top-10, routing closer to the reference); per-stream MTP norm **OFF** (acceptance 48.4% — the draft is calibrated with the flat norm) |
| 10-28 | `pp-int8-hop.diff` | int8 PP handoff (g4bwy 0006, `PP_INT8_HOP=1`): cold 120K prefill +15–21%, decode unchanged, pool +13K |
| 10-28 | `mtp-draft-head-w4a16.diff` | the draft keeps a W4A16 GPTQ-Marlin `lm_head` built from this checkpoint (`scripts/quantize_lm_head.py`): ~0.95 GiB less weight read per draft step, acceptance unchanged |
| 10-28 | `fn12-bounded-prefill.diff` | bounded prefill beside running decodes (`MIXED_PREFILL_CHUNK=864`, AlexBrandes 31208d20): decode stalls >1 s during a concurrent 120K prefill 37–38 → 0 (max gap 1.19 → 0.75 s) at +10% prefill TTFT; 512 and 1024 measured and rejected |
| 10-30 | `pp-head-missing.diff` | non-last PP stages build `PPMissingLayer` instead of a dead BF16 `lm_head`: −1.17 GiB on each of PP0/PP1, faster checkpoint load |
| 10-30 | `ple-prefill-checkpoints.diff` | the PLE / short-conv groups export their state at prefill checkpoints — the machinery the prefix cache reuses on this hybrid |
| 11-01 | `qwen4exp-dflash2-target.diff` | the DFlash 2 lane (below) |
| 11-03 | `prefix-replay-depth.diff` | port of vllm#52244: the first replay of a just-cached prompt hit only 50–92 % of its depth (a hard 5,184-token ceiling); after — 100 % on the first replay at every probe size |
| 11-03 | `prefix-replay-cow-fix.diff` | **engine crash #1** (once in ~6 h under replay traffic): the producer-side copy-on-write assert; now both identities are checked before any mutation and an unproven hash is retracted — never fatal |
| 11-04 | `hash-promote-fix.diff` | **engine crash #2** (once in ~20 h): hash promotion rejected blocks published at an aligned boundary; now three tolerant cases (no-op / promote / warn-and-re-register). Both crashes reproduced deterministically pre-fix; the assert family audited — no engine-killers left (`runs/repro-cow-promote-20261104.txt`) |
| 11-06 | `gdn-prefill-fusion-66064.diff` | subset port of vllm#66064 (shared Triton kernels for the GDN prefill state gather/scatter): true-miss TTFT at 2k tokens −3…−5 %, parity at 8k/32k; kept for no regression |
| 11-06 | `partial-cow-vacated-slot.diff` | an empty producer slot with an intact marker means the drafter relocated the block — the publication is kept (≈ 40 valid landing states per day were retracted before) |
| 11-06 | `parser-hardening.diff` | tool-parser hardening (inordic 24–26): a bare `<function=` stays text, calls to tools that were not offered are dropped, code-fence suppression with streaming backtick tracking. Unit battery 7/7 |
| 11-11 | `ngram-60615-port.diff` + the prod yml | n-gram lookup before the MTP draft (§3). Prod default since 11-11 |
| 11-12 | `hermes-67164-port.diff` | hermes-style JSON tool bodies in `<tool_call>` recovered as call arguments — before, the call was swallowed and the agent saw an empty turn (the past "pi just stops" sessions). Battery 12/12, probe 7/7 |
| 11-13 | `notools-67427-port.diff` | a request that declares no tools skips the tool parser, so tool-looking markup stays content instead of being consumed and dropped. Probe 5/5 |
| 11-28 | `decode-boundary-states.diff` | see below |

Also in the launcher: `VLLM_PLE_SYNC=1` — the fork's own code suspected an
async-copy race between the PLE rows and the start of forward; moving the table
to fp8 shifted the timings and opened it, sync closes it.

**`decode-boundary-states`** (2026-11-28, own patch; the idea of upstream
#67053 done CPU-only): the next turn of a conversation resumes on the newest
1728-token block boundary the reply closed, instead of the prompt tail —
before, turn N+1 re-prefilled the whole previous reply. Two small changes in
files the launcher already mounts: `KVCacheCoordinator` marks each boundary
the decode closes as reachable (sparse retention kept dropping that state),
and the attention groups key the hash unit right above it so the MTP drop
lands on the boundary. Same prompts, before → after: a 3.5k-token reply
re-prefills 3,447 → 178 tokens, a 5.3k one 2,300 → 50; turn-2 TTFT
1.18 → 0.56 s and 1.02 → 0.54 s. Quality: paired against a full prefill of
identical tokens on the same server (4 runs, 24 conversations, 144 codes) —
0 hallucinated and 0 missing in both; quotes and summaries inside the
stack's own cold-vs-cold band; needles 1M 18/18. Needs the client to send
the reply back verbatim (`reasoning_content` and `tool_calls` as returned):
English, code and tool calls re-tokenize to the same ids; Russian prose
sometimes does not, and then the turn falls back to the prompt tail as
before. On the new base the same job is done by upstream `#67053` + `#70068`
(§4). Records: `runs/decode-boundary-states-20261128.txt`,
`runs/mnbt-ab-20261128.txt`.

Measured on the old stack and **not** taken: vllm#64636 skinny GEMM (cuBLASLt
wins our shapes at every M), vllm#65470 QSA compact grid (in noise on our
864-token chunks), port-gdn-61952 breakable GDN CUDA graphs (solo decode
−6…−11 %, reverted same day). Sweep records: `runs/upstream-sweep-*.txt`.

**Rollback from `f8d35134`:** `switch-to.sh runs/nd/run-qwen38fn-jump.sh.before-f8d35134 run-qwen38fn-jump.sh`
puts the previous base back (≈ 4 min, nothing to edit: the image, the tree
and the launcher copy all stay on the rig). Further down, the old stack's
ladder: `switch-stack.sh old`, then if needed —
decode-boundary off (`cd /root/src/vllm-sm80 && git checkout dflash2-pool &&
cd /root/qwen38fn && ./run-qwen38fn.sh`, ≈ 4 min); n-gram off
(`CONFIG=$PWD/configs/awq-1m-fp8-ssmbf16-mtp4.yml ./run-qwen38fn.sh`); the
DFlash lane (`SPEC_MODE=dflash`); MTP-3 (base `awq-1m-fp8-ssmbf16.yml`).

### The DFlash lane (old stack only)

Port of the inco.ai DFlash 2 drafter target-side via ElectroHobo's recipe:
`Qwen4ExpModel` gains `EagleModelMixin` + aux-state capture (completed HC
state entering layers 6/16/26/36/46, hc-mean — what inco.ai trained the
drafter on); the states ride IntermediateTensors across PP ranks. Drafter:
`incoai/Qwen3.8-Flash-Next-DFlash2` (Apache-2.0, 1.1 GB). Not carried to the
new base.

Lane numbers (sparkDash DecodeBench protocol, `scripts/sd_bench.py`):
`VLLM_SWA_BLOCK_CAP=432` (the draft SWA group page must not quadruple the
pool block) and `VLLM_SWA_NO_PREFIX_CACHE=1` (the drafter group opts out of
prefix caching, fine-grained hits stay for the target — without it every
first resend re-prefilled from scratch).

| lane | solo code / prose / structured | N=8 code agg | pool |
|---|---|---|---|
| MTP-3 | 169 / 150 / 206 | 648 | 5.21M |
| MTP-4 | 195 / 149 / 241 | 686 | 5.16M |
| dflash k=3 | 197 / 158 / 206 | 696 | 5.24M |
| dflash k=7 | 292–299 / 152–181 / 355–360 | 707–741 | 4.01M |
| **dflash k=5 + bf16 mamba** | **253–257 / 173 / 285** | **832** (870.5 record @ 0.95) | **5.19M** |

The 2026-11-02 storm A/B settled the split: dflash wins code hard (solo
255–256 vs 187.7, +36 %; N=8 870 vs 645) and the 1M tail (141.7 vs 121.0
tok/s) — but MTP-4 wins RU analysis content (124.9 vs 101.3 solo) and
multi-agent storms are near-parity. This rig's agent traffic is
RU-analysis-heavy, so MTP-4 stayed production
(`runs/dflash-1m/storm-ab-20261102.txt`). Full lane history: `runs/dflash-1m/`.

**Boundary caveat (fixed 2026-11-02):** the drafter shipped
`max_position_embeddings: 262144` with plain rope, so past 256k the speculator
read past the end of the cos/sin table — silently (acceptance 0.01, decode
~47 tok/s at 512k and 1M alike). One line in the drafter's config
(262144 → 1048576, rope untouched) restores 1.79 acc/draft and 141.7 tok/s at
1M with every shallow number unchanged. Do **not** copy the target's yarn
block into the drafter — it would break the working ≤256k range. The MTP head
needs none of this: it shares the target's rope and was always flat to 1M.

## 6. Running and operations

```bash
# on CT 101, from /root/qwen38fn
cd /root/qwen38fn && ./run-qwen38fn-jump.sh        # start production (main f8d35134 since 2026-12-05)
cd /root/qwen38fn && setsid nohup bash runs/jump-next/scripts/switch-to.sh <launcher> <fallback launcher> >/dev/null 2>&1 </dev/null &   # swap stacks, wait for 200, PLE warm; falls back if it does not serve. Rollback: runs/nd/run-qwen38fn-jump.sh.before-hc-triton first (the tree without the Triton hyperconnection kernel), then runs/nd/run-qwen38fn-jump.sh.before-trailing-content (without the non-stream text fix), then runs/nd/run-qwen38fn-jump.sh.before-tool-key (no tool-key rule), then runs/nd/run-qwen38fn-jump.sh.before-f8d35134 (the previous base)
cd /root/qwen38fn && IMAGE=vllm-sm80:q38fn FORK=/root/src/vllm-sm80 ./run-qwen38fn.sh   # the old stack by hand
./switch-to-awq.sh    # model switch: rm container, clean /dev/shm + kv-disk, start, restart-policy
./clean-kv.sh         # the KV-corruption remedy (before tiering was disabled): wipe kv-disk + restart
docker logs qwen-intel 2>&1 | grep -cE "partial-cow|hash-promote|Traceback"   # health of the prefix-cache code: must stay 0
python3 /root/qwen38fn/tools/ple_resident.py                                  # PLE residency: 100 % expected (read-only)
```

- **The serving container runs the test image** (`vllm-jump-test:f8d35134`
  since 2026-12-05, `vllm-jump-test:70b67cf8` from the 2026-11-29 switch) — do
  not stop or remove it as a "test container".
- Docker RestartPolicy — **unless-stopped** (otherwise the server did not come
  back after a host power-off — the main cause of "it died after a reboot").
- The launcher cleans `/dev/shm/vllm_offload_*.mmap` and psm_* left over from a
  previous kill — an unremoved 8 GB mmap blocks CPU-tier allocation.
- **PLE autowarm** (2026-11-28) — `ple-autowarm.service` in CT 101 (enabled;
  unit and script: `scripts/ple-autowarm.service`, `scripts/ple-autowarm.sh`).
  After every server start it waits for `/v1/models` and runs
  `ple_resident.py --drop-weights --warm`: drops the weight shards from the
  page cache (`posix_fadvise(DONTNEED)` — read once into VRAM, never again),
  then reads the 47.7 GiB fp8 PLE table in (≈ 35 s). Re-checks every 15 min,
  re-warms below 98 %. Without it a reboot leaves the table cold (§9 item 7).
  Log: `/root/qwen38fn/runs/ple-autowarm.log`. The path through a real CT
  reboot has not been observed yet — check the log after the next one.
- **Health of the prefix-cache code.** `[partial-cow]` and `[hash-promote]` in
  the log mark the two paths that were engine crashes on 2026-11-03/04. Today
  they degrade — the cache entry is dropped and the request prefills more — so
  the counts are the early warning: 0 is normal. Since 2026-11-28 this is
  recorded automatically: `tripwire-log.timer` (enabled) runs once an hour and
  appends one line to `/root/qwen38fn/runs/tripwire.log` — per-interval and
  total counts, container uptime and restarts, PLE residency, `OK` or `ALERT`.
  An `ALERT`'s matching lines go to `runs/tripwire-alerts.log` (`docker logs`
  dies with the container). Quick read: `grep -c ALERT
  /root/qwen38fn/runs/tripwire.log` must be 0.
- **The upstream watch** (2026-12-07/08) — main checked on a schedule, a candidate
  base prepared and tested **beside** production (`scripts/upstream-check.py`,
  `scripts/upstream-run.sh`, `scripts/upstream-prep.sh`;
  [`runs/upstream-watch-20261207.txt`](runs/upstream-watch-20261207.txt)).
  A tick (12:30 and 18:30 MSK) reads main and the newest nightly, classifies the
  commits since production's base, runs the real dry run and gives a verdict.
  `pull` — a watch-list PR merged, or 7 days since the last tested base —
  fetches the nightly's image on the rig, makes two worktrees, and runs ruff,
  the production yml against the new base, the CPU suites stock against the
  fork one container at a time under a watchdog on the PLE guard line, and the
  QSA warm check. The suites run only while the server is quiet: a start waits
  for two quiet minutes, the watchdog stops the whole set the moment the server
  is in use again, and what a start finished is kept for the day, so the next
  one runs only the missing suites. Test ids that fail on the fork tree and
  not on the stock one are run once more before they count. A dry run that
  conflicts is `port-by-hand` — by itself it settles the known kind only —
  until a hand's port for exactly that nightly is recorded
  (`scripts/upstream-handport.py`: an older port carried onto the new nightly
  by the real three-way merge, or a tree a hand settled; the record lives in
  the watch's `ports/` and is believed only as far as git can verify it). The
  first: `5443de9e` of 12-15, the 12-14 hand port carried clean, the tick's
  verdict `pull`. Since 12-16 a new nightly takes the hand's port forward by
  itself when the three-way merge is clean; a conflict still stops for a hand.
  The first verdict
  (12-08, the nightly `899943466f`): four tests of the fork fail on that base
  and not on the stock tree — all #72081's retention interval, which a hybrid
  Mamba model may no longer have. Production is never stopped or switched by
  it, and a tick commits nothing. State and reports:
  `~/Projects/vllm/upstream-watch/` on the workstation.
- Endpoint: `http://<ct-ip>:8080/v1`, the model is served as `qwen3.8`. Clients:
  the pi agent (`~/.pi/agent`) and Hermes Agent (CT 102, `reasoning_effort:
  medium` in its `config.yaml`; only xhigh/medium/low are allowed — the
  template rejects anything else).

## 7. Tests and benchmarks

How anything is judged here (the A/B method):

- **Baseline first**: measure the unchanged server, change one thing, repeat.
  Boot-to-boot noise is a few percent on TTFT; read a single concurrent
  number as ±15 %.
- **Only `usage`-based token counts are valid** (SSE chunks are not tokens —
  §9 item 8). Cold prefill rates come from `usage.prompt_tokens`, never an
  estimated count over TTFT.
- **Quality gates are paired within one boot** on identical tokens
  (`scripts/ab_recall.py`: a normal request vs a `cache_salt` full prefill vs a
  second salted run) and judged as bands — prefill is not run-to-run
  deterministic on this stack (§9 item 9). Check `cached_tokens` in `usage`
  before trusting a cache gate.

Offline tests (no rig needed):

| Test | What it covers |
|---|---|
| `scripts/jump-test-suites.sh <tree> <tag>` | the 8 suites (parser, core-cache, sched, spec, qwen4exp, config, fork, fork-interp) in the nightly image as a CPU platform, offline — compare failing test ids against the stock tree; `scripts/jump-lint.sh` and `scripts/jump-config-check.py` alongside |
| `tests/test_cow_promotion_guards.py`, `tests/test_parser_canaries.py` | the fork's own unit tests (also carried on `jump/develop`) |
| `patches/decode-boundary-states-run-tests.sh old\|new` | stand unit tests of the patch in a throwaway container over the fork tree (NEW 12/12, OLD 7 fail) |
| `scripts/tripwire-log-test.sh` | the tripwire counter on a synthetic log incl. the docker path through a fake docker — 11 cases |
| `scripts/ple-autowarm-unit.sh` | the autowarm watch loop with a fake docker/curl/python (a container that starts mid-warm must be warmed too) |

Live gates and probes (run on the CT against the serving endpoint):

| Probe | What it gates |
|---|---|
| `scripts/needle_1m.py` | full-depth retrieval: ~1.01M-token wall, six needles × 3 phrasings + negative control — **18/18**, first query cold, the rest on the prefix cache |
| `scripts/ab_recall.py` | recall-your-own-reply: codes recalled / hallucinated / missing, quotes, summary overlap — resumed turn vs cold re-read |
| `scripts/cache_probe.py` | prefix-cache turnaround: identical resend, grown head, grown tail (the probe that caught the draft-SWA cache bug) |
| `scripts/jump-deepcheck.py <tag>` | the API surface: tool calls plain/streamed/required/temp-0, the tools-less guard, `/v1/messages`, the n-gram copy test, speculation and speed at 64k/256k/1M, cache turnaround |
| `scripts/deep_logprob.py` / `deep-logprob.sh` | teacher-forced logprobs band by band (673k code / 68k prose / 16k RU; the long text twice for the stack's own noise) |
| greedy ×2 | byte-identity of two temperature-0 generations — exact for single requests since the canonical token order (2026-11-30), at every prompt length since 2026-12-06; before it a coin flip on both bases (§9.13) |

Benchmarks:

| Benchmark | What it measures |
|---|---|
| `scripts/sd_bench.py` | sparkDash DecodeBench protocol — the canonical cross-lane decode benchmark (per-request medians, concurrency levels as args) |
| `scripts/std_battery.py` | gate battery: solo TG on code tasks, N=6 aggregate, cold prefill TTFT, needle 64k, greedy reproducibility |
| `scripts/ab_run.sh <tag> <yml>` + `scripts/ab_compare.py` | one A/B arm (≈ 20 min: turn ladder, concurrency, cold prefill, contention, logprob gate, `std_battery`, `sd_bench`, needle 1M) and the side-by-side of two arms |
| `scripts/qdm-arm.sh <tag> [needle]` + `scripts/qdm_compare.py` | one decode arm in ≈ 12 min: six `sd_bench` runs between reads of the server's spec-decode counters (verification steps, ms per step, acceptance — `scripts/qdm_metrics.py`), a py-spy window on the first and the last stage's worker, `nd_probe --sets shape`; and two arms side by side incl. the logprob compare across builds (§9.14) |
| `scripts/conv-arm.sh <tag>`, `scripts/conv-rerun.sh`, `scripts/conv_compare.py <base> <trial>`, `scripts/counters.py`, `scripts/sd_lines.py` | the same arm plus `sd_bench 8` (≈ 12.5 min, the level the aggregate is read at); the rerun driver waits for an idle server and discards an arm that saw foreign traffic; the compare gives the cross-build logprob shift by band, the counters and the per-level medians per window (§9.16) |
| `scripts/hc-arm.sh <tag> [needle]` + `scripts/hc_compare.py`, `scripts/hc-gputest.sh <tree> <tag> <test file>` | one decode arm in ≈ 12 min: six `sd_bench` runs between counter reads, `nd_probe --sets shape`, `std_battery`, greedy texts of the battery's tasks, optional needle 1M; two arms side by side incl. the greedy texts across builds (first divergence, shared %); one test file on a rig GPU from a fork tree (§9.15) |
| `scripts/prefill_exact.py`, `scripts/verify16.sh`, `scripts/oomtest.py` | exact cold prefill tok/s; N=16 load + GPU utilization; pool-oversubscription stress (queues, no crash) |

All `scripts/*.py` probes take the endpoint key from `QWEN38FN_API_KEY` and the
base URL from `QWEN38FN_BASE` (default `http://localhost:8080`, i.e. run them
on the CT itself); no secrets live in the repo. The full script reference,
including the A/B kit, the real-turn probes and the re-tokenization probes, is
[`scripts/README.md`](scripts/README.md); the tuning-series battery is
documented in [`TUNING-2026-10-27.md`](TUNING-2026-10-27.md).

## 8. Measurements

Bring-up era (2026-10-24…26, AWQ-g32 vs Intel AutoRound W4A16 — why this
checkpoint was chosen):

| Test | Intel W4A16 | AWQ-g32 |
|---|---|---|
| Single stream (TG) | 115–121 tok/s | 117–129 tok/s |
| 16 concurrent, per request | 45.4 | 44.9–45.0 |
| 16 concurrent, aggregate | 561 | 514–604 (generation-length noise) |
| Cold prefill @ 79K tokens | 7,436 tok/s | 7,880–7,920 tok/s |
| Echo (text copying) | 138.2 tok/s | 148.4 tok/s |
| GPU KV pool | 4.45M | 4.57M tokens |
| Checkpoint on disk | 169 GB | 133 GB (PLE 51 GB fp8) |

Intermediate eras — 2026-10-27…30 tuning series in
[`TUNING-2026-10-27.md`](TUNING-2026-10-27.md) (every step with A/B data),
2026-11-01/02 lane A/B in `runs/dflash-1m/` (§5), 2026-11-28 old-stack arm in
`runs/mnbt-ab/` and `runs/decode-boundary/`.

**Production, 2026-11-29: old base vs new base** (80 GiB cards, MTP-4 +
n-gram; the new-base arm `prod-jump-20261129T124815Z` measured on the serving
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

The recall row is a quality gate, not a gain: each run writes new reports, and
its single whole-conversation miss (the model lists no codes at all) lands on
a different side each time (old base 07:59Z — the resumed turn; new base
08:34Z — the cold turn; new base 12:48Z — none). What the gate shows is that
the resumed turn, which re-prefills only the tail, loses nothing against the
full re-read — on both bases. Solo decode is stable; concurrent decode swings
with the acceptance lottery on both bases — read a single concurrent number
as ±15 %.

**A solo decode step, 2026-12-09** (one decoder, py-spy at 100 Hz on the
three workers, three states of the same build; §9, pitfall 21;
[`runs/pp-hop-rows-20261209.txt`](runs/pp-hop-rows-20261209.txt)):
17.2–17.6 ms a step = about 7 ms of the first stage's own host work and
then about 10.3 ms of GPU chain — the three forwards, the LM head, the MTP
draft rounds and the sampler on the A100, two hops — strictly one after the
other, because that host work starts only when the previous step's sampled
tokens are back (the stream sync of `stage_host_rows`). At N ≥ 3 the
pipeline is full and the first stage's host bounds the engine step (9–12 ms
at four decoders). The host preparation of the other two stages is hidden
at any N: the hop's metadata goes out when the previous stage launches its
forward. So at N=1 every GPU-side millisecond of the chain counts and the
other stages' host work does not; at N ≥ 3 all three stages' host work
counts.

## 9. Pitfalls we stepped on (and their fixes)

1. **Swap in LXC**: the CT's swap was pegged at 100% (4 GB) — KV/tmpfs spilled
   to disk, latency died. Fix: `pct set 101 --swap 0` + `vm.swappiness=10` on
   the host + `swapoff -a && swapon -a` to drain it. Inference does not need
   swap.
2. **"Word salad" — multilingual token soup** (`sm exit asset 资产...`): NOT
   the model, NOT the template, NOT reasoning_effort. **Final root cause: KV
   offload tiering** (OffloadingConnector: 8 GB CPU + NVMe fs tier) — the
   fork's code returned corrupted blocks for multi-chunk cached prefixes.
   Proven by ablation: 5/5 garbage with tiering, 6/6 clean without, then 0/32
   garbage in an 8-thread battery without. Tiering **removed from the config**
   (the block text preserved in `patches/NOTES.md`); the GPU prefix cache
   stays, decode speed unchanged. Lost: the warm prefix cache surviving a
   restart.
3. **The MTP draft wouldn't load** on the new checkpoint — `mtp-weights-remap`
   (§5).
4. **PLE in fp8** didn't fit the staging path — `ple-fp8-staging` (§5).
5. **Wipe the kv-disk when switching models**: the fs tier is addressed by
   tokens, but the values come from the old weights (tiering is off now, but
   keep the rule for the future).
6. **OOM stress does not crash the server**: 8×249K and 5×947K tokens (pool
   oversubscription) — everything queues, oom_kill=0 (`scripts/oomtest.py`).
   But exactly this churn pushed the tier into eviction and triggered item 2.
7. **The PLE table is cold after every reboot** (found 2026-11-28): two hours
   after a boot only 28 % of it was in the page cache. A plain `cat` plateaus
   at 57 % — model loading leaves 24–39 GiB of weight shards on the active
   file LRU. Fix: `ple_resident.py --drop-weights --warm` → 100 % in ≈ 35 s,
   now automatic (§6). Check residency before judging speed after a restart.
8. **A "decode regression" that was not one** (2026-11-14): a battery counted
   SSE chunks as tokens, and the Russian detokenizer coalesces 2.3–3.8 tokens
   per chunk. Only `usage`-based token counts are valid here
   (`runs/decode-slowdown-20261114.txt`).
9. **Prefill is not run-to-run deterministic**: an identical resend moves
   prompt logprobs by 0.18 on average. Byte-identity of free text is not a
   usable quality gate; use exact recall counts, quotation counts and overlap
   bands, paired within one boot. And check `cached_tokens` in `usage` before
   trusting a cache gate — the first one on 2026-11-28 ran cold in both arms,
   because turn 2 was rendered with another system block.
10. **`max-num-batched-tokens` is a dead knob** on this fork: chunk ends are
    floored to the 1728 block (8192 is really 6912). 3456 vs 8192 measured
    equal (2026-11-28, `runs/mnbt-ab-20261128.txt`).
11. **Every turn re-prefilled the whole previous reply** until 2026-11-28: the
    fork published a reusable Mamba state only at the prompt tail. Fixed by
    `decode-boundary-states` (§5); what remains is the reply's last partial
    block (< 1728 tokens per turn).
12. **CT 101 ran at its memory ceiling** (measured 2026-11-29,
    [`runs/ct101-memory-20261129.txt`](runs/ct101-memory-20261129.txt)): with
    a 64 GiB limit it held 63.6 GiB — anon ≈ 12.4 GiB (vLLM host processes) +
    the 47.7 GiB PLE page cache + kernel ≈ 1.5 GiB — so the kernel kept
    recycling the page cache at the watermark (1.2 TiB reclaimed in 33 h; PLE
    dipped to 96 %). No OOM risk (the cache is reclaimable), only slower
    prefill. Fix: the limit raised to 72 GiB on the live container. Rule:
    anything new that lives in RAM inside CT 101 beyond that headroom evicts
    PLE pages first; check PLE residency before judging speed. Measured again
    at 72 GiB (2026-12-06, §15–17 of
    [`runs/marlin-canonical-all-lengths-20261206.txt`](runs/marlin-canonical-all-lengths-20261206.txt)):
    after an hour of test traffic the container held 71.2 GiB — anon ≈ 13 GiB,
    the table, ≈ 10 GiB of other file pages — and the table fit only to
    99.5 %; `ab_run.sh`'s own warm could not bring it back. Measured on one
    boot: with 1.6 % of the table evicted the cold prefill reads 2.5–2.8 %
    slower — about 17–20 ms for every prefill step that meets a missing row,
    the same at 0.5 % — and the warm brings it back. The limit was the lever
    (78 GiB from 09:56 MSK that day, [`runs/followup-20261206.txt`](runs/followup-20261206.txt),
    withdrawn). **The table is locked since 13:23:49 MSK** — mlock, by
    `ple-lock.service`, [`runs/ple-lock-20261206.txt`](runs/ple-lock-20261206.txt):
    the container filled by hand to its limit stayed at 100.0 % residency with
    zero memory pressure (54 samples at 78 GiB, 53 at 72; unlocked, the same
    test had left 98.4–99.5 %), and two boots ran at the 72 GiB limit with the
    table at 100 % and no OOM event. The limit is 72 GiB again; the holder
    releases the lock by itself if the processes' anon pages ever need the
    room (an OOM would cost more than a slow prefill).
13. **Identical requests were not reproducible at temperature 0** (found
    2026-11-30, [`runs/nondeterminism-20261130.txt`](runs/nondeterminism-20261130.txt);
    fixed the same day, [`runs/marlin-order-trial-20261130.txt`](runs/marlin-order-trial-20261130.txt)).
    Not the hardware, cuBLAS, PLE, the GDN or QSA kernels — all bit-identical
    in an op-level trace of two identical forwards. The first differing op is
    the Marlin MoE GEMM of the second MoE block, whose only differing input
    is `sorted_token_ids`: the order of the tokens inside each expert that
    `moe_align_block_size` produces by atomic arrival. The Marlin MoE kernel
    splits the K reduction by tile position, so the same routing rounds
    differently every forward (upstream #52525; the fixes #52532/#48032 are
    open). `VLLM_BATCH_INVARIANT=1` is no way out — it fails closed for GDN.
    Fix in production since 2026-11-30 08:25 MSK: fork branch
    `jump/feat/marlin-moe-order` sorts the tokens of every expert before the
    kernel (`VLLM_MARLIN_MOE_CANONICAL_ORDER=1`, no host sync; merged into
    `jump/develop` `854442b5d3`, one bind in the launcher). The trial on the
    model: `python3 tools/nd_probe.py <tag> --sets shape,batch` reports
    `differ 0` for every single request — 6/6 texts × 3 cold re-reads, 60/60
    repeats, no dependence on the previous request; the resumed turn gives
    the cold turn's answer (6/6). What remains is batch composition: four
    copies in one step come out in one of four layouts, each stable and
    bit-identical to itself — the rows a request shares its step with decide
    its rounding. **The first form cost 17.5 % of the solo decode** (one
    stable argsort per MoE layer ≈ 35 small kernels × 17 layers = 1.4–2.3 ms
    per step; it served 08:25–09:28 MSK and also cost 0.17 % of the KV
    pool). Since 09:28 the order is made by one Triton kernel per layer
    (`_canonical_order_kernel`, 2–7 µs per call in a CUDA graph; the same
    bits — the probe's logprobs are identical to the argsort build's):
    **−1.7 % solo decode**, turn TTFT +12 ms, KV pool unchanged, concurrent
    decode and prefill inside their noise.
    Method worth keeping: `nd_probe.py` (25 s, no restart) tells
    launch-level from history-dependent from timing-dependent noise, and
    `nd-trace-arm.sh` (eager boot with the per-op tracer) names the first
    differing op.
    **The second half of the same defect, found and fixed 2026-12-06**
    ([`runs/marlin-canonical-all-lengths-20261206.txt`](runs/marlin-canonical-all-lengths-20261206.txt)).
    That order was made only under a guard — the buffer of sorted ids a
    multiple of the block size — which the chunk plan of a lone request
    meets for 51.7 % of the prompt lengths from 1 to 6,912 (0.3 % in
    1,729–3,456, where a 1,728-token chunk comes first and never meets it).
    On the other 48 % the arrival order stayed: the logprobs of the last
    prefill chunk differed from run to run, another top-1 at 1.3 % of its
    positions, the first token of a greedy answer once in 74 samples, and
    on the deep corpora the last band never repeated. An op-level trace of
    a 1,100-token step showed one differing input before the GEMM
    (`sorted_token_ids`), and the GEMM alone in a side container gave 1–6
    differing values in 0.3–4 % of its rows for another within-expert
    order (93–99 % within 4 bf16 ULP, no bias). In production since
    02:51:47 MSK: branch `jump/fix/marlin-canonical-all-lengths`
    (3ccdb92613, merged `--no-ff` as `2dce32109a`) — the kernel is launched
    over the blocks `expert_ids` names for every length, and a trailing
    partial block copies only its entries; 54 tests pass, the same file
    fails 41 on the tree before. The probe of 43 lengths × 3 runs: 34 → 0
    non-reproducible; two runs of the 673k-token code corpus identical;
    the battery around the switch inside the bands. Price: the kernel now
    runs at the sizes that skipped it — 30–200 µs per layer, 0.5–3.3 ms per
    rank per step (0.5–1.3 % of that prompt's prefill). **Since 10:41:05 MSK
    2026-12-06** (`7a0af7b49f`, the branch
    `jump/fix/marlin-canonical-block64-warps1`) the launch takes one warp at
    the block of 64: 734 → 498–503 µs at 6,912 tokens, 193–201 → 139–141 at
    3,300–3,456, bitwise the same output (344 alignments), the reference
    logprobs keep their sha, the usual set green again. The TTFT did not
    move: the kernel is 1.9 % of a 6,912-token step on a rank and the
    pipeline's stages overlap, so the bound is −0.6 % of a long prompt's
    prefill, under the lanes' spread between fresh boots (cold 256k
    24.08 → 24.02 s). [`runs/marlin-canonical-block64-warps1-20261206.txt`](runs/marlin-canonical-block64-warps1-20261206.txt).
    Method worth keeping: `lp_map.py` (the map over prompt lengths),
    `debug_trace.py` + `trace_diff.py` (the first differing operation of
    two steps, beside the serving container's logs),
    `marlin_moe_order_bench.py` (the GEMM alone: free, fixed, reversed and
    canonical order), `chunk_plan_rule.py` (which prompt lengths a chunk
    plan left unguarded — 131 measured lengths, 0 mismatches).
    Upstream's own fix, PR #52532 (open, a draft, in conflict with main;
    a second one, #48032, rebuilds the CUDA extension), does the same in
    torch ops: the same order, but 99–140 µs per layer at the decode sizes
    against 2.6–5.5 µs of the fork's kernel on this card — so the fork's
    kernel stays and supersedes it when a base move brings it.
14. **The MTP drafter rebuilt its attention metadata on the host between
    draft steps** (upstream #58449, in production since 2026-11-30 12:15 MSK).
    The QSA indexer's metadata builder lacked the in-place update the
    speculator needs, so every verification step paid three eager rebuilds on
    the last stage — 1.25 ms of host time per step by py-spy. Upstream's own
    A100 run of the fix showed no serving change because there the host work
    hid behind GPU time; here the fork's n-gram lookup makes the host wait
    for the GPU right before the draft steps, so the GPU idled through the
    rebuilds. The production log gave no hint of the path (the fallback line
    this code prints never appeared in this image): 20 s of py-spy on the
    last stage's worker settled it. With the upstream commit cherry-picked as
    `jump/feat/qsa-draft-meta` and bound as the 21st file: **solo decode
    217/170/251 → 230/175/259 tok/s, one verification step 20.43 → 19.46 ms
    (−4.7 %)**, the rebuilds' host time 1.25 → 0 ms per step, KV pool −0.04 %,
    acceptance 4.11 → 4.12, prompt logprobs identical at 13,290 of 13,290
    positions, `differ 0`, needle_1m 18/18
    ([`runs/qsa-draft-meta-trial-20261130.txt`](runs/qsa-draft-meta-trial-20261130.txt)).
    Method worth keeping: compare ms per verification step read from
    `vllm:spec_decode_num_drafts_total`, not tok/s (tok/s also moves with
    acceptance); py-spy `--nonblocking` reads the Python 3.14 frames of the
    serving worker without stopping it.
15. **Upstream's fused small-M HC kernel skipped sm80 — taken with an override,
    kept, speed not resolved** (upstream #70750, in production since 2026-12-01
    20:22 MSK). The kernel (HC up-projection GEMM fused with the gate mix, CuTe
    DSL, `M ≤ 16`) is dispatched on SM90/SM100 only. On a rig card it runs: a side
    container measured 6.06 against 10.19 µs per layer call at M = 5, −199 µs per
    48-layer step ≈ 1 %, accuracy vs fp32 0.045 % against the unfused path's
    0.047 %. The fork takes it with a capability-80 branch in
    `GatedResidual._up_gate_mix` (the kernel file verbatim, the support rule
    verbatim, the warmup registered on capability 80), 25 GPU tests, the
    launcher's 22nd–24th binds. On the serving step: **19.63 → 19.59 ms per
    verification step (−0.2 %, inside the 1–3 % run-to-run spread)**, tok/s
    +1.1 / −0.5 / +4.5 % (content-driven), acceptance 69.2 → 69.0 %, needle_1m
    18/18, KV pool unchanged. Kept because nothing regressed and the op is the
    more accurate one; the honest gain is "at most about 1 %". Where the bits
    differ from the previous build: every decode row and the last `n mod 16`
    rows of a prompt (the scheduler leaves ≤ 15 rows for the second prefill
    chunk) — the cross-build logprob compare showed exactly those positions and
    nothing else, deterministic within the build (`differ 0`, greedy ×2
    identical) ([`runs/hc-small-m-trial-20261201.txt`](runs/hc-small-m-trial-20261201.txt),
    the bench in [`runs/hc-small-m-sm80-20261201.txt`](runs/hc-small-m-sm80-20261201.txt)).
    Method worth keeping: a change that alters rounding maps its own dispatch
    for free — list the differing positions of `nd_probe --sets shape` across
    builds, not only the count; and an idle-clock bench overstates a saving next
    to a launch-bound GEMM, so count on ms per step and say "not resolved" when
    the arms' ranges overlap.
16. **One layer, three conv kernels — a fix moves only its own path** (upstream
    #52905, in production since 2026-12-02 10:36 MSK). The GDN causal conv runs
    through the Triton `causal_conv1d_update` on decode and the MTP rows,
    through the Triton `causal_conv1d_fn` in a prefill chunk beside decodes, and
    through the fused CUDA `gdn_prefill_conv` (fp32 already) in a pure prefill.
    The two Triton kernels rounded every product to bf16 before the fp32
    accumulation — a third of the outputs one bf16 step off on random data, and
    the PR's regression test fails on a rig card (0 instead of −2⁻⁸). Taken as
    it is: two lines and the PR's test, the launcher's 25th bind. On the rig:
    **prompt logprobs bit-identical (13,290/13,290)** — the probe is a pure
    prefill — while the greedy decode texts diverge at char 76–581; `differ 0`,
    greedy ×2 identical, needle_1m 18/18, acceptance 69.0 → 69.8 %, solo speed
    flat (fixed 400-token tasks −0.2 / +0.2 / +3.0 / −2.7 %). Decode now agrees
    with pure prefill instead of rounding differently. The sd_bench window's ms
    per step read 19.12 → 20.02 (+4.8 %) and is confounded: the window mixes N=1
    with the bimodal N=4 phases and the texts differ, so read the solo rows.
    Method worth keeping: list a kernel's call sites with their dispatch
    conditions before saying which outputs it moves; call an arm clean only when
    a content-independent trace of it (the six windows' prompt token count)
    shows no foreign traffic
    ([`runs/gdn-conv-fp32-trial-20261202.txt`](runs/gdn-conv-fp32-trial-20261202.txt)).
17. **A hole can be real, narrow, and out of the model's reach — measure all
    three before the restart** (upstream #61217, in production since 2026-12-02
    21:34 MSK). The serving chain parses an output with the reasoning pass first
    and hands a tool call's text to the tool pass as it is; a `</think>` quoted
    inside that span used to fire its own "absorb the stray closer" transition
    and vanished before the tool pass saw it — on every whole-output parse
    (non-streaming chat, the finalization of Responses), while per-token
    streaming kept it. The sweep found it with a parser probe; the deploy
    narrowed it twice. (1) It is the thinking-on lane only: with
    `enable_thinking: false` there is no reasoning pass, and the tag was never
    lost there — the probe's case called "thinking-off" was a text without a
    reasoning block, parsed with thinking on. (2) The model itself cannot
    produce the live case: asked to put the tag into an argument it drops it,
    stops before it, or writes `<|im_start|>` in place of `<think>` — visible
    only in a raw completion with `skip_special_tokens: false`; with thinking
    on it cites the tag in its own reasoning first and the turn dies. So the
    proof is the tests (red 9 → green 183; `tests/parser` + `tests/reasoning`:
    failing ids 652 = 652 on develop and on the branch) and the deployed file
    replayed in the serving container (thinking on, whole output 10/10 lost →
    kept); the HTTP canaries after the switch are regression checks. What it
    buys the rig: non-streaming tool calls with thinking on stop losing the
    tag; pi streams and was never hit — its dead turns are the reasoning-quote
    class, which this does not touch. Speed: two `sd_bench 8` windows after the
    relaunch differ by 3–5 % and the before value sits inside; a parser-side
    change cannot move the step time
    ([`runs/parser-skipped-span-20261202.txt`](runs/parser-skipped-span-20261202.txt)).

18. **A gather from a file mapping wins only on pages the process has touched
    before — a row's first touch is a minor fault as dear as the read it
    replaces; and time anything on the worker's main thread at the real size**
    (the PLE disk-offload reader, v2 in production since 2026-12-03 16:27 MSK).
    A profile showed the reader — one read-ahead hint and one read syscall per
    row — costing 34 % of every prefill step with all three GPUs idle.
    Gathering the rows from mappings of the shard files took real-text cold
    prefill from 13.2k to 18.1k tok/s (139K tokens 10.6 → 7.7 s) and a 139K
    storm's step from 267 to ~200 ms, bit-identically: prompt logprobs and four
    greedy texts equal across the builds, needle 1M 18/18. Three lessons, one
    per version. (1) The first version (13:27–16:23 MSK) cost decode ~3 % — a
    gather per shard piece is dear for a batch of a few dozen rows — and its
    page-cache check, mincore over the table's 12.5M pages, held the main
    thread for 1.05 s every 30 s: free on the one-page test table, a second on
    the real one. (2) Reader v2 — one take per run of shards adjacent in a file
    (33 pieces instead of 128, any batch size), numpy index maths, a sampled
    check — removed both (decode N=1 +1.0…1.3 % over the old reader, engine
    steps +2.4 %, no hitches) but delivered a fifth of what the bench promised:
    a decode step stages its rows two to three times (one per draft round,
    N × 16 rows each), and a row's FIRST TOUCH through the mapping is a minor
    fault of 4–5 µs, the price of the old read — and the n-grams of text the
    process has never seen are first touches by definition. (3) Reader v3 maps
    every page in the background once the table is in the page cache (2 s,
    +98 MB of page tables): served 17:34–18:09 MSK and was rolled back —
    never-read text prefilled at the warm speed (7.40 s against 7.86–8.63 s)
    and the prompt logprobs of the two boots were bit-identical (14,843
    values), but decode did not gain and that boot's greedy texts differed in
    three of four tasks and its needle control flipped; v2's second boot
    matched base in py/rust/edit and differed late in sql. So the greedy texts
    are not a boot-stable gate: compare them cold, right after the warm. And
    v2 maps the table by itself — a first touch maps a 64 KiB window, 409
    rows, and 3.5 min of traffic left 59 % mapped — so v3 only shortens a
    young boot's penalty. Taken off the branch afterwards (18:32 MSK, on the
    user's word): the branch is v2's head again, v3's diff sits in
    `runs/ple-mmap-20261203/reader-v3.diff`. Also: the `structured` line of `sd_bench
    8` is a coin flip — eight copies of one prompt under greedy decoding
    settle into one of two continuations with different acceptance lengths
    (≈171 or ≈211 tok/s, on every build) — so 12-02's "−13 %" was the mode,
    not the reader. The autopsy showed what a decode step is made of:
    host-bound step preparation on every stage (the layers themselves run
    under CUDA graphs); attention metadata, ~10 ms of host work per step over
    the three stages, is the next lever. Things to keep: the mixed-step
    probe's `K` is the number of decoders alive in the window; prefill is
    measured only after "server 200 after the warm" — the boot's weight load
    evicts half the PLE — and decode only after a warm-up window.
    ([`runs/ple-mmap-reader-20261203.txt`](runs/ple-mmap-reader-20261203.txt),
    the profile: [`runs/mixed-step-profile-20261203.txt`](runs/mixed-step-profile-20261203.txt)).

19. **An exact kernel can be cheaper and still not move the step — take it for the
    exactness** (2026-12-03). With MTP every verification step of every *sampling*
    request runs `apply_top_k_top_p`, and the agent traffic samples: pi's qwen3.8
    profile sends top_p 0.95 / top_k 20 (thinking-off 0.7 / 0.8 / 20) and the
    model's `generation_config.json` (top_k 20 / top_p 0.95 / do_sample true) is
    the server default for requests that omit them — so the old Qrita
    pivot/Gaussian kernel, which is approximate, sat on the decode hot path.
    Upstream #66792 replaces it with an exact kernel (exactly k, the top-p mass
    exact to the FP32 rounding, ties by the lowest token id): 65–70 % cheaper on
    A100-class GPUs by the PR's table and 3–9× cheaper in our own microbench on a
    CMP 170HX at the rig's shapes (k=20: 5/40/80 rows 306/381/405 µs → 35/82/135;
    k=20 + p=0.95: 352/452/420 → 35/84/136). The patch does not apply as-is: main
    drifted in this corner between 11-28 and 12-03 (#65708), so 14 files went in
    verbatim, the kernel file whole, and the cpu.py/xpu.py hunks were dropped as
    no-ops here. Tests: lint clean; the CPU suite equals the base except the *old*
    test file's 114 Triton cases that fail on the CPU platform (the new file
    guards them); on GPU-1 (sm80) the whole sampler file is 198 passed / 7 failed /
    101 skipped, all 7 failures the pre-existing `TestFlashInferDistributionMatch`
    (the same 7 on the base tree), and the Triton classes, including the new
    exactness suite against an FP64 reference, are 168 passed / 1 skipped /
    0 failed. In production since 2026-12-03 22:36 MSK on the user's word («если по
    скорости плюс-минус так же — применить, качество лучше»): prompt logprobs and
    all four greedy texts bit-identical, battery acceptance 69.8 % against 69.9 %,
    needle found; speed: code N=1 233.1–233.7 → 231.0–232.0 tok/s (−0.6 %),
    prose/structured and the N=4 levels within noise, ms/step 19.2–19.8 (an aged
    baseline process) → 19.5–20.3 (fresh, and 19.9–20.3 in a re-arm on the warm
    process) — inside the day's fresh-boot band (19.15–20.06) but at its slow edge,
    because the ~0.3 ms the kernel saves was not what bounded the host-bound step
    (the same lesson as the PLE staging). Lesson: a cheaper GPU kernel on a
    host-bound step is a correctness win, not a speed one; measure the step, not
    the kernel, before promising speed.
    ([`runs/sampler-exact-20261203.txt`](runs/sampler-exact-20261203.txt)).

20. **A copy-run splitter can cost more than the copies — merge dims in memory
    order** (2026-12-04). A prefix hit that lands mid-block (prefix-match-unit
    16 below the 1728-token block) makes every request redirect its shared tail
    block through `copy_kv_cache_blocks_inplace`, and `_block_copy_runs` merged
    the trailing dims in the order the view lists them: the attention view is
    `[H, N, C]` over an LBNHC page stored `[N, H, C]`, so the merge broke at the
    first out-of-order dim and each contiguous page became 3,456 runs of 512 B —
    12 layers = 41,508 runs per copy, grid (41508, 53), 11.6 ms of GPU time
    ahead of the forward pass (upstream issue #71642 reports 42 ms for its
    nvfp4 profile on a 5060 Ti). Sorting the dims by decreasing stride merges a
    whole page: 48 runs, 0.19 ms, 61× less, byte-identical (dst == src verified
    at the rig's geometry on GPU 1; the geometry itself confirmed by the prod
    log's "Padding mamba page size by 3.10 %" and the 12 sparse-attention
    layers). In production since 2026-12-04 01:41 MSK (19 branches, 33 binds):
    prompt logprobs 0/862, all four greedy texts identical, battery acceptance
    69.8 % against 69.9 %, needle found, the step within noise (+0.3 % code and
    prose excluding the first post-boot run) — the saving sits below what the
    gates can resolve, the bench is the evidence.
    ([`runs/cow-runs-20261204.txt`](runs/cow-runs-20261204.txt)).
14. **A used server read cached-prefix turns slower — the engine's part was
    the PLE table, the API's part was tokenization** (found and closed
    2026-12-06; §15–17 of
    [`runs/marlin-canonical-all-lengths-20261206.txt`](runs/marlin-canonical-all-lengths-20261206.txt);
    replayed the same day, §3 of
    [`runs/followup-20261206.txt`](runs/followup-20261206.txt)): after about
    1,900 requests in an hour the ladder's 1-token resend read 0.206 →
    0.256 s, its tails +7…27 %, four parallel turns +9 % and eight +13 %.
    A resend is the time to the response headers (the API process:
    tokenization and the hand-over) plus the engine's part. **The engine's
    part was the PLE table**: 86 ms that night against 60 on a fresh boot,
    with 0.5 % of the table evicted and 12 GB of its rows read back from
    disk on demand in ten minutes — the same 17–20 ms for a step that meets
    a missing row as on the cold prefill (pitfall 12); since 13:23 MSK that
    day the table is locked and the limit is back at 72 GiB
    ([`runs/ple-lock-20261206.txt`](runs/ple-lock-20261206.txt)). **The
    headers' part was mostly tokenization, and no engine work shortens
    it**: a cached 77k-token turn was 146 ms of tokenization and 60 ms of
    engine, the 1M needle's cached turns 1.9 s of 2.5 — until the prefix
    tokenization cache (15:03 MSK that day): 8.6 ms to the headers now.
    Not the memory limit — filled to 0.1 GiB free by hand, the turn read
    the same — and not the clock (3,600 MHz all day). What looked like
    aging — the same tokenization 17–26 % dearer in an API process that
    had served a few thousand requests — is the hyperthread **sibling**:
    the same 77k tokens take 112 ms with the tokenizing thread's sibling
    idle and 220 ms with it busy, so whatever the scheduler puts there sets
    the price between those (`scripts/smt_side.sh`; §9 of
    [`runs/prefix-tokenization-cache-20261206.txt`](runs/prefix-tokenization-cache-20261206.txt)
    — the garbage collector and the size of the heap are measured out);
    that night's "the siblings idle" was read outside the tokenizations
    themselves. The night's further 25–40 ms did not come back in a replay
    and is most likely the same. The cache took about 140 ms off every turn
    of a 77k-token conversation and 1.8 s at 1M; a conversation's first
    request — a miss — now pays +20 % of its tokenization for the cache's
    64 KiB tail (offer 9: the 8 KiB tail is prepared). Still read turn
    TTFTs on a fresh boot, a ladder once per boot, with `ple_resident.py`
    at 100 %.
21. **A stage "blocked in receive, then it prepares" is not a serial cost
    when the peer sends at forward launch** — under CUDA graphs a pipeline
    stage posts the hop's metadata when it has LAUNCHED its forward, so the
    next stage's preparation already ran under that forward; removing the
    metadata exchange (offer 27, 2026-12-09) moved where PP1 and PP2 wait
    and nothing else. Before moving a receive, ask what the sender has
    finished when it returns. The same trial read a solo decode step for
    the first time (§8): about 7 ms of the first stage's own host work and
    then about 10 ms of GPU chain, strictly one after the other
    ([`runs/pp-hop-rows-20261209.txt`](runs/pp-hop-rows-20261209.txt)).
    And: run a change's own test file alone on the rig before the long
    suites and before any switch — the candidate's middle stage would have
    deadlocked PP ≥ 3 at its first step, found in 17 s; a suite that hangs
    or is killed leaves no FAILED lines, so "failing ids only on the fork:
    0" does not prove it ran — gate on pytest's own "N passed" line.

22. **A package upgrade in CT 101 took the next server restart down** — 9 min
    20 s on 2026-12-09. `nftables.service` there loaded only Debian's empty
    skeleton, and its stop is `nft flush ruleset`; `apt-get upgrade`
    restarted it, docker's iptables-nft chains went with the ruleset, the
    running container kept serving through docker-proxy — and the first
    `docker run -p` after that failed with 125, "Unable to enable DNAT
    rule". Fixes: the service is disabled; `switch-to.sh` checks
    `iptables -t nat -S DOCKER` before it stops anything (so do the trial
    driver and the watch's prep); a docker restart repairs the chains but
    stops the serving container — only together with a server restart. The
    same script is hardened against what I did while blinded by that
    night: a second switch beside a running one (a lock now), a signal to a
    switch (a kill still brings the fallback back; while the system shuts
    down it removes and launches nothing), and a status flag returned as a
    function's result (`ok=1` is false in a shell — the branch that gates a
    switch gets both of its ways tested on a mock first)
    ([`runs/switch-hardening-20261210.txt`](runs/switch-hardening-20261210.txt)).
23. **A mean of lane medians has a coin in it.** The sampled probe's
    structured lane (four copies of one prompt, 100 % acceptance) runs at
    about 183 or about 254 tok/s a request at N ≥ 8 — the two identical
    baselines of one night were 18 % apart there — and swings the six-lane
    mean by 3 %. Read the baselines' own spread per lane before a speed
    rule decides anything (offer 36,
    [`runs/draft-temperature-20261209.txt`](runs/draft-temperature-20261209.txt)).

## 10. Reproducing from scratch (short version)

1. Proxmox: create the CT (§2), pass the cards through, `swap 0`, install docker.
2. The production base since 2026-12-05: the Docker Hub nightly
   `vllm/vllm-openai:nightly-f8d35134050854e7f3fabae9d16a070d98132e05`, loaded
   as `vllm-jump-test:f8d35134` with the tests' own imports (pytest plugins,
   httpx, cohere, ruff — [`docker/jump-test.Dockerfile`](docker/jump-test.Dockerfile);
   a plain `docker pull` of it timed out on the multi-GiB layers, so
   `scripts/oci-fetch.py` fetched the image blob by blob with resume and
   digest checks instead, 248 s for 9.33 GiB compressed), and a checkout of
   `main@f8d35134` + `git apply patches/jump-increment-20261206.diff` in
   `/root/src/vllm-jump/develop-next` (production since 17:03 MSK that day;
   `/root/src/vllm-jump/next` is the same without the tool-key rule, kept as
   its rollback). The previous base (2026-11-29 → 12-05) stays
   on the rig as the rollback: the nightly
   `vllm/vllm-openai:nightly-70b67cf80585b671b57ea748232ff6c68e7ba4d7` as
   `vllm-jump-test:70b67cf8`, and `/root/src/vllm-jump/develop` = a checkout
   of `main@70b67cf805` + `git apply patches/jump-increment-20261129.diff`.
   The old stack stays available: the clee repo (Dockerfile) built as
   `vllm-sm80:q38fn` on the pinned nightly `7d0b4e57`, and `/root/src/vllm-sm80`
   = a checkout of that commit + `git apply patches/fork-increment-20261128.diff`.
3. Download the leoncca AWQ-g32 checkpoint (137 GB, verify SHA256SUMS) into
   `/home/models/qwen38fn-awq-g32`; chat_template → into the launcher configs.
4. Drop in `configs/` and `scripts/` from this repo: `run-qwen38fn-jump.sh` +
   `jump-1m-fp8-ssmbf16-mtp4-ngram.yml` start production (set the real API key
   on the server — the repo copies carry `<set-on-server>`);
   `run-qwen38fn.sh` + `awq-1m-fp8-ssmbf16-mtp4-ngram.yml` start the old
   stack; `switch-to.sh <launcher> <fallback launcher>` swaps stacks (§6).
5. `docker update --restart unless-stopped` after the first start; install the
   PLE autowarm (`scripts/ple-autowarm.sh` → `/root/qwen38fn/tools/`,
   `scripts/ple-autowarm.service` → `/etc/systemd/system/`,
   `systemctl enable --now ple-autowarm`) and the hourly tripwire record
   (`scripts/tripwire-log.sh` → `/root/qwen38fn/tools/`,
   `scripts/tripwire-log.{service,timer}` → `/etc/systemd/system/`,
   `systemctl enable --now tripwire-log.timer`).
6. Verify: single request → N=16 (`verify16.sh`) → prefill (`prefill.py`) →
   long agentic prompts with tools and history (multi-hour runs!) → the
   tripwire count of §6 is 0 and PLE residency is 100 %.

## 11. History

| Date | What happened |
|---|---|
| 10-24…26 | bring-up on the Intel W4A16 checkpoint; AWQ-g32 compared and chosen (§8); first fork patches |
| 10-27…30 | tuning series: prefix-cache knobs, LPT 2048, int8 hop, W4A16 draft head, mtp-fp8 draft, FN12 bounded prefill, PPMissingLayer, PP repartition ([`TUNING-2026-10-27.md`](TUNING-2026-10-27.md)) |
| 11-01 | DFlash 2 port; lane A/B (`runs/dflash-1m/`); tag `prod-dflash-k7-20261101` |
| 11-02 | dflash k5 held prod for one evening (tag `prod-dflash-k5-20261102`); the storm A/B put MTP-4 back the same night; `gpu-memory-utilization` 0.94→0.95 |
| 11-03…13 | both engine crashes found and fixed (replay COW, hash promotion); GDN fusion; parser hardening; n-gram lookup → prod default (11-11); hermes JSON bodies; tools-less guard |
| 11-14 | CT 101 memory 26 → 64 GiB; the SSE-chunks-vs-tokens false regression |
| 11-20 | first OTP fuse burn: 64 → 80 GiB per card |
| 11-26/27 | commercial burn + rebuild: 106–112 SM, PCIe Gen3, the A100 re-strap ([cmp-170hx-driver-fuse](https://github.com/givisok/cmp-170hx-driver-fuse)) |
| 11-28 | `decode-boundary-states` shipped (turn re-prefill 3,447 → 178 tokens); PLE autowarm; hourly tripwire; the fork published as `fork-increment-20261128.diff`; the base-jump prep (11 branches, CPU-verified) |
| 11-29 | GPU trial → **prod switched to `main@70b67cf805`** (tag `prod-mtp4-ngram-jump-20261129`); performance recorded (`runs/perf-20261129.txt`); CT 101 → 72 GiB; host updated to PVE 9.3.1 + kernel `7.0.14-31-z2p-pve` ([`runs/host-update-20261129.txt`](runs/host-update-20261129.txt)) |
| 11-30 | the run-to-run non-reproducibility found (Marlin MoE token order, upstream #52525) and **fixed in production** — single requests bit-reproducible at −1.7 % solo decode ([`runs/nondeterminism-20261130.txt`](runs/nondeterminism-20261130.txt), [`runs/marlin-order-trial-20261130.txt`](runs/marlin-order-trial-20261130.txt); tag `prod-mtp4-ngram-jump-marlin-order-20261130`); upstream #58449 tried on the user's word and **kept** — the MTP drafter's host-side metadata rebuilds gone, solo decode 230/175/259 tok/s, −4.7 % per verification step ([`runs/qsa-draft-meta-trial-20261130.txt`](runs/qsa-draft-meta-trial-20261130.txt); tag `prod-mtp4-ngram-jump-marlin-order-qsa-draft-meta-20261130`) |
| 12-01 | Humming MoE measured against Marlin on sm80 at our AWQ-g32 shapes (side container on the serving rig, no downtime) and **not taken**: it runs, but +6 % per layer at M=5 on an idle card (+13 % at production clocks), ±3 % to M=512, +16 % at M=2048, the same 1.355 GiB per layer, 20 s of JIT, and less invariant to batch composition than Marlin with the canonical token order ([`runs/humming-moe-sm80-20261201.txt`](runs/humming-moe-sm80-20261201.txt), harness beside it); upstream sweeps No.3–4: still no v0.34.1 tag, nothing to pull, #70750 merged but its dispatch skips sm80 ([`runs/upstream-sweep-20261130c.txt`](runs/upstream-sweep-20261130c.txt), [`runs/upstream-sweep-20261201.txt`](runs/upstream-sweep-20261201.txt)); the MTP-vs-DFlash-2 consensus recorded ([`runs/spec-decode-web-20261130.txt`](runs/spec-decode-web-20261130.txt)); the #70750 kernel then measured on sm80 in a side container (≈ 1 % of the solo step, accuracy unchanged) and **taken on the user's word** — in production since 20:22 MSK, step time 19.63 → 19.59 ms (inside the noise), acceptance/needles/`differ 0` unchanged, the fork at 14 branches / 24 binds ([`runs/hc-small-m-sm80-20261201.txt`](runs/hc-small-m-sm80-20261201.txt), [`runs/hc-small-m-trial-20261201.txt`](runs/hc-small-m-trial-20261201.txt); tag `prod-mtp4-ngram-jump-marlin-order-qsa-draft-meta-hc-sm80-20261201`); the N=6 profile: the step at 30.2 ms is GPU-bound in the MoE (431 µs per layer at M = 30), the hosts 56–70 % blocked, so host-side leads are downgraded ([`runs/n6-profile-20261201.txt`](runs/n6-profile-20261201.txt)) |
| 12-02 | sweep No.5: **`v0.35.0rc0` tagged 12-01 21:27 MSK, and 0.34.1 will not exist** — the rebase target is the v0.35.0 final (≈ 12-06; no rc image exists), main +31 with nothing for the rig ([`runs/upstream-sweep-20261202.txt`](runs/upstream-sweep-20261202.txt)); upstream #52905 (the GDN causal conv in fp32, two lines) **taken on the user's word** — in production since 10:36 MSK, prompt logprobs unchanged (pure prefill is another kernel), decode deterministic, acceptance 69.0 → 69.8 %, solo speed flat, the fork at 15 branches / 25 binds ([`runs/gdn-conv-fp32-trial-20261202.txt`](runs/gdn-conv-fp32-trial-20261202.txt)); sweep No.6 (17:25 MSK): main +50, no rc1, nothing for the rig — #71242 (QSA ring capacity) and #70838 (Mamba state on the common grid) are inert on the 1728/8 geometry, the fork over main keeps its three known conflicts; watch #71326 (adaptive verification, draft) ([`runs/upstream-sweep-20261202b.txt`](runs/upstream-sweep-20261202b.txt)); sweep No.7 (20:15 MSK): main +13, no rc1, nothing for the rig — #64621 (FlashInfer GDN prefill route; the rig logs `Triton/FLA GDN prefill kernel`, sm80 never takes FlashInfer) and #65510 (ReplaySSM page layout; ReplaySSM is off) are unreachable; found outside main: the serving chain drops a literal `</think>` inside a tool-call argument on every whole-output parse (non-streaming chat, Responses finalization) while per-token streaming keeps it (upstream #61206 / #61217) — reproduced on the prod build with a parser probe, the fix went in the same evening (next clause) ([`runs/upstream-sweep-20261202c.txt`](runs/upstream-sweep-20261202c.txt)); upstream #61217 (a non-tool marker inside a skipped tool span is forwarded to the tool pass: a `</think>` quoted in a tool-call argument survives the whole-output parse) **taken on the user's word** — in production since 21:34 MSK after a 216 s relaunch, tests red 9 → green 183, `tests/parser` + `tests/reasoning`: failing ids 652 = 652 on develop and on the branch, the deployed file replayed in the serving container (thinking on, whole output 10/10 lost → kept), speed unchanged, the fork at 16 branches / the same 25 binds; two refinements: the hole is the thinking-on lane only, and the model itself cannot emit the tag into an argument, so the live canaries are regression checks; pi's AGENTS.md think-tag rule narrowed, not removed ([`runs/parser-skipped-span-20261202.txt`](runs/parser-skipped-span-20261202.txt); tag `prod-mtp4-ngram-jump-marlin-order-qsa-draft-meta-hc-sm80-gdn-conv-fp32-parser-markers-20261202`) |
| 12-03 | sweep No.8: main +43, nothing on our path ([`runs/upstream-sweep-20261203.txt`](runs/upstream-sweep-20261203.txt)); #71495 measured on the word and **closed** (≤1.7 ms per mixed step) — its probe found prefill host-bound: the PLE row reader 34 % of every solo prefill step, mixed steps fully eager ([`runs/mixed-step-profile-20261203.txt`](runs/mixed-step-profile-20261203.txt)); lever L1 **in production since 13:27 MSK** — the reader gathers rows from mappings: real-text cold prefill −27 % (139K: 10.6 → 7.7 s), the storm's step −23 %, outputs bit-identical; the first version cost decode ~3 % and a 1 s page-cache check every 30 s; 15:00–18:20 MSK: the decode autopsy on the user's word (a decode step is host-bound step preparation on every stage; next lever: attention metadata), **reader v2 in production since 16:27 MSK** (one take per contiguous run of shards for any batch, a sampled check): outputs bit-identical, decode +1…+2 % over the old reader, no hitches; reader v3 (pages mapped in the background: a row's first touch through a mapping is a minor fault as dear as the old read) served 17:34–18:09 MSK on the word and was **rolled back**: never-read text at the warm speed and prefill logprobs bit-identical, but no decode gain and three of four greedy texts plus the needle control differed from every other boot (v2 back since 18:12 MSK; v3 taken off the branch at 18:32 MSK on the user's word, its diff kept with the record) ([`runs/ple-mmap-reader-20261203.txt`](runs/ple-mmap-reader-20261203.txt)); 22:00–23:05 MSK: the **#66792 exact top-k/top-p kernel** ported onto this base and trialled on the user's word (14 files verbatim + the kernel file whole; lint clean, the exactness suite 168/168 on sm80, the 7 FlashInfer failures reproduced on the base) — **in production since 22:36 MSK**: outputs bit-identical (prompt logprobs, all four greedy texts), battery 69.8 vs 69.9 %, speed within noise (the kernel 3–9× cheaper in the microbench, the step 19.4 ± 0.4 ms flat, code N=1 −0.6 %), kept for the exactness on the user's word (18 branches, 32 binds); tag `prod-mtp4-ngram-jump-marlin-order-qsa-draft-meta-hc-sm80-gdn-conv-fp32-parser-markers-ple-mmap-reader-sampler-exact-20261203`) |
| 12-04 | sweep No.10: main +23, zero of the fork's 47 files touched, nothing to take; `v0.35.0rc0` is still the only release (main 184 past the tag). The one new item on our path is upstream issue **#71642** — the copy-on-write run splitter: measured at the rig's own geometry on GPU 1 (side container, no downtime) 41,508 runs of 512 B per partial-hit copy, **11.6 ms → 48 runs, 0.19 ms** with the stride-sorted merge, bytes identical. **In production since 01:41 MSK** (19 branches, 33 binds): outputs bit-identical (prompt logprobs 0/862, 4/4 greedy texts, battery 69.8 vs 69.9 %, needle found), the step within noise; the first relaunch (22:33 UTC) was a no-op because the merge ran before the branch was committed — the real one 22:37 UTC, 218 s ([`runs/cow-runs-20261204.txt`](runs/cow-runs-20261204.txt), [`runs/upstream-sweep-20261204.txt`](runs/upstream-sweep-20261204.txt)) |
| 12-05 | sweep No.14: **#71659 Qwen4 MoE merged** → the fork re-ported onto `main@f8d35134` and tested (CPU suites: zero fork-only failing ids; GPU test sets identical to the stock tree's; a server-down trial and two diagnostic windows: faster everywhere, temperature-0 quality identical — [`runs/base-jump-next-20261205.txt`](runs/base-jump-next-20261205.txt)); **prod switched 15:59 MSK**, KV pool 8,518,855; the parser's verdicts on eight fixed tool-call bodies identical to the old base's; the history rebuilt on the new base (`jump/develop` `0a702de3e1`, tree-identical to production; `switch-to.sh` replaces `switch-stack.sh`) — [`runs/base-jump-switch-20261205.txt`](runs/base-jump-switch-20261205.txt). Found on the way: the token that decides between `{"name": …}` and `{"<tool>": …}` in a hermes-style turn is a knife-edge of the model (0.35 … 0.96 for the same position on one stack, by computation path and boot); in that boot 40 % of sampled answers to this prompt come back without a call, because the parser drops the name-as-key spelling on both bases. **The tool-key rule in production since 17:47 MSK** (`jump/develop` `cc828144a7` in `develop-next`): a body `{"<tool>": {...}}` is a call to that tool — before, 5–40 % of a boot's answers to a hermes-style turn came back without one; the first version (17:03 MSK) cut the streamed arguments when a regex-forced body spelled `</tool_call>` out as text (the model's own output never does), fixed the same hour; the image's stock parser recovers no JSON body at all; the `>` glued to the name and the arguments nested one level deeper found and left for the user's word; **the spellings around the body taken on it, in production since 19:14 MSK** (`jump/develop` `a5313cee17`): markup after the closed object broke the parse at the tool-call close (a canonical body's streamed arguments included); the model's own raw bodies of three boots (200 each) replayed through the chain — 21, 24 and 13 not a complete call before, 3, 5 and 3 after, the rest bodies the model itself broke; 116 of 120 answers a complete call — [`runs/parser-tool-key-20261205.txt`](runs/parser-tool-key-20261205.txt); tags `prod-mtp4-ngram-jump-f8d35134-marlin-order-hc-sm80-gdn-conv-fp32-parser-markers-ple-mmap-reader-qwen4-parser-tool-key-20261205` and `…-tool-key-spellings-20261205`; **sweep No.15** (main `281bfa5e31`, 28 past the base; #72081 will reject `prefix-cache-retention-interval` at the next base move; the pre-flight onto that main done) and **text after tool calls kept in non-stream since 21:03 MSK** (upstream #72084 taken early, `jump/develop` `acba59344a`, overlay 29 files) — [`runs/upstream-sweep-20261205b.txt`](runs/upstream-sweep-20261205b.txt), [`runs/parser-trailing-content-20261205.txt`](runs/parser-trailing-content-20261205.txt); **the Triton hyperconnection kernel from 32 tokens since 22:40 MSK** (upstream #71906 taken early, `jump/develop` `2cabe59d6e`; bitwise; both stacks measured on fresh boots that night; a finding of the night: the last prefill chunk of 2,040–3,456 tokens is not reproducible run to run) — [`runs/hc-triton-sm8x-20261205.txt`](runs/hc-triton-sm8x-20261205.txt); tag `prod-mtp4-ngram-jump-f8d35134-marlin-order-hc-sm80-gdn-conv-fp32-parser-markers-ple-mmap-reader-qwen4-parser-tool-key-spellings-nonstream-text-hc-triton-20261205` |
| 12-06 | the last prefill chunk's non-reproducibility found and **fixed in production since 02:51:47 MSK** (`jump/develop` `2dce32109a`): the canonical token order of 11-30 ran only where the buffer of sorted ids was a multiple of the block size — about half of the prompt lengths — and the Marlin kernel's order dependence (upstream #52525; #52532 still open) came through everywhere else; the kernel runs for every length now — 43 of 43 prompt lengths identical over three runs, the 673k-token corpus identical run to run and its head identical to the day before, speed inside the lanes' bands, deep check 0 FAIL; the same night the whole usual set ran on it and a fresh-boot A/B beside the tree before the fix (§15–16): every gate green, the fix costs nothing the reps resolve, lone greedy replies stable across boots; upstream tracker (§12): #52525 open, the fix PRs #52532/#48032 open and unmerged — the fork's kernel stays at the next base move; prod tag `prod-mtp4-ngram-jump-f8d35134-marlin-order-hc-sm80-gdn-conv-fp32-parser-markers-ple-mmap-reader-qwen4-parser-tool-key-spellings-nonstream-text-hc-triton-marlin-all-lengths-20261206`; the same kernel with **one warp at the block of 64 in production since 10:41:05 MSK** (`jump/develop` `7a0af7b49f`, the restart 10:36:21–10:41:05): a third less GPU time at those sizes, bitwise the same output, the whole usual set green on it, the prefill's TTFT within the lanes' spread (the bound is −0.6 %: the stages overlap) ([`runs/marlin-canonical-block64-warps1-20261206.txt`](runs/marlin-canonical-block64-warps1-20261206.txt)); prod tag `prod-mtp4-ngram-jump-f8d35134-marlin-order-hc-sm80-gdn-conv-fp32-parser-markers-ple-mmap-reader-qwen4-parser-tool-key-spellings-nonstream-text-hc-triton-marlin-all-lengths-warps1-block64-20261206`; CT 101's memory limit raised 72 → 78 GiB live at 09:56 MSK and the probes' question caps raised (900/400 → 2,000/1,000 tokens), and the "used server" of that night replayed and taken
apart — its engine half the evicted PLE table, a cached long turn 70 %
tokenization, the memory limit not it; offers 7 (a prefix tokenization
cache) and 8 open — on the user's «Делай все что написал» ([`runs/followup-20261206.txt`](runs/followup-20261206.txt); [`runs/marlin-canonical-all-lengths-20261206.txt`](runs/marlin-canonical-all-lengths-20261206.txt)); later that day, on «Делаем вариант A … и делаем пункты 7 и 8»: **the PLE table made unevictable and CT 101 back at 72 GiB** (`ple-lock.service` since 13:23:49 MSK — the table was plain page cache and the first thing reclaim took at the limit; filled to its limit twice by hand, the container kept 100 % of it; [`runs/ple-lock-20261206.txt`](runs/ple-lock-20261206.txt)) and **the prefix tokenization cache in production since 15:03:30 MSK** (`jump/develop` `a2184930ac`: the API process had tokenized a growing conversation's whole history again on every turn — a cached 77k-token turn 159.6 → 8.6 ms to the headers and 219 → 66 ms to the first token, a conversation growing to 86k tokens 208 → 10 ms; exact by construction and checked per tokenizer, on a schedule in production with a fail-safe, and by its gates; two switches of 218 s; the whole usual set green with one explained line of the parser check, a sampled request; offer 8 closed — the tokenization's "aging" is the hyperthread sibling, 112 ms alone against 220 with it busy; offer 9 prepared and not deployed — a miss's +20 % for its 64 KiB tail; found — the engine's cold and cached runs of one prompt give a different greedy reply on 2 of 5 prompts (offer 12), and the parser check's sampled request fails 0.7 % cached, 2.6 % cold (offer 10); offer 12 searched upstream — known, root-caused in vLLM's PR #45819, every fix an open PR, nothing to take — and the quality gates' facts equal on both paths, the wording not (§13–14); [`runs/prefix-tokenization-cache-20261206.txt`](runs/prefix-tokenization-cache-20261206.txt)); sweep No.16 (18:30–18:55 MSK): **a new nightly `c0e35334` (12-06 07:09Z), 52 commits past the base — a base move is available again**; nothing to pull without it (68 commits read, none changes the rig today); dry run: one textual conflict in `hyperconnection.py` (the file is production's once resolved), the pre-flight patch for the nightly is ready, and the move takes the retention interval off the yml (#72081) ([`runs/upstream-sweep-20261206.txt`](runs/upstream-sweep-20261206.txt)); on «А по улучшению качества есть что то ?»: upstream has nothing for accuracy in the rig's lane, and on the rig **the QSA query has been FP8 since the 12-05 base move — the BF16-Q switch of 11-30 was not carried at it** (small by upstream's numbers, free to give back; its patch conflicts in 5 of 6 files on the current base) — offered as 14, tried the next night and **rolled back**: the model's likelihood on prose is higher with FP8 Q (the 12-07 row); offers 15–17 open (record §11); prod tag `prod-mtp4-ngram-jump-f8d35134-prefix-tokenize-cache-ple-mlock-marlin-order-hc-sm80-gdn-conv-fp32-parser-markers-ple-mmap-reader-qwen4-parser-tool-key-spellings-nonstream-text-hc-triton-marlin-all-lengths-warps1-block64-20261206` |
| 12-07 | **BF16 Q in the QSA attention tried and rolled back** — on «Попробуй давай, но пожалуйста проверь скорость и тесты»: the 11-30 switch ported onto `f8d35134` (`jump/develop` `a57d9f05ed`, in production 00:07:15–01:09:38 MSK; 54 + 8 tests, the CPU and GPU suites equal to the stock tree's), the whole usual set on it green on every gate, its speed inside the lanes' bands, and **the code battery's MTP acceptance back at 69.9 % from 64.4 %** — 5.5 points the base move of 12-05 had taken off unseen (69.8 % until then; it is #70349's FP8 Q). And its teacher-forced logprobs lower where it was meant to help: prose −2.0645 a token against −2.0340 with FP8 Q (+3.1 % perplexity) and −2.0268 on the old base, Russian −1.7295 against −1.7252, code equal — bit-reproducible numbers (the control arm equals the baseline at every position), so the change itself. **Rolled back at 02:51 MSK to `a2184930ac` and the launcher without the knob**: the state it went back to was then measured again in full (2,216 requests, 0 errors) — teacher-forced files, reference sha and the battery's 64.4 % all the baseline's, the speed in its bands. The night's price: **18 min 41 s down (01:09:38–01:28:19)** — the documented way back, `QSA_FP8_Q=1`, had never been booted and did not boot (the warm-up's FP8 Q pointer below sm_89; fixed, proven beside the serving container: `scripts/qsa_warmcheck.sh`) — and three switches of 3.5 min each (29 min down in all). Open at the time: why prose likes the rounded query and the draft head does not, and what in the base move cost prose 0.038 with Q held in BF16 (offers 18–19; where they stand is the next row) ([`runs/qsa-bf16-q-sm80-20261206.txt`](runs/qsa-bf16-q-sm80-20261206.txt)); no prod tag — nothing of it served past the night |
| 12-07 | **The reference evening: production's numerics are the best this base can run** — on «Делай», after the morning's recommendation: three boots, each with one term of production taken off or swapped (the int8 PP handoff, the YaRN override, the KV cache's dtype), 72 s of teacher-forced measurement an arm (the measure is bit-reproducible, so no 56-minute set per arm), 14 min 5 s down in all (08:12–08:33 MSK), back on production and checked. Russian / prose / code against production: the handoff off — equal / +0.0013 / −0.0013 (free in quality); a BF16 KV cache — +0.0006 / −0.0069 / −0.0046 for half the KV pool (no gain); the YaRN override off — +0.0027 / −0.0425, and **the worker died on the 673k corpus**: without rope scaling the rotary cache covers 262,144 positions only, and the API process stays up on a dead engine (nothing restarts it). The old base keeps +0.0072 on prose and is 0.0085 behind on code; so offers 15, 16 and 19a are closed (keep FP8 Q — the night's −0.030 was BF16 Q against the FP8 cache, a path production does not run) and the quality lever left is the weights. The measure is likelihood, not answers: a measure of answers is offer 20, a watchdog for an engine dying while serving is offer 21. **Offer 18 done first**: `switch-to.sh` now ends the wait at the second "Engine core initialization failed" in the container's log — six scenarios in a local harness, then live: a boot made to fail was given up after 20 s and its fallback was serving 198 s later; in the night's incident it would have saved 9 min 37 s. The whole usual set on the returned production (08:35–09:31 MSK, 2,207 requests, 0 errors): teacher-forced files and the reference sha the baseline's bit for bit, needles 18/18, recall 30/0/0 on both paths (the gate draws a new fixture every run — offer 22), the speed in its bands (its one reading above them, the N=8 parallel wall, was 3.824 s ten groups later); the parser check's sampled `tools_auto` failed once (offer 10) and was clean on the rerun. ([`runs/reference-evening-20261207.txt`](runs/reference-evening-20261207.txt)); no prod tag — production's state did not change, only the script |
| 12-07 | **The upstream watch: the sweep as a scheduled run** — on «Да записывай в память. Давай автоматизируем чтоб проверяло main ветки и тянуло тестило если что то норм есть», with production left as it is and waiting for main: the sweep is one command. A tick ([`scripts/upstream-check.py`](scripts/upstream-check.py), 2 s, no call to the GitHub API) reads main and the newest nightly, lays the commits since production's base by the sweeps' lanes, names the fork files upstream touched, runs the real dry run (the same `merge-tree` move as the 12-05/06 pre-flights) and gives one of four verdicts: `wait`, `tested`, `port-by-hand`, `pull`. The rig is loaded only for a `pull` — a clean dry run, and either a watch-list PR merged into the nightly or 7 days since the last tested base: [`scripts/upstream-run.sh`](scripts/upstream-run.sh) carries the scripts and the diff to CT 101 through [`scripts/ct.sh`](scripts/ct.sh), and [`scripts/upstream-prep.sh`](scripts/upstream-prep.sh) runs there detached — preconditions (production's image, launcher, yml and tree by their hashes, health, the hour, free disk, the PLE table locked, headroom to the holder's guard line, two quiet minutes), the nightly's image (`oci-fetch.py` → `docker load` → the test layer), two worktrees (stock at the nightly, the fork's increment as one commit on `jump/watch-<date>`), ruff, the production yml parsed against the new base in the serving container's own environment, the CPU suites stock against the fork one container at a time under a watchdog on the guard line, and the QSA warm check on GPU 1 — beside a serving container that is never stopped or switched. The first candidate's conflict (`hyperconnection.py`) is settled by rule when it is of one kind: upstream added what the fork already carries. Rehearsed on the real host with the nightly `899943466f` (86 commits past the base, 3 of the fork's 58 files touched upstream): fourteen starts were needed, ten of them stopped by the watchdog the moment the server was used again — the rig was in use from the afternoon past midnight, and a whole run needs about 70 quiet minutes — until the suites were made resumable (what an earlier start of the day finished is kept) and the fourteenth ran to the end in 24 minutes (01:29–01:53 MSK, 12-08): the comparison, the second look at ids that fail on the fork tree only, the warm check, the verdict, the state. **The first verdict: on this base four tests of the fork fail that pass on the stock tree** — the retention-interval cases of `test_decode_resume_fine_hash_unit.py`, each collected by two suites, failing again on the second run, all with #72081's error — and the production yml is refused for the same reason; everything else is the stock tree's result to the id. The stock tree's suites ran to the end four times with the same numbers; the suites take 3.2 GiB at the most (a 4g cap, and no start under 5 GiB of headroom).  The first run found five things to fix before the suites (their preflight's files, the config check's environment, the lint count, a stop taken for a verdict, a follower ending early), and a later attempt was stopped by the quiet gate while the server was in use — as designed. Production untouched throughout: restarts 0, health 200, PLE 100 %. Found on the way: the PLE holder takes its whole lock again over a few lost pages and re-reads 18–47 GiB of the table at every server start and under heavy file traffic (offer 23). Nothing is committed by a tick; a server-down trial stays the user's word ([`runs/upstream-watch-20261207.txt`](runs/upstream-watch-20261207.txt); [scripts/README.md](scripts/README.md), "Upstream watch") |
| 12-09 | **The PP hop without its metadata exchange tried and not kept** — on «Давай затестируем, только обязательно шторм тоже надо протестировать. И под нагрузкой как оно будет», after a look at kprinssu/vllm-170hx (Morrowmake's layout under a new maintainer; his PP3 line for Qwen4-35B-A3B): a `PPTransport` that takes the hop's row count from the scheduler output (`VLLM_PP_HOP_ROWS_HINT`, off by default; the layout exchanged once per stage boundary, then one NCCL isend / irecv per tensor a step; 12 CPU tests, three stages over a fake rendezvous and over gloo) served 09:02:52–10:05:24 MSK as a side branch of `a2184930ac`. The whole usual set on it: every gate bit-identical, solo 243.0 / 182.1 / 285.0 tok/s against 243.4 / 182.7 / 286.4 on the production fresh boot right after (−0.2…−0.5 %; the threshold was 3 %), the step 18.47 against 18.81 ms, N=8, N=16 and the storm (a 139K cold prompt beside four decoders: TTFT 15.45 and 15.46 s, 9.0k tok/s, preemptions 0) in their bands — **no gain, not kept by the rule announced before the trial**; production back on the same launcher, the usual set on it read as production. **Why: the stock sender posts its metadata when it LAUNCHES its forward (CUDA graphs are asynchronous), so the next stage's preparation already ran under the previous stage's GPU forward** — the premise taken from the py-spy profiles was wrong; the change only moves where PP1 and PP2 wait. What the three solo profiles do establish (§8): **a solo decode step (17.2–17.6 ms) is about 7 ms of the first stage's own host work and then about 10.3 ms of GPU chain, strictly one after the other**, because that host work starts only when the previous step's samples are back (the `stage_host_rows` sync); at N ≥ 3 the pipeline is full and the first stage's host bounds the engine step. Found before anything ran: one handshake flag for both boundaries of the middle stage would have deadlocked PP ≥ 3 at its first step. The night's automatic host update (kernel `7.0.14-32-z2p-pve`) moved no number. Open: the attention metadata before that sync on the first stage (offer 30, solo only, a ceiling of about 2 ms a step) and a profiler trace of the GPU chain (offer 31) ([`runs/pp-hop-rows-20261209.txt`](runs/pp-hop-rows-20261209.txt)); in the evening and at night **offer 26 — greedy against probabilistic drafts under the agents' sampling**: three attempts lost before the fourth ran (a driver bug, the stop for the host's reboot, and **9 min 20 s down** after an `apt-get upgrade` in CT 101 flushed docker's chains), then five arms clean — `draft_sample_method: probabilistic` lifts the sampled acceptance from 53.7 to 57.6 % at the same step time with every gate bit-identical; in production since 12-10 ([`runs/draft-temperature-20261209.txt`](runs/draft-temperature-20261209.txt)) |
| 12-11 | **Offer 56, the test: #69488's claim asked of the rig's own stack - `bi_probe.py` joins the usual set (written and mock-tested 19:50–20:25 MSK; not run on the rig)** — on «Главное: #69488 вот это интересно может сюда же в наши тесты добавить?». The probe (HTTP only, no restart) takes one greedy request and gives it company - six sampled streams, a cold prompt of 200,000 tokens still prefilling, both - and compares every answer with its control's by text, tokens and the logprobs of the chosen tokens, printing the control's margin to the runner-up at the first differing token; a second set takes a 65,536-token prompt's logprobs cold and whole, cold again while another prompt prefills beside it, and from a prefix-cache hit. The criteria were written into the file before any number was read: `INVARIANT`, `NOT INVARIANT`, `NO READING` (a control that differs, a company that gave no request beside it, nothing asked; exit 2); a request whose company was not open at both of its ends is not a reading beside it. `tests/bi-probe-mock-test.sh`: 15 cases on a stand-in server in the response's real format, one of them through the battery's real file - 87 checks, 0 failed in six runs (among what they found: the stand-in leaving out the prompt's own token; the probe dropping the text's difference from a line without logprobs; **a control that could not be read counted as a difference instead of no reading** - fixed, and two cases now hold it: a server that refuses logprobs with generation, and one that fails every request with generation). Part D6 of `fullchain.sh` (this copy) calls it. **What it is not:** a gate or a fix - production of 12-11 is known to answer NOT INVARIANT beside decoders - and not the PR's code (it refuses speculative decoding under its switch). The reading on the server (estimated at 3–4 min of load) and carrying the two files to the rig wait for the word ([`runs/prepared-no-gpu-20261211.txt`](runs/prepared-no-gpu-20261211.txt), "The test of offer 56") |
| 12-11 | **A look at upstream at 19:34 MSK: the nightly unchanged, main 30 past it; `VLLM_BATCH_INVARIANT` corrected; offer 56 (nothing started on the rig)** — on «а сейчас глянь че прилетело еще». Since the 18:30 tick main gained three commits: #73407 (image tiling for two vision models — not ours), #73121 (lm_head LoRA on Qwen4Exp: five lines in `qwen4_exp/nvidia/model.py`, an attribute read by LoRA's code only, and LoRA is not served on the rig), #72602 (a refactor of adaptive verification, a path the production config does not turn on). Main past the nightly now touches three of the prepared port's 59 files (`renderers/hf.py`, `core/sched/scheduler.py`, `qwen4_exp/nvidia/model.py`); none of the three commits is in `b940971320`, so the patch stands for that base. Of the 32 PRs read through GitHub's API (the 27 of the watch-list and five with a direct stake) five carry today's date; the one that matters is **#69488, batch invariance for the Qwen GDN layers** (its three commits all carry 02:19, two force pushes, CI started at 13:35; mergeable): it claims that under `VLLM_BATCH_INVARIANT=1` a Qwen3.8 request gets the same bits alone or beside any mix of prefills and decodes, and names where the GDN layer gives a token other bits on main — the FLA chunk autotune (`num_warps` picked by autotune key, and the picks round differently), decodes taking other kernels beside prefills (the packed recurrent decode is on by default), the prefill chunk split, a norm's warp count. None of it is in offer 55's probe (router, hc, lm_head, Marlin MoE) → **offer 56**: read first, without a GPU, which kernels a decode row takes under MTP-4 in a decode-only step and in a mixed one; then add the GDN layer and the norms to the probe. The switch itself is no lever: on main it refuses a model with GDN layers, and #69488 refuses speculative decoding under it. **Corrected:** the 15:10 record said `VLLM_BATCH_INVARIANT` needs compute capability 9.0 — the docs on both bases say 8.0 or higher, and on SM80 the mode installs Triton persistent matmul overrides. Also seen: #71295 silent since its merge day; #71944 (CRLF in tool-call arguments) has conflicts; #72073 (prompt_embeds overlay for drafters) merged main to settle its conflict with #72685 ([`runs/prepared-no-gpu-20261211.txt`](runs/prepared-no-gpu-20261211.txt), "A look at 19:34 MSK") |
| 12-11 | **Prepared without the GPU: the fork on the nightly b940971320, checked statically (12:40–15:10 MSK, nothing rolled out)** — on «подготваливай все пока что без раскатки на GPU т.к. сервер запущен»: the fork's increment with the hand-off fix onto `b940971320` (59 files, +7067/−191, no conflict; applies to a clean tree; 59 of 59 compile). Three static checks with a self-test ([`scripts/port-checks/`](scripts/port-checks/)): 147 names and 0 missing; 184 calls, 61 overrides, 6 `super()` and 0 suspects; 6 changed and 3 removed upstream signatures, 1 new upstream call (valid); ruff's 75 findings are the fork's known ones. Prepared too, not rolled out: the engine fix (the kit's main `e907011`, not installed on the host), offer 52's upstream text (a draft), offer 55's batch-shape probe (self-tested on a CPU, not run on a GPU). Waits for the word: `install.sh`, the rig's half of the port, the trial with the server down, the probe on GPU 1, sending the text. |
| 12-11 | **The host's kernel 7.0.14-33-z2p: built from the wrong commit, refused by its gate (10:00–11:40 MSK, nothing changed on the host)** — on «Перегружал сервер чтоб ядро обновилось, и посмотри что там есть из нового»: nothing had been rebooted (the host up since 12-09 18:51 on 7.0.14-32-z2p). The nightly pass built the twin and its pre-reboot gate refused it (`sata_inic162x.ko`); both kernels of 7.0.14-33 are parked. The box needs no such driver (NVMe, ASMedia on `ahci`). The cause: `release_commit()` takes master's head of 12-09 (the kernel source Ubuntu-7.0.0-51.51, no Initio driver) instead of the release's commits of 12-06 (source d28b7c099). My explanation of 10:05 and the first option of 10:13 were wrong. The fix belongs to the engine; the way is the user's call; the finding is in the kit's repository too (dda77bc). Upstream at 10:02: nightly unchanged, main +96, six conflicting files. ([`runs/host-kernel-gate-20261211.txt`](runs/host-kernel-gate-20261211.txt)) |
| 12-11 | **Offer 54: greedy ×2 — the fix cleared; a greedy answer depends on who decodes beside it, on production too (08:56–09:22 MSK, 22 min of downtime in two windows)** — on «Делай сейчас». Two boots of the candidate (the fix tree and the tree without it, the gated config): alone 14 of 14 pairs identical on both (1136 bytes); beside other requests the answer changes on both. The control on production: 5 of 5 pairs differ beside six decoding streams, 6 of 6 alone identical (1288 bytes) — my interim "the new base's" of 09:17 withdrawn at 09:36. The trial's 1188-against-1136 is not a shown regression (the same arm's second battery identical; 28 of 28 lone pairs since). The four probes on both trees: the Hermes tool call right in 41 % against production's 70 %, raw completions equal — the loss is in the tools path. Two leads closed by reading the code. `greedy-check.py`, `greedy-under-load.py` (corrected after the windows, mocked: 29 checks), the `POST49` knob of `w49.sh`. The fix's standing restored. New: offer 55 ([`runs/offer54-20261211.txt`](runs/offer54-20261211.txt)) |
| 12-11 | **Offer 50: the full trial on the fix tree — not switchable (05:53–06:58 MSK, 24 min of downtime)** — on «Делай все что надо. Чтоб к 9 утра был готовый для работы сервер» and «Если новая база даёт улучшения то можно переключить. Но это по тестам надо смотреть, чтоб не было регрессии». Improvements: the draft acceptance at T=0 64.6 → 71.0 %, solo decode +1.6…+4.5 %, N=6 +2.2 %, the cached-tail TTFT −2…−7 %, the parallel turns at N=8 from −19 % to −5.3 %, recall FIRST/LAST 6/6. Regressions, each enough under the word: sd_bench N=8 −5.9 %; code −0.0119 and prose −0.0127 nat/token with the gated config (floor −0.010); **greedy ×2 not byte-identical on the candidate** (the cause is open: the fix or the base with the retention null — offer 54; the fix's standing is withdrawn until then). The storm at six decoders is no evidence: production's own next draw was 16.69 s. Production back at 06:57:42 and verified. Three of mine around the kept window: the first version of the guard started, the watcher's mock fed un-stamped lines, the hand script without the probes' directory — the kit corrected, red → green. New: offers 53 (the host's new kernel fails its pre-reboot gate) and 54 ([`runs/trial49-20261211.txt`](runs/trial49-20261211.txt)) |
| 12-11 | **Offer 49: the hand-off of the pipeline found, fixed and measured (01:05–03:00 MSK, 31 min of downtime in three windows)** — on «Делай до 9 утра можешь не спрашивать делай все.»: the GPU trace of the candidate (the torch profiler through `/start_profile`) shows its first stage waiting 108–111 ms of every mixed step in the stream sync for the ring's broadcast, which cannot end before the second stage posts the same slot — upstream's new deferral of the sampled-token receive (`PPHandler.receive`, between `f8d35134` and `a7969e711d`) met by the fork's stream sync at the start of a step; the pipeline ran two stages wide. **Fix: post the receive at once on every transport** (`jump/fix49-pp-recv-post-at-once`, `72d3dddcf9`; 14 of 14 tests, 3 fail without it). With it a cold prompt beside six decoders is 16.2–16.6 s against 29.6 (production 14.9–15.8), beside eight 15.05–15.48 against 24.0; the lanes inside production's spread or below it; the trace of the fixed tree: three stages at once, the sync empty. Production verified after each window (logprobs identical in every band). The engine died once, at a second profiler stop of one boot, after its traces were written. Prepared for a word: the full trial on the fix tree (`trial49.sh`) and the storm draws on the candidate it keeps (`trial49-kept.sh`). New: offers 50–52 ([`runs/offer49-20261211.txt`](runs/offer49-20261211.txt)) |
| 12-11 | **Offer 46, the py-spy window on the candidate (00:11–00:59 MSK, 19 min of downtime in two windows): the loss of the base move sits in the hand-off between the pipeline's stages** — a cold prompt beside six decoders takes 29.6 s against production's 15.5 (413 against 281 ms a step); in pure decode 5–9 ms a step in the slow regime; no stage's host work is larger. The first window was lost to an ungated config (`…-ngram-idx.yml` keeps retention 17280 — the next trial's config is `…-a1-rnull-idx.yml`); the wrapper now gates the very yml before the stop. Production verified after both windows (logprobs byte-identical). New: offer 49 ([`runs/pyspy-window-20261211.txt`](runs/pyspy-window-20261211.txt)) |
| 12-10 | **Probabilistic drafts in production since 09:26:27 MSK** — `draft_sample_method: probabilistic` in the yml (offer 26, on «Делай как считаешь нужным»): under the agents' sampling +3.9 pp of the draft tokens accepted (53.7 → 57.6 %), the step as long as before, every gate bit-identical; the whole usual set green before the switch (08:24–09:21) and after it (09:27–10:23; the switch 214 s), the sampled probe on the production boot 57.3–57.6 % and 211 tok/s a request at N=1; **`switch-to.sh` hardened** after the night's incidents — a lock, the nat-chain check before the stop, nothing removed or launched while the system shuts down, only the container it replaced or launched removed; a mock rig of 19 paths / 81 checks — and `nftables.service` disabled in CT 101 after the 9-min-20-s outage: offers 33 and 34; the watch's runner takes a port resolved by hand (`--diff`, `NEW_BASE=`); new: offer 35 (a boot guardian for production) and offer 36 (the two speeds of `sd_bench 8`'s structured lane); **the fork ported by hand onto the nightlies of 12-09 and 12-10** (`a7969e711d`, 424 commits past the base): two files resolved on today's, and one of the fork's hunks is upstream's own now (#72822, #73057, SM80); on the rig PREP AVAILABLE at 14:48 MSK: the image, the trees, 0 test ids failing on the fork tree only over eight suites (the first candidate since the base move with none), the QSA warm check OK, the production yml refused for its retention interval; new: offer 37 (encode the port's resolutions); **the server-down trial of the nightly with #69899 on top (18:00–18:36 MSK, by the word): the candidate did not boot** — the yml's `layer_types` bridge carries the spelling of an older base, which the new base refuses at the model's construction; production back by the trial's own path in 36 minutes and verified (the logprobs bit-identical to the baseline arm's); built for the retry: the layer-type gate in `jump-config-check.py`, `jump-modelcheck.py`, the config with the bridge renamed, the trial's two watchers fixed (they could not read the real status file's marks); **the retry in the evening (offers 39–44, 21:13–22:42 MSK): the candidate boots and is not switchable — N=8 aggregate −5.8 %, code/prose likelihood −0.0110/−0.0105 nat/token, the Hermes probe's right call 72 % → 40–48 %, solo decode faster; 45 closed the same night — the Triton HC kernel is faster than production's path and bit-identical to it: not the cause; new: offers 46–48** ([`runs/base-jump-trial-20261210.txt`](runs/base-jump-trial-20261210.txt)) ([`runs/hc-triton-sm80-20261210.txt`](runs/hc-triton-sm80-20261210.txt)) ([`runs/draft-temperature-20261209.txt`](runs/draft-temperature-20261209.txt), [`runs/switch-hardening-20261210.txt`](runs/switch-hardening-20261210.txt), [`runs/upstream-port-20261210.txt`](runs/upstream-port-20261210.txt)); tag `prod-mtp4-ngram-jump-f8d35134-sampled-drafts-prefix-tokenize-cache-ple-mlock-marlin-order-hc-sm80-gdn-conv-fp32-parser-markers-ple-mmap-reader-qwen4-parser-tool-key-spellings-nonstream-text-hc-triton-marlin-all-lengths-warps1-block64-20261210` |
| 12-14 | **The look after the weekend: the nightly 44d15cc43d, #69488 merged and its follow-up #74025 opened; the fork re-ported (10:34–10:47 MSK; nothing run on the rig)** — on «посмотри есть что то новое для нас». Production untouched: the same container since 12-11 09:18:37, health 200. The nightly of 10:08 MSK is 638 commits past production's base (121 more than Friday's), main 11 past it; the tick's verdict is `port-by-hand`. For the rig: **#69488 (batch invariance for the Qwen GDN layers) merged 12-13** - and for our model not enough yet: the same author opened **#74025, "Batch invariance for Qwen4 (PLE short conv, QSA attention and indexer)"**, because a Qwen4 engine still refused to start under `VLLM_BATCH_INVARIANT=1` at those three paths; it claims a row's QSA attention output bitwise identical alone and in batches of 8, 100 and 1100 rows - upstream's own list of where a Qwen4Exp row's bits depend on its batch (offers 55 and 56). **#73381** posts the sampled-token receive at once on CPU ("CPU broadcasts block the host and must also precede the next send"): the precedent of offer 52. **Somebody else serves on a CMP 170HX**: a comment in #55122 with an SM80 fast path for `persistent_topk`, 1.068x at 60K tokens, outputs byte-identical. Not ours: #69180 (GDN ReplaySSM for speculative decoding - "Pipeline parallelism is not supported"). To read at the trial: #71176 (the KV cache config planned across the pipeline stages), the flash-attention bump #72532, and #73672 on main (NCCL 2.32.3 in the next image). **The re-port:** Friday's patch applied three-way onto the new nightly - 57 files cleanly, 2 settled (`hf.py`: #73329's import beside ours; `pp_utils.py`: fix49 kept, #73381's CPU condition removed) - `rebase-rc0/on-main-44d15cc43d-20261214.diff`, sha16 `4eb127d1f9a14bf3`, 59 files +7067/−194; compile 59/59, names 147/0, signatures 0 suspects, ruff 75 as always, secrets clean, `git apply --check` clean on a pristine tree, the checks' self-test 31/0. The watch-list gets #74025 and #74070; offer 52's draft names #73381. **Offer 57:** when #74025 is merged, boot the candidate with the switch on and speculative decoding off and run `bi_probe.py` on it. The ticks did not run on 12-12 and 12-13; the automation is on, the next tick is 12:30 ([`runs/upstream-look-20261214.txt`](runs/upstream-look-20261214.txt)) |
| 12-14 | **The server-down trial of the nightly 44d15cc43d + the hand port — not switchable (16:34–21:15 MSK; the server down 19:09–20:33, 25 minutes)** — on «да затягивай новое проанализируй и погнали. сервер можно трогать». The preparation beside production (the image, both trees, the CPU suites with 0 fork-only failing ids, the warm check), the kit with its mock tests, the baseline arm on production, then the chain unattended: guard, trial, the kept window (the storm draws, four probes, `bi_probe.py`), the restore by the guard, the post pass — 95 minutes. **By the rule:** the likelihood fails as on 12-11 — code −0.01194 and prose −0.01272 nat/token, the candidate's files byte-identical to the candidate of 12-11's (the 500 commits since a7969e711d moved nothing); the Hermes probe through the parser 64 Paris of 120 against production's 84–96. **For the first time the N=8 mean is above production's** (1088.6 → 1112.6 tok/s, +2.2 %; production's own boots span 1065–1189, so the −5.9 % of 12-10 and 12-11 was read against its fastest boot); the acceptance at T=0 64.6 → 71.0 %; solo decode +2 to +5 %. Three findings: the fork's small-M dispatch test was red on the port (5 of 27: the adaptation of 12-11 never reached the increment — carried, 27 passed beside production); the cached turn's +21 % is the tokenization cache's self-check of a fresh boot's first 400 hits, not a port defect; the post pass ran `bi_probe.py` without the key under rc=0 (fixed). Production back by the guard at 20:32:45, verified. Offers 60–63 ([`runs/trial-44d1-20261214.txt`](runs/trial-44d1-20261214.txt)) |
| 12-15 | **The likelihood loss of every new base is one upstream commit — #72079's `hc_combine_norm` (02:03–03:25 MSK; the server down 19 minutes in two windows)** — on «можешь делать дальше что надо …». The 12-14 candidate with f279912524 reverted computes production's teacher-forced numbers byte for byte (ru, prose to the last bits, the code corpus — all 673,266 positions) and gets production's KV pool back; the first run of the code corpus in the first window, 16 s longer, was not the steady state (from position 331,777 on), four deep runs of the second window were. Production untouched; offer 64: carry the old kernel through the next base move; offer 65: the stall. [`runs/night-20261215.txt`](runs/night-20261215.txt) |
| 12-15 | **The server-down trial of the fix tree — not switchable: the Hermes line is not the kernel's (04:17–06:11 MSK; the server down 31 minutes)** — on «все делай без вопросов … до 9 утра». With the revert of #72079 the suites, the boot (the KV pool 8,515,558), the likelihood (byte for byte against the baseline arm) and greedy hold; the Hermes probe reads 42 of 120 against production's 83 with production's model function: what differs is in the decode path (offer 69); the speed not read (a kernel build on the host). The guard restored production at 05:56; the rig was unreachable from the workstation 04:57–09:59 while it ran. [`runs/trial-64-20261215.txt`](runs/trial-64-20261215.txt) |
| 12-15 | **After the verdict: production's decode is not its prefill (10:25–11:40 MSK; the server not touched)** — on «делай дальше время есть». The Hermes prompt is the same on every boot; the new probe `decode-consistency.py` reads on production a decode 0.02 nat from its teacher-forced function on average (the largest 0.41) and 34 of 64 readings by short prefill chunks moved (the largest 4.24): the teacher-forced gate reads one of the server's functions. The diagnostic window prepared (`runs/diag-65-20261215/`, its gates passed; offer 69); offer 72. [`runs/trial-64-20261215.txt`](runs/trial-64-20261215.txt) |
| 12-15 | **The diagnostic window of the fix tree — its short steps compute another function than production's (11:34–12:00 MSK; the server down 9 min 58 s)** — on «делай». The first branch of the rule written before the numbers: the target changed with the base, not the speculative step — and it is the target's short prefill steps: in one step of a whole prompt the two servers are the same bit for bit, in a short step (2–64 tokens) the candidate computes others (the largest 8.05, an argmax flip; 30 of 64 chunk readings differ). The Hermes line as a conversation meets it: asked a second time with its units cached, the candidate answers the previous call, production Paris; raw 117/39/36/8 against 128/37/21/14. Not switchable; the kernel is not yet named — offers 73–75. [`runs/diag-65-20261215.txt`](runs/diag-65-20261215.txt) |
| 12-15 | **The upstream watch: the tick's repair, the hand port onto the nightly `5443de9e` recorded, the pull beside production stopped by the watchdog (12:30–14:25 MSK; the server not down)** — on «чини и прогоняй» and «Да давай и сразу тик». The tick of 12:30 had stopped before a verdict on a diff of my own named `jump-increment-*` (renamed, d6c64bf). The nightly `5443de9e` (741 commits past production's base) conflicts in six files; the 12-14 hand port carries onto it clean by the three-way merge and is recorded for the check (`scripts/upstream-handport.py`; the check believes a record as far as git can verify it) — the first use. The static checks of the port equal 12-14's, plus the test half of the revert of #72079. The pull (13:06–13:54): the image and both trees made, lint, the production yml refused as on every candidate (#72081's retention interval), the stock parser suite run (2 errors), the suites stopped by the watchdog at the first traffic — not judged; the 18:30 tick continues. Production untouched. ([`runs/upstream-handport-20261215.txt`](runs/upstream-handport-20261215.txt)) |
| 12-16 | **The nightly `5443de9e` tested beside production — PREP AVAILABLE; the tick carries a hand's port forward by itself (offer 76); the port settled on #72636 (00:45–02:20 MSK; the server not down)** — on «да делай все что надо.». The pull started by night at 01:10, the server quiet: the suites of both sides and the warm check in 57 minutes, 0 test ids failing only on the fork, anon peak 15.3 of 17.7 GiB, the PLE table resident — `WATCH DONE: PREP AVAILABLE`; a server-down trial waits for the word. Offer 76 built: when a nightly has no port of its own, the tick carries the newest hand's port onto it by the three-way merge while that is clean, and stops with the files named otherwise (`auto_carry` in `upstream-check.py`; 36 tests). Tried on main's tip, it named two files upstream had just changed (#72636, the PP broadcast group through GroupCoordinator, where fix49 lives) — the port settled there by hand: upstream's structure, the at-once posting kept, the static checks clean; recorded for the tip as the nightly's stand-in. Offer 77 asked: the pull rule counts the watch-list PRs since production's base, so every nightly says `pull`. ([`runs/upstream-autocarry-20261216.txt`](runs/upstream-autocarry-20261216.txt)) |
| 12-16 | **The server-down trial of the candidate `5443de9e` armed for the night — the kit, the pre-flight by day, the rule written before the numbers (10:14–11:00 MSK; the server not down)** — on «Trial с остановкой сервера - ночью можно было делать». The candidate is the nightly of 12-15 with the hand port of the fork (29319c7f57), driven by the kit of 12-14 as it ran. By day, beside production: the two gates passed (`layer types pass: linear_attention x36, indexed_attention x12`; the target and the draft model built) and the guard test read 28 passed on the GPU. Three things found while preparing: the watch's retention would have removed the candidate's image at the 12:30 tick once a newer nightly is tested — the marker `runs/nd/keep-5443de9e.sh` keeps it; the fixed guard leaves its ON file after its own restore — the conductor sets such a file aside and refuses any other; the last three nights the server was in use at 00–02 MSK — the chain starts at 23:30 behind a quiet gate that closes at 00:50, so that it ends before the host's window, with a busy hold for the host's quiet check (offer 67, released on every end) and the backstop at 03:20. The rule: the seven points of 12-15 and point 8, the short steps — the decode-consistency readings of the candidate against production's by step (`scripts/probes/dc-by-step.py`, read on the evidence of 12-15), every prompt with a salt of its own so that it is a cold first ask on every boot, with a calibration reading on production's second boot. Six mock tests (121, 39, 28, 86, 16, 38 checks; the probe's own 44). ([`runs/trial-5443-20261216.txt`](runs/trial-5443-20261216.txt)) |
| 12-16 | **The watch's carry fixed — the hand's ports by their time, not by their names (17:14–17:24 MSK; the server not touched)** — on «ну че делавай продолжим.», after the tick of 12:30 did not run. The new nightly `5a6706eb72` (844 commits past the base) was said `port-by-hand`: the older hand's port (5443de9e) was tried first because its file name sorts before the newer's, and its conflict on the two `pp_utils` files ended the search; the newest port (243ad344, with #72636 settled) carries onto it cleanly. `port_records` in `scripts/upstream-check.py`: newest first by the time each record was made, and only that port is tried. Tests 36 → 39. The check again: the port carried, the verdict `wait` — nothing is pulled. Offer 77 withdrawn: the rule has counted the watch-list PRs since the last tested base since 12-08. ([`runs/upstream-autocarry-20261216.txt`](runs/upstream-autocarry-20261216.txt) §5) |

Prod tags of this repo (`prod-<lane>-<date>`, annotated) mark what served
when. The 2026-11-28 production (the rollback stack) has no tag of its own;
its content is `patches/fork-increment-20261128.diff`.

## 12. Credits

This recipe stands on the work of others — the starting configuration and most
later improvements were taken from their repos/checkpoints:

- **[clee](https://github.com/clee/qwen3.8-flash-next-3x170hx)** — the whole
  base stack: the `vllm-sm80` fork, the docker image, the launcher, PLE
  streaming from NVMe, the YaRN override. Without this there would be no
  build.
- **[leoncca](https://huggingface.co/leoncca/Qwen3.8-Flash-Next-Uncensored-AWQ-g32)**
  — the AWQ-g32 checkpoint we serve: group-32 quant, damped GPTQ calibration,
  fp8 PLE table, calibrated QSA KV scales, the MTP draft included.
- **[orcarouter](https://huggingface.co/orcarouter/Qwen3.8-Flash-Next-Uncensored)**
  — the uncensored base model behind the checkpoint.
- **[Morrowmake](https://github.com/Morrowmake/vllm-cmp170hx/tree/ampere)** —
  the QSA top-k tie fix and the Qwen4Exp precision switches.
- **[mannydelrio](https://github.com/mannydelrio/qwen38-flash-next-2x-cmp170hx)** —
  the cudagraph capture-size lattice that lets the tail of MTP batches run
  under graphs.
- **[g4bwy](https://github.com/g4bwy/qwen3.8-flash-next-cmp-170hx)** — the
  prefix-cache knobs and the int8 PP-handoff patch (their 0006).
- **[AlexBrandes](https://github.com/AlexBrandes/cmp170hx-qwen38-flash-next)** —
  the W4A16 MTP draft lm_head
  ([`14457f89`](https://github.com/AlexBrandes/vllm/commit/14457f89)) and the
  FN12 bounded prefill
  ([`31208d20`](https://github.com/AlexBrandes/vllm/commit/31208d20)).
- **[Intel](https://huggingface.co/Intel/Qwen3.8-Flash-Next-W4A16-AutoRound)** —
  the model that ran on this hardware before; our comparison baseline.
- **The vLLM project** — the upstream the fork is built on (the pinned
  nightly `7d0b4e57`, today `main@f8d3513405`).

Thanks to all of them. Every bug introduced by these ports is ours, not theirs.
