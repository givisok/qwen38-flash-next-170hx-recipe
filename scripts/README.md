# Benchmark and probe scripts

All run from CT 101 against the live server (stdlib only, no deps).

| Script | What it measures |
|---|---|
| `sd_bench.py` | sparkDash DecodeBench protocol replica (temp 0/top_p 1, thinking off, warmup 32, decode tok/s = (completion_tokens-1)/(tLast-tFirst), 3 passes, medians). The canonical cross-lane benchmark; args = concurrency levels. |
| `std_battery.py` | Standard gate battery: solo TG on code tasks, N=6 aggregate, cold prefill TTFT, needle 64k, greedy reproducibility. |
| `cache_probe.py` | Prefix-cache turnaround: identical resend, +3k grown head, +3k grown tail (TTFT + cached_tokens from usage). THE probe that caught the draft-SWA cache bug. |
| `needle_deep.py` | Needle retrieval at 120k: secret buried mid-wall of random records, exact-answer check (bf16 mamba state gate). |
| `needle_1m.py` | Full-depth gate: ~1.01M-token wall (self-calibrated via `/tokenize`), six needles at 5–95 % depth × 3 question phrasings + negative control; reports PASS/leak, cached_tokens, TTFT. First query is the cold prefill, the rest must ride the prefix cache. |
| `spec_gate_depth.py` | Speculation acceptance vs depth: spec-counter deltas around a 200-token decode at a chosen context size. Caught the DFlash 262,144 YaRN boundary (1.78 acc/draft @250k vs 0.00 @270k, 46 tok/s). |
| `spec_sweep_depth.py` | Full 32k→1M sweep of the same: prefill/decode/acc-per-draft per depth with a quiet-check. DFlash: flat to 256k, then acc 0.01 / 47 tok/s at 512k-1M (NOTES §20); MTP-4: no cliff, 1.63 acc/draft / 134 tok/s at 1M (NOTES §21). |
| `depth_probe_code.py` | Decode at real depth (calibrated filler 0.567 tok/char): code+prose at 32k/64k/128k. |
| `depth_probe_rand.py` | pi-like probe: temp 1.0/top_p 0.95, random (non-predictable) filler, 900-token generations, windowed speeds. |
| `pi_like_probe.py` | Same with thinking variants; replays how a coding agent actually hammers the API. |
| `conc_sweep.py` | Crude concurrency sweep (character-counting; superseded by sd_bench.py — kept for history). |
| `prefill_exact.py` | Exact cold prefill tok/s from usage.prompt_tokens (never divide an estimated token count by TTFT). |
| `bench_draft_ab.py`, `bench_conc.py`, `probe_contention.py`, `ab_measure.py`, `bench_ple_ckpt.py` | Tuning-series probes (see TUNING-2026-10-27). |
| `prefill.py`, `verify16.sh`, `oomtest.py` | Bring-up era probes. |
| `run-qwen38fn.sh` | Kit launcher copy (lane selection, knobs). |
| `quantize_lm_head.py` | W4A16 draft lm_head quantizer (AlexBrandes port). |

## A/B kit (2026-11-28, `runs/mnbt-ab-20261128.txt`)

One arm = `ab_run.sh <tag> <stack.yml>` inside CT 101 (~20 min): PLE state,
then `ab_batt.py`, `std_battery.py`, `sd_bench.py 1 4`, `needle_1m.py`; log
and `.done` in `/root/qwen38fn/runs/mnbt-ab/`. Measure the baseline arm
first, on the running server.

| Script | What it does |
|---|---|
| `ab_batt.py` | The battery: grown-tail TTFT ladder on one cached prefix, parallel turns, cold prefill, teacher-forced prompt logprobs, decode-beside-prefill contention. Prompts are seeded by size/index/rep only, so two arms send byte-identical requests; token counts come from `usage`. `--smoke` runs tiny sizes. |
| `ab_compare.py` | Side by side of two arms' JSON (medians, deltas, floor/per-token fit, logprob gate). Run it where the JSONs are; installed in CT 101's `tools/` since 11-29, where `jump-trial.sh` expects it. |
| `ple_resident.py` | Page-cache residency of the PLE table. `--drop-weights --warm` drops the stale weight-shard pages and reads the table in: the only way to get the PLE back to 100% after a reboot. |
| `ab_logprob_control.py` + `lp_cmp.py` | The logprob noise floor: same text resent, and shifted by one token. Read the cross-arm number next to these. |
| `steps_fit.py` | Replays the fork scheduler's chunking on the ladder records and fits floor / per-token / per-step. |
| `ab_idle.py`, `ab_peek.sh`, `show_arm.py` | Running/waiting counts, arm progress, one arm's raw records. |

## PLE autowarm (2026-11-28, `runs/ple-autowarm-20261128.txt`)

| File | What it is |
|---|---|
| `ple-autowarm.sh` | The watcher installed in CT 101 as `ple-autowarm.service`: on every new start of `qwen-intel` it waits for the server, then runs `ple_resident.py --drop-weights --warm`; re-checks residency every 15 min. `--once` warms by hand. |
| `ple-autowarm.service` | The unit file (`/etc/systemd/system/` in CT 101). Rollback: `systemctl disable --now ple-autowarm.service`. |
| `ab_autowarm_test.sh` | Test drive against the live server, no restart: warm skip, simulated post-boot cache, periodic re-warm. |

## Real-turn probes (2026-11-28, `runs/mr-recheck-20261128.txt`)

| Script | What it measures |
|---|---|
| `ab_turns.py <tag> [first_msg_tokens] [reply_max]` | A real 6-turn conversation (each turn = previous messages + reply + new user message): per turn the cached tokens, what was re-prefilled, TTFT. |
| `ab_turns_sweep.py <tag>` | Fresh two-turn conversations for reply lengths 2…2500 tokens: where turn 2's cache hit ends relative to turn 1's prompt end and reply. |

## Conversation-turn probes and the decode-boundary patch (2026-11-28, `runs/decode-boundary-states-20261128.txt`)

| Script | What it does |
|---|---|
| `ab_recall.py <tag> [convs] [min_words] [max_tokens]` | Recall-your-own-reply gate: a long reply with secret codes, then turn 2 three times on identical tokens (resume / cold via `cache_salt` / cold again). Checks codes recalled, hallucinated, missing; exact sentence quotation; summary overlap. |
| `ab_resume_decode.py <tag>` | Decode tok/s and MTP tokens per step on a resumed turn, resume vs cold vs cold2. |
| `ab_stress.py <tag> [agents] [min_words]` | Several agents in parallel, two long replies each, recall checked on turns 2 and 4. |
| `ab_retokenize.py` (CT), `ab_retokenize_think.py` / `ab_retokenize_tool.py` (inside the container: `docker exec -i qwen-intel python3 - <file>`) | Does a reply come back as the same token ids in the next turn - plain, with thinking, with tool calls. |
| `../patches/decode-boundary-states-run-tests.sh old\|new` | Stand unit tests of the patch in a throwaway container over the fork tree. |

## Hourly tripwire record (2026-11-28, `runs/tripwire-log-20261128.txt`)

| File | What it is |
|---|---|
| `tripwire-log.sh` | Installed in CT 101 behind `tripwire-log.timer`: once an hour, one line into `/root/qwen38fn/runs/tripwire.log` with the counts of `partial-cow` / `hash-promote` / `Traceback` / `ERROR` in the serving log — per interval and total — plus container uptime, restarts and PLE residency. `ALERT` when anything appeared in the interval (the matching lines go to `runs/tripwire-alerts.log`; the oneshot unit exits 1, so `systemctl --failed` shows it). Read-only for the server. |
| `tripwire-log.service`, `tripwire-log.timer` | The unit files (`/etc/systemd/system/` in CT 101; first run 15 min after boot, then hourly). Rollback: `systemctl disable --now tripwire-log.timer`. |
| `tripwire-log-test.sh` | Unit test of the counter on a synthetic log, no rig needed: interval and total accounting, re-created container, a line still being written, and the docker path through a fake `docker` (no log, uptime parsing, a tripwire line on the container's stderr). |

## Base jump: the fork re-ported onto main (2026-11-28/29, `runs/base-jump-prep-20261128.txt`, `runs/base-jump-trial-20261129.txt`)

The branches live in the fork repo on CT 101 (`jump/base`, `jump/develop`, `jump/feat/*`), mirrored in the workstation's `Projects/vllm/rebase-rc0`. These scripts run the tests and the trial.

| File | What it is |
|---|---|
| `jump-test.sh <tree> <log> [pytest args]` | pytest inside the nightly image (`vllm-jump-test:70b67cf8` = that nightly plus the tests' own imports) against a source tree, CPU only, offline, as a CPU platform (`VLLM_TARGET_DEVICE=cpu`), so a run gives the same result on a machine with GPUs and without. `HF_CACHE` mounts an huggingface_hub cache, `MODELS_DIR` the models directory, `INTERP=1` runs Triton kernels through the interpreter on CPU tensors. |
| `jump-tree-setup.sh` | Inside the image: copies the mounted tree to `/work` and puts the image's compiled modules next to its Python files (the tree is what gets imported). Used by `jump-test.sh`'s kin and the config check. |
| `jump-test-suites.sh <tree> <tag>` | The 8 suites (parser, core-cache, sched, spec, qwen4exp, config, fork, fork-interp) through `jump-test.sh`; one summary line each in `logs/<tag>-summary.txt`. Run it on the stock tree for the baseline and compare the failing test ids. |
| `jump-lint.sh <tree> [base-ref]` | `ruff check` + `ruff format --check` on the Python files the tree changes, with the tree's pyproject.toml. `FIX=1` rewrites them. Counts the files not yet added to the index too. |
| `jump-config-check.py <yml> [--drop KEY]` | A serving config against the tree's argument parser and config classes, as far as one can without a GPU or weights (the rig's production config on the new base). Run it inside the image with the model directory mounted and `PYTHONPATH=/work`. |
| `run-qwen38fn-jump.sh` | The launcher for the new base: the nightly image, the `jump/develop` worktree's 19 changed files bound one by one, the python3.14 package path, the env knobs that survived. Rolls back with the old `run-qwen38fn.sh`. Not in production. |
| `jump-build-develop.sh`, `jump-resolve.py` | Rebuilds `jump/develop` from `jump/base` as a chain of `--no-ff` merges of the feature branches, fail-fast: an unexpected conflict stops the build, the two expected ones (the imports of the Qwen4Exp model module, the env declarations) are resolved keeping both sides, and every merged Python file must byte-compile and pass ruff before the merge is committed. |
| `jump-trial.sh` | One unattended run on CT 101: baseline arm on the running stack, stop, boot the new one, the same arm, compare, back to the old stack until it serves. A deadline cuts every phase short; `DRY=1` is the preflight plus a tiny arm; `KEEP_NEW=1` leaves the new stack up after a healthy arm (the user's call); `BASE_TAG=<arm>` reuses an earlier baseline arm. Expects the A/B kit's four files in CT 101's `tools/` (`ab_run.sh`, `ab_turns.py`, `ab_recall.py`, `ab_compare.py`). Verdict in `runs/jump/trial.status`, a copy per run in `runs/jump/trial-<stamp>.{log,status}`. Ran 2026-11-29 in 58 minutes (`runs/base-jump-trial-20261129.txt`): the new base healthy in 6 minutes, production restored, PLE 100 %. |

The config for the new base is `configs/jump-1m-fp8-ssmbf16-mtp4-ngram.yml`: the production one minus `mamba-cache-mode` (removed upstream), plus `engram-config: {disk_offload: true}` (upstream's replacement for the fork's PLE staging).
