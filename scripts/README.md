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
| `ab_compare.py` | Side by side of two arms' JSON (medians, deltas, floor/per-token fit, logprob gate). Run it where the JSONs are. |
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
