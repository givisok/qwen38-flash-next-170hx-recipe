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
| `ple-autowarm-unit.sh [script]` | Offline unit test of the `--watch` loop with a fake docker/curl/python: a container that starts while the previous one is being warmed (a quick switch) must be warmed too. 2026-11-29: the old logic left it cold until the 15-minute re-check (2 failures); the fixed one passes. Also makes the run directory, poll and loop intervals overridable (`PLE_AUTOWARM_RUN`, `_POLL_S`, `_LOOP_S`). |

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

## Base jump: the fork re-ported onto main (2026-11-28/29; `runs/base-jump-prep-20261128.txt`, `runs/base-jump-trial-20261129.txt`, `runs/base-jump-switch-20261129.txt`)

The branches live in the fork repo on CT 101 (`jump/base`, `jump/develop`, `jump/feat/*`), mirrored in the workstation's `Projects/vllm/rebase-rc0`; the whole increment is on GitHub as [`patches/jump-increment-20261129.diff`](../patches/jump-increment-20261129.diff), the image is built from [`docker/jump-test.Dockerfile`](../docker/jump-test.Dockerfile). These scripts run the tests, the trial, the deep check and the switch. Production has run this base since 2026-11-29.

| File | What it is |
|---|---|
| `jump-test.sh <tree> <log> [pytest args]` | pytest inside the nightly image (`vllm-jump-test:70b67cf8` = that nightly plus the tests' own imports) against a source tree, CPU only, offline, as a CPU platform (`VLLM_TARGET_DEVICE=cpu`), so a run gives the same result on a machine with GPUs and without. `HF_CACHE` mounts an huggingface_hub cache, `MODELS_DIR` the models directory, `INTERP=1` runs Triton kernels through the interpreter on CPU tensors. |
| `jump-tree-setup.sh` | Inside the image: copies the mounted tree to `/work` and puts the image's compiled modules next to its Python files (the tree is what gets imported). Used by `jump-test.sh`'s kin and the config check. |
| `jump-test-suites.sh <tree> <tag>` | The 8 suites (parser, core-cache, sched, spec, qwen4exp, config, fork, fork-interp) through `jump-test.sh`; one summary line each in `logs/<tag>-summary.txt`. Run it on the stock tree for the baseline and compare the failing test ids. |
| `jump-lint.sh <tree> [base-ref]` | `ruff check` + `ruff format --check` on the Python files the tree changes, with the tree's pyproject.toml. `FIX=1` rewrites them. Counts the files not yet added to the index too. |
| `jump-config-check.py <yml> [--drop KEY]` | A serving config against the tree's argument parser and config classes, as far as one can without a GPU or weights (the rig's production config on the new base). Run it inside the image with the model directory mounted and `PYTHONPATH=/work`. |
| `run-qwen38fn-jump.sh` | The launcher for the new base: the nightly image, the `jump/develop` worktree's 21 changed files bound one by one, the python3.14 package path, the env knobs that survived. Production since 2026-11-29; the old `run-qwen38fn.sh` starts the old stack. |
| `switch-stack.sh jump\|old` | Stops the serving container (an explicit `docker stop` beats the unless-stopped policy), runs the launcher, polls `/v1/models` with the key until 200; if the asked-for stack does not serve within `BOOT_TIMEOUT` (1500 s), the other launcher is run, so a failed boot never leaves the rig down. Verdict in `runs/jump/switch-<stamp>.status`: `SWITCHED to <which> in N s` / `FELL BACK` / `DOWN`. Installed at `runs/jump/scripts/` in CT 101; run it detached. 3.5–4 min a switch. |
| `jump-build-develop.sh`, `jump-resolve.py` | Rebuilds `jump/develop` from `jump/base` as a chain of `--no-ff` merges of the feature branches, fail-fast: an unexpected conflict stops the build, the two expected ones (the imports of the Qwen4Exp model module, the env declarations) are resolved keeping both sides, and every merged Python file must byte-compile and pass ruff before the merge is committed. It lints only the merges that conflicted: after a clean merge run `jump-lint.sh <tree> <previous develop>` by hand. |
| `qdm-gputest.sh <tree> <tag> [-k expr]` | One test file (`tests/models/qwen4_exp/test_qsa_reference.py`) from a fork tree on GPU 0 next to the serving container, in the test image on the CUDA platform; the image's `.so` files and `vllm/third_party` (FlashMLA is a submodule the worktrees do not hold) are copied next to the tree's files. Log in `runs/nd/logs/<tag>.log`. Compare failing test ids, never counts: 31 of that file's tests fail on sm80 in every tree. |
| `qdm-arm.sh <tag> [needle]`, `qdm_metrics.py`, `qdm_load.py`, `qdm_pyspy_report.py`, `qdm_compare.py` | A decode arm on whichever build serves, no restart (≈ 12 min, detached in CT 101): six `sd_bench.py 1 4` runs each between two reads of the server's spec-decode counters (verification steps = `vllm:spec_decode_num_drafts_total`, ms per step, mean acceptance), one 6000-token request while `py-spy record --nonblocking` samples the first and the last stage's worker for 22 s, `nd_probe --sets shape`; `needle` adds `needle_1m.py`. `qdm_compare.py <base> <trial>` prints two arms side by side and compares the probe's prompt logprobs across builds. `py-spy` 0.4.4 lives on CT 101 as `runs/nd/py-spy`. |
| `jump-trial.sh` | One unattended run on CT 101: baseline arm on the running stack, stop, boot the new one, the same arm, compare, back to the old stack until it serves. A deadline cuts every phase short; `DRY=1` is the preflight plus a tiny arm; `KEEP_NEW=1` leaves the new stack up after a healthy arm (the user's call); `BASE_TAG=<arm>` reuses an earlier baseline arm. Expects the A/B kit's four files in CT 101's `tools/` (`ab_run.sh`, `ab_turns.py`, `ab_recall.py`, `ab_compare.py`). Verdict in `runs/jump/trial.status`, a copy per run in `runs/jump/trial-<stamp>.{log,status}`. Ran 2026-11-29 in 58 minutes (`runs/base-jump-trial-20261129.txt`): the new base healthy in 6 minutes, production restored, PLE 100 %. |
| `jump-deepcheck.py <tag>` | The deep check of whichever stack is serving, live and read-only for the server (stdlib): the API's shapes (thinking under `message.reasoning` / `delta.reasoning`); tool calls plain, streamed, `required`, at temperature 0 on plain asks, and sampled after a hermes-style turn (a call to a tool the request did not offer is dropped by design and is counted, not judged); the tools-less guard; `/v1/messages`; the n-gram copy test (a verbatim copy must decode well above free text); speculation and speed at 64k / 256k / 1M with CPU and GPU sampling per window; the prefix-cache turnaround. Every seeded prompt carries the tag, so each run is cold. `--compare old.json new.json` prints the two side by side. Writes `runs/jump/deep/<tag>.{json,txt}`. |
| `jump-deepcheck.sh <tag> [depths]` | The deep check, then the kit's probes the battery does not run: `needle_deep.py`, `ab_resume_decode.py`, `ab_stress.py`, `sd_bench.py 1 4` twice, `std_battery.py`, and the re-tokenization probes inside the container. One line per probe with its exit code in `runs/jump/deep/<tag>/summary.txt`. Run it on the old stack first for the baseline, then on the new one. |
| `deep_logprob.py`, `deep-logprob.sh` | Teacher-forced logprobs of a long text, band by band (the battery's gate reads 7.5k and 29k positions; a change past some depth averages away there). `deep-logprob.sh <tag> [runs]` sends three texts from `tools/corpora/` (code, ~670k tokens; English prose; Russian), the long one twice for the stack's own run-to-run noise; `deep_logprob.py --compare old.bin new.bin` prints per band the two means, the signed and absolute movement and the top-1 flips, and refuses two runs whose token ids differ. The texts come from `deep-corpora.py --repo <this repo> --tree <a vLLM tree> --out DIR` (not kept in the repo; on CT 101 they are in `tools/corpora/`). |
| `agent_loop.py` | A tool loop through the API at temperature 0: ask, tool call, the client returns the tool's result, the model answers with it; a fix-the-bug loop and a run-the-tests loop, EN and RU, thinking on and off. The fake tools are in the script. |
| `jump-diag/*.py` | The point probes of the second look, run inside the container (`docker exec -i qwen-intel python3 - < file`): raw generations of the hermes-steered prompt through the stack's own parser (`hermes_ref.py`), the style decision with cold recomputations (`salt_probe.py`), next-token probes (`logit_probes.py`, `imitation_probes.py`), the state behind an empty answer (`empty_step.py`). |

The config for the new base is `configs/jump-1m-fp8-ssmbf16-mtp4-ngram.yml`: the production one minus `mamba-cache-mode` (removed upstream), plus `engram-config: {disk_offload: true}` (upstream's replacement for the fork's PLE staging).

## PLE reader probes and the mixed-step probe (2026-12-03; `runs/mixed-step-profile-20261203.txt`, `runs/ple-mmap-reader-20261203.txt`)

The host-only benches run inside the serving container as a separate CPU-only process (`docker exec -i qwen-intel python3 - < file`): no GPU, no request to the server, nothing written. A py-spy raw capture is 100 Hz, so one sample is 10 ms of one thread.

| File | What it is |
|---|---|
| `gdnmix-host.sh`, `gdnmix-ct.sh`, `mix_run.py` | The mixed-step / storm probe on the running server, no restart, two draws: K decoding streams, a 10 s control window of pure decode with py-spy on the three PP workers, then one long cold prompt (the code corpus, a unique `cache_salt`) beside them with py-spy through it; metrics snapshots around each window. The host script pushes both files, waits for an idle rig, runs, pulls `/tmp/gdnmix-out.tgz`, cleans up. The key comes from `/root/.qwen38fn_env`, header only. |
| `mix_analyze.py <draw dir>`, `mix_k.py <draw dir> <ctl\|storm>` | The draw's windows: main-thread time per engine step by category. `K` is the number of decoders ALIVE in that window (`mix_k.py` writes a copy of the draw with that `k` into `summary.json`; fractional allowed). |
| `mix_solo.py <draw dir> <prompt_tokens> <tokens_per_step>` | A solo cold-prefill window's main-thread time per prefill step in six buckets (PLE row reads, the PLE stream sync, attention metadata, input preparation, PP receive, the rest). |
| `pyspy_call_tree.py <raw> <thread> <min samples> [skip frames]`, `pyspy_decode_breakdown.py <raw> <drafts> <K> <window s>` | Call tree, and a per-step breakdown in ms by category, from a py-spy raw capture. The breakdown's `SYNC_LEAVES` lists the `stage_host_rows` lines that hold the stream sync — one line number per reader version; add the new one when the file is edited. |
| `solo_ttft.py [paragraphs]`, `ttft_draw.py filler [draws] \| code [draws] [skip chars]` | Solo cold-prefill TTFT: the ladder filler (few distinct n-grams) and the code corpus; `ttft_draw.py` draws on demand, and `skip` reads code text nobody has read in this process. Measure only after "server 200 after the warm". |
| `ple_reader_bench.py`, `ple_decode_bench.py`, `ple_first_touch.py [cold\|touch\|madvise]`, `ple_fadvise_bench.py`, `ple_cold_pt.py` | The row readers timed on the real shard files: per-row against gather, decode-sized rounds of N × 16 rows, the price of a row's FIRST TOUCH (a fresh process) and of mapping the pages up front, the per-row fadvise on its own, a cold page table. A fresh-process bench must separate first touches from re-touches. |
| `ple_walk_check.py <shard file>`, `ple_mapping_watch.py` | Whether one byte per 64 KiB maps every page of a fully cached shard file (its own pagemap); and a 5-s sampler of the vLLM processes' `VmPTE` and of the resident size of their PLE mappings — how much of the table the worker has mapped. |
| `logprob_ref.py <out json> [skip chars] [chars]`, `logprob_ref_compare.py <a> <b>` | The prompt-logprob reference of a fixed never-read code prompt (`prompt_logprobs: 1`, a fresh `cache_salt`) and its bit compare — the cross-boot check of prefill numerics. The greedy texts of the battery's four tasks are not boot-stable (sql flips; they depend on the traffic before them): compare them cold. |

## Second base move, the switch kit and the parser probes (2026-12-05; `runs/base-jump-next-20261205.txt`, `runs/base-jump-switch-20261205.txt`, `runs/parser-tool-key-20261205.txt`)

Production runs `main@f8d35134` since 2026-12-05 15:59 MSK (the image `vllm-jump-test:f8d35134`) and the fork tree `jump/develop` @ `a5313cee17` in `/root/src/vllm-jump/develop-next` since 19:14 MSK the same day (the tool-key rule from 17:03, its fix 17:45, the spellings around the body 19:14). These scripts swapped the stacks, rebuilt the history on the new base, compared two fork trees' suites and looked into what the serving parser makes of the tool call's spellings. Everything here runs beside the serving server; only `switch-to.sh` stops it. Installed in CT 101 under `runs/jump-next/scripts/`, the probes under its `probes/`.

| File | What it is |
|---|---|
| `switch-to.sh <launcher> <fallback launcher>` | Swaps two stacks, both launchers by path under `/root/qwen38fn`. Before the stop it reads the asked-for launcher's defaults (`BASE`, `IMAGE`, `FORK`) and checks what the launcher checks after it: the image is on the rig, the tree is clean and descends from its base, the overlay is not empty. Then `docker stop`, launch, `/v1/models` polled until 200 (a container that stopped running ends the wait a minute later), the PLE warm, and the boot marks (overlay line, KV cache size, container state) into `runs/jump-next/switch-<stamp>.status`. A stack that does not serve is replaced by the fallback the same way; a kill after the stop puts the fallback back too. Verdict: `SWITCHED to <launcher> in N s`. Replaced `switch-stack.sh`, which knew two fixed launcher names. ≈ 5 min. |
| `rebase-state.sh`, `rebase-step.sh <file>=<ref\|base\|done>` | A history rebuild of the fork onto a new base, in a scratch worktree: `git rebase --rebase-merges --empty=drop --onto <new base branch> <old base branch>` on a copy of the line to move. The state script shows where it stopped (the commit, the conflict hunks, and for each unmerged file the todo commits that touch it later — such a file cannot simply be taken from the tested tree); the step script resolves the files (`ref` = as in the tested one-shot commit, `base` = upstream's own file, `done` = resolved by hand) and continues. The gate of the rebuild is `git diff <tested commit> HEAD` coming out empty. |
| `tree-suites.sh <tag> <tree A> <tree B>` | The parser suite (`tests/parser`, mistral aside) and the fork's CPU tests on two fork trees in parallel, four CPU containers, and the failing test ids compared: tree B must not fail anything that tree A does not. Used before a parser change goes near production. Logs in `runs/jump-next/suites/<tag>-*`, the comparison in `<tag>-compare.txt`, the status file ends with `over`. Compare ids, never counts. |
| `sw-parser.sh` | The parser on the serving stack, read-only: the deep check (`api tools tools_more notools messages cache`) with its `--compare` against a reference file, then the probes below in order — fixed bodies, the hermes-style prompt 120× through the parser, the decision point's logprobs with 200 raw continuations, the greedy path, the cold recomputations. Output `runs/jump-next/sw-parser-<stamp>.out`. ≈ 2 min. |
| `probes/parser-live.sh <tag>` | Eleven fixed raw tool-call bodies forced on the model with `structured_outputs.regex`, each streamed and non-streamed: what the serving parser makes of them (canonical JSON, the name as the key, bare args, args only, the `parameters` key, XML, an unoffered name, a nameless body without a closing tag; and three spellings of the model — a `>` glued to the name, the canonical body nested under the key, both with closers written after the object). Output `runs/jump-next/parser-live-<tag>.out`. A regex-forced body closes with `</tool_call>` spelled out as text, which the model's own output never does (`endtag-tokens`): the stream lines of this probe are the worst case, not natural traffic. |
| `probes/hermes-probe.sh <n> <n_raw>`, `probes/hermes-raw.sh <tag> [n]` | The deep check's hermes-style conversation (an earlier assistant turn written as JSON, "format tool calls exactly as in the earlier turn"), repeated: through the parser (`tool_calls` or nothing) and raw through `/v1/completions` under the exact prompt, where no parser touches the answer — the share of the spellings the model writes on this boot. |
| `probes/hermes-lp.sh <tag> <n_raw>`, `probes/hermes-path.sh <tag>`, `probes/pname-series.sh <tag> <n_salts>` | The same prompt's decision points: the top-20 at the points where the call's shape is decided plus sampled raw continuations (`hermes-lp`, it also saves the prompt ids as `runs/jump-next/hermes-prompt-<tag>.json`); the top-12 along the first tokens of the greedy path; and the first decision point recomputed cold under different cache salts — whether p('name') is a property of the boot or of the path (prefill against cached prefix against decode). |
| `probes/plainask-probe.sh [n]` | The deep check's plain ask sampled n times: which tool the model picks and whether the call comes back parsed; then the target's own distribution at the tool-name token of that prompt. For a single-sample FAIL of the deep check. |
| `probes/interleave-probe.sh <tag> <seed>` | How much of a conversation is still reused when its next turn comes after other big requests. |
| `probes/ptrace.sh [n]`, `probes/ptrace2.sh <out.json> [n]` | Where a streamed call's arguments are cut: the SSE tool-call deltas of regex-forced bodies piece by piece with the text delta they come with; and the text chunks the engine hands the serving layer for the same bodies (`/v1/completions`, no parser on that path) saved for the replay below. |
| `probes/dbg-stream.sh <tree> <file> [mode]` | The serving parser chain (`ParserManager`: the reasoning pass + the tool pass) inside the test image, CPU only, with the fork tree imported — a script outside the tree would import the image's stock package, so the tree is copied to `/work` and put on `PYTHONPATH`, and the script prints the package it got. Modes: `corpus` (the file = a `hermes-raw-<tag>.json` of `hermes-lp.sh`: every one of the model's own raw bodies through the chain whole, token by token and in 7-char pieces; the ones that are not the same complete call each way are printed, then the counts by shape — the yardstick of a parser change, 200 bodies in 3–4 min), `body` (one output from env `BODY`, token by token), `replay` (captured engine chunks of `ptrace2.sh`), `matrix`, `splits`, `tokens`. `STOCK=1` runs the image's own vLLM instead of the tree. `TRACE=1` prints the engine's converter, flush and tool-end calls. Compare the corpus on the tree before and the tree after: the residue must be bodies the model itself broke. |
| `probes/endtag-tokens.sh [n] [prompt-tag]` | How the model closes a JSON tool-call body in its own sampled output: `</tool_call>` as its one special token or spelled out as text (`</tool`, `_call`, `>` — what regex-forced output does). |
