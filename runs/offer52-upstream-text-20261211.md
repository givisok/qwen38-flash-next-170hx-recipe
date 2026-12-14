# A text for vLLM upstream - a DRAFT, not sent (offer 52, written 2026-12-11; one paragraph added 2026-12-14, after #73381)

To send or not to send is the user's word. Everything below is from the
records of 2026-12-11 (`runs/offer49-20261211.txt`, the fix;
`runs/trial49-20261211.txt`, the trial on the fix tree). Before sending:
re-read the numbers against those records, and decide whether the rig is
named (it is named by its cards and its bus only here).

---

## Title

[PP] #71295: a stage that synchronises its host stream inside a step now
waits for the next stage's receive post - PP=3 over PCIe ran two stages wide

## Body

Since #71295 a non-last rank keeps step T's receive of the sampled-token
ring as a `DeferredRecv` and posts it at the end of step `T + pp_size - 1`
(`PPHandler.receive`, `vllm/v1/worker/gpu/pp_utils.py`), so that the receive
"holds no CU until the last rank samples step T".

On our rig that deferral costs most of the pipeline. We measured it, found
the mechanism, and post the receive at once on our side (as before
#71295). Reporting in case the assumption can be documented or made
optional.

### Setup

- PP = 3 on three GPUs (two CMP 170HX 80 GB and one A100 80 GB, all
  capability 8.0) over PCIe, no P2P between the cards; NCCL 2.30.7,
  torch 2.14.0.
- vLLM `a7969e711d` (nightly of 2026-12-10). On `f8d35134`, which predates
  #71295, the same model with the same code runs at full speed.
- The model's **first stage reads an embedding table staged in pinned host
  memory and synchronises its main stream on the host at the start of every
  step** (`cudaStreamSynchronize`; its wait is 9-18 ms a step on the base
  before #71295). This is our model's code, not vLLM's.

### What we see

With the deferral the pipeline runs two stages wide: `{stage 1}`, then
`{stage 2 -> stage 3}`.

- In a mixed step (one prefill chunk beside six decoders), sampled with
  py-spy, the first stage spends **197 ms of a step waiting at its stream
  synchronisation**. On the base before #71295 the same reading is 17.6 and
  8.7 ms in two passes; with the receive posted at once it is 7.8 ms.
- A cold 139k-token prompt beside six decoders takes **29.6 s against
  15.1 s**; beside eight decoders **24.0 s against 15.5 s**.

### The trace

The torch profiler through `/start_profile`, one mixed step, the three
ranks on one clock (`runs/offer49-20261211/tables-unfixed/`):

- Stage 1 ends a step and posts its receive 0.7 ms later. The ring's
  broadcast kernel (`ncclDevKernel_SendRecv`) starts at once and runs for
  **121-124 ms**.
- 12 ms into its next step, stage 1 sits down in `cudaStreamSynchronize`
  for **108-111 ms** and gets up at the moment that kernel ends: rank 0's
  kernel 1518.2 -> 1641.8 ms, rank 1's call into the ring at 1641.7 ms,
  the sync 1531.8 -> 1642.9 ms.
- The period is 247 ms, which is stage 1's own step (245 ms); the steps of
  stage 2 (122 ms) and stage 3 (110 ms) hide inside it.
- The hop itself takes 0.8-1.1 ms (9,052,160 bytes of int8 and 3,536 of
  f32). The ring's data is right: paired by launch order, 0 of 228 calls
  differ in size across the ranks.

### Why (as we read it)

1. A non-last rank's main stream waits, at the step that consumes it, on
   the event of a receive. A host-side synchronisation of the main stream
   therefore also waits for that receive's broadcast kernel to finish.
2. With the deferral the receive is posted at the end of step `T + pp_size - 1`
   and consumed one step later, so the kernel has had no time to finish
   when the next step's synchronisation meets its event.
3. The kernel cannot finish on its own: the broadcast is relayed between
   the non-last ranks (here rank 2 -> rank 0 -> rank 1), so rank 0's kernel
   ends only when rank 1 has posted the same slot - and rank 1 posts at the
   end of its step, which begins about one stage-step later than rank 0's.
4. Rank 0's host, blocked in the synchronisation, cannot run ahead into
   its next step. At every step the first stage waits for the second
   stage's step: the stagger grows to a whole stage-step and the pipeline
   runs two stages wide.

Before #71295 every rank posted in its step T; by `T + pp_size` the kernel
had long finished, and the synchronisation never met it.

#73381 (merged 2026-12-13) came to the same conclusion for another device:
it posts the receive at once on CPU, because "CPU broadcasts block the host
and must also precede the next send." On our rig the NCCL broadcast blocks
the first stage's host in the same way, through its stream synchronisation.

### What posting at once does

`receive` posts the receive at once on every transport - five lines and
the class docstring; the two tests that assert the deferral are replaced
(the patch is 140 lines with them). The same profiler on the same workload
(`tables-fixed/`):

- stage 1's synchronisation: **0.0 ms** (was 108-111);
- the three stages run at once: in one period stage 1's step
  (2121-2247 ms) overlaps stage 2's (2123-2244) and stage 3's (2122-2222);
  the period is **129 ms against 247**;
- the receivers' broadcast kernels still spin (stage 1: 111 ms a step),
  but in their own stream, on a slot the stage consumes two steps later:
  nobody waits for them.

End to end, without the profiler. The fixed candidate against production
on the same boot (production is `f8d35134`, the base before #71295); the
lanes are the medians of three waves, ms a step:

| Reading | Before #71295 (production) | #71295, not fixed | #71295, receive posted at once |
|---|---|---|---|
| cold 139k-token prompt beside six decoders | 15.09 s | 29.6 s | 16.55 s (16.18 s on another boot) |
| the same beside eight decoders | 15.54 s | 24.0 s | 15.48 s (15.05 s on another boot) |
| code, six streams, ms a step | 32.4-36.5 | 42.3 | 33.4 |
| prose, eight streams, ms a step | 28.6-31.4 | 36.8 | 27.6 |
| structured, six / eight streams, ms a step | 27.0-29.3 / 24.2-28.8 | 33.9 / 34.7 | 28.2 / 23.9 |
| pure decode by the counters, 4 / 6 / 8 streams, ms a step | 20.9 / 28.6 / 30.2 | 32.2 / 34.9 / 28.4 | 22.8 / 26.5 / 29.4 |

`tests/v1/worker/test_pp_utils.py` with our tests, which assert that the
receive is posted at once: 14 pass on the fixed tree; on the tree with the
deferral they give "3 failed, 11 passed".

### What we do not claim

- The kernel times are with the profiler on; the end-to-end times are
  without it.- One model, one rig, CUDA only. We did not reproduce it with a stock
  model, and we expect - but have not tested - that any model code which
  synchronises the main stream inside a step is in the same position. We
  did not measure what posting at once costs on NVLink or on ROCm; the
  docstring's reason for the deferral (a CU held until the last rank
  samples) is real: on our rig that is the spinning receive kernel, in its
  own stream, that nobody waits for.
- The remaining 0.5-0.9 s behind production on the prompt beside six
  decoders is not the hand-off any more (the first stage's wait is
  production's own number there).

### Ask

Either is fine with us:

1. a note in the docstring that the deferral assumes no stage synchronises
   its main stream on the host between the post and the peers' posts;
2. or a switch to post at once, for models that do.

---

## Before sending

- [ ] The user's word.
- [ ] Numbers re-read against `runs/offer49-20261211.txt` (the table above
      is copied from its answer block).
- [ ] The patch as a file: `runs/offer49-20261211/fix49.patch` (140 lines,
      sha16 06f4e309de139a6e) - attach or link, the fork itself is not
      published as a repository.
- [ ] Whether the model is named (it is our serving model; its first
      stage's reader is fork code).
