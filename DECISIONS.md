# microGPT decisions and work log

Updated 29 December 2026 · Task 09 · v0.1.1 candidate

The [published v0.1 baseline](https://github.com/Zeno159/Microgpt/releases/tag/v0.1-baseline) has 11,015,040 parameters and a 512-token context. It was trained on a TinyStories subset with 29,966,329 training tokens. Lessons 06–08 and the original release preserve that experiment. The research v1 scope still includes separate adaptation, expert and context studies.

## Decisions

| ID | Choice | Reason |
|---|---|---|
| D050 | Keep the learning rate and budget tied to attempted batches | Preserves the original schedule. Count actual AdamW updates via a post-step hook. Record skips, loss, scale, processed targets and learning rate on every attempt. Historical skip totals are unknown. |
| D051 | Save format 2 at completed batch boundaries | Include model, optimizer, scaler, sampler, RNG, history and counters. Reject incompatible runtime, settings, data and source. Use atomic replacement locally with one writer. Legacy optimizer saves need their original code. Final inference weights remain compatible. |
| D052 | Test recovery in fresh processes | Compare 12 uninterrupted attempts against saving at 5, losing two later attempts and resuming. Require exact complete state, matching next batch, at least one update and a changed result under the wrong sampler position. Record any deterministic-mode retry separately. |
| D053 | Use the original source revision, range and released tokenizer | Verify source and all split hashes. Score the unigram on exactly the same shifted complete blocks as the Transformer. Keep numbered test access records per run directory. |
| D054 | Separate measurement workers by backend | Use development prompts for correctness and timing. Keep FP32/FP16 equivalence checks, raw synchronized times, output IDs and per-process allocated and reserved memory. Report prefill, first token, 63 subsequent tokens and complete 64-token requests separately. |
| D055 | Use an isolated environment and root module for Task 09 | Preserve original notebook outputs, pin direct dependencies, save the resolved versions, run pip check and retain plots and raw reports. |

## Work log

- 28 December. Reviewed v0.1, verified the release archive and recovered a saved greedy sample. A forced overflow reproduced the original step-count ambiguity. [Baseline review](https://github.com/Zeno159/Microgpt/pull/1).
- 29 December. Added verification commands, tests, CI workflow, sampling, documentation and [Colab notebook](09_verification_and_reproducibility.ipynb). Fresh CPU installation passed pip check and all 15 tests in 21.55 seconds. Standalone sampling succeeded. [Resolved test environment](docs/cpu-environment.txt).
- Downloaded and verified all 23 included payload checksums. [Rebuilt all three split hashes](docs/data-verification.json). [Corrected CPU evaluation](docs/cpu-evaluation.json) used four threads. Development NLL 1.600304813 and test NLL 1.604469574 each matched the recorded GPU model score within 0.0000006. The aligned test unigram NLL was 5.890076995 on the same 604,160 targets.
- [CPU attention checks](docs/cpu-attention.json) passed. Greedy outputs matched at all four lengths across the separate CPU workers. Concurrent CPU work makes these timings unsuitable for performance claims. No paid compute launched.

## Pending

- Run the notebook on T4. Review its final SDPA/FP16 resume, corrected evaluation, isolated timing and memory evidence. Retain failures as well as successful trials.
- Review CI, select code and weight licensing terms separately, and decide whether to merge and tag v0.1.1.
- Task 10 compares KV caching with full-prefix recomputation using fixed prompts, weights and output lengths. Later studies include matched-budget ablations, larger-model adaptation, routing, long context, quantization and SSD offload.
