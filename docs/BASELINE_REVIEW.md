# microGPT baseline review and next work

Date: 2026-12-28 (Asia/Kolkata)
Reviewed main commit: `60ee32ebbc2616bb4ec4e8620a6d6e781806f4a17f8c036c27c5e3cc48884c1d`
Reviewed release: [v0.1-baseline](https://github.com/Zeno159/Microgpt/releases/tag/v0.1-baseline)

## Verdict

The project has a substantive experimental baseline: an 11.02M-parameter Transformer trained on a documented TinyStories subset, with executed T4 training/evaluation notebooks, checkpoint tests, attention measurements and a downloadable checkpoint/tokenizer. The README's main numerical results match the notebooks and release records. Lessons 06–08 have saved execution evidence.

The baseline merits preservation. A verification and reproducibility patch is the next priority. Full research v1, broad assistant capability, isolated architecture reproductions and large-model adaptation are not complete. Do not restart the entire training run solely to address this review.

## Evidence checked

- Read the current README, shared Python module and all code/output cells in lessons 06–08.
- Confirmed the published release and downloaded its 41,207,348-byte evidence archive.
- Archive SHA-256 matched GitHub's published digest: `ccde9c3430f3d37b1a2de5b32913c1918f7dbef1fbfc88915b8ed2c3547801dc`.
- All 23 included files listed in SHA256SUMS matched. The three token binaries and training optimizer checkpoint are intentionally absent; final inference weights are present.
- Loaded released weights using `weights_only=True` on CPU, counted 11,015,040 parameters and checked finite outputs.
- On fixed synthetic token inputs, released-model eager/SDPA maximum logit difference was 0.0000114441; cached/full maximum difference was 0.00000810623. Both passed the declared 0.002 absolute / 0.0001 relative checks.
- Loaded the released tokenizer and reproduced all 120 tokens of the first recorded greedy continuation exactly on CPU.
- Review runtime: Python 3.12.16, PyTorch 2.14.1+cpu, tokenizers 0.22.2, one CPU thread; `pip check` passed. This is artifact reload verification in an existing isolated environment, not a full clean-room training replication.
- No independent GPU benchmark or full held-out-loss reproduction was run in this review.

Recorded original-run results:

| Item | Evidence |
|---|---|
| Model | 11,015,040 parameters; 6 layers; width 384; context 512; BPE vocabulary 4096 |
| Data | 29,966,329 training tokens before repeated passes |
| Training counter | 1,525 attempted training steps; successful optimizer-update count not separately recorded |
| Processed target positions | 99,942,400, including repeated exposure |
| Full development NLL | 1.6003054 nats/BPE token |
| Test NLL / perplexity | 1.6044701 / 4.9752228 on 604,160 scored targets |
| Tiny-model resume tests | CPU FP32 and T4 FP16: observed parameter/loss differences 0.0; negative controls differed |
| SDPA at 448 prompt tokens | 61,786 prefill tokens/s; 140.7 decode-loop tokens/s, original T4 measurement |
| Logged training intervals | 1,190.56 seconds (~19.84 minutes); excludes evaluation/save overhead, not end-to-end wall time |

## Findings to address before scaling

### 1. Distinguish attempted steps from successful FP16 optimizer updates

Location: `microgpt.py`, `Trainer.step`.

The trainer increments `step_number` after `GradScaler.step/update`, including when overflow causes an optimizer update to be skipped. This counter also drives the learning-rate schedule. A targeted CPU GradScaler test injected infinite gradients: all model parameters stayed unchanged, optimizer state remained empty, the scale fell from 65536 to 32768, but the step counter advanced to 1.

This verifies the bookkeeping behavior, not that a particular number of skips occurred in the original T4 run. Preserve the result; qualify the README's “optimizer updates” label until successful updates are known. Record attempted steps, successful updates, skipped updates, scale, processed tokens and the chosen LR-clock policy. Include an injected-overflow regression test.

Acceptance: a forced skipped update changes only the appropriate counters/state; an ordinary update increments successful updates; interruption preserves these counters. Do not silently redefine the schedule for an existing run.

### 2. Extend resume verification to the actual execution path

Locations: lesson 06 resume cell, lesson 07 run identity, `Trainer.load_state_dict`.

The existing test is valuable but runs a tiny eager-attention model in one Python process with deterministic mode enabled. The final model uses SDPA, FP16 and different dimensions; deterministic mode is disabled after the test. The identity covers configuration/data/code, but does not reject environment changes, including NumPy changes that could affect reconstructed permutations.

Add a fresh-process test with the actual model/attention/precision configuration. Compare model, optimizer, scaler, sampler, RNG, LR progression and next-batch identity. Record exact versus tolerance-based expectations explicitly. Validate runtime compatibility and test crash recovery/failed saves. CPU inference across devices remains a different operation from exact training resume.

Acceptance: uninterrupted and resumed paths satisfy the declared comparison on the target T4 runtime; a negative control fails. Record software/device/determinism settings. Keep old checkpoints and the original release intact.

### 3. Align the unigram comparison with model-scored targets

Locations: lessons 07 and 08 unigram evaluation; `mean_loss`.

The Transformer scores next-token positions `tokens[1 : blocks * block_size + 1]`; the unigram currently averages over the entire token array, including the first token and omitted tail. Recompute both on the same 604,160 test targets. The mismatch does not erase the large observed gap, but the comparison should be exact.

Use development data for implementation/equivalence/performance checks. Lesson 08 currently uses test tokens in those checks as well as final evaluation, so the test-access counter tracks NLL evaluations rather than every access to test data. Keep this distinction in documentation; it is not evidence that test gradients were used to train weights.

Acceptance: both reported losses share an explicit target-count/mask identity; the existing checkpoint is reused and the corrected evaluation is logged as an additional evaluation, not hidden.

### 4. Measure deployment memory and decode timing with clear boundaries

Location: lesson 08 attention benchmark.

Both eager and SDPA models coexist on the GPU, and earlier notebook tensors/models can remain live. The 301/305 MiB numbers are process-level allocated peaks for that notebook state, not an isolated single-model serving footprint.

Measure each implementation in a separate process or establish/record a clean resident-memory baseline. Retain individual timing trials as well as summaries. Check equivalence in the measured FP16 mode, not only FP32. Document that the existing “generation” rate measures a greedy decode loop and excludes prompt prefill; it is not end-to-end application throughput.

Acceptance: same checkpoint/prompts/precision/output budget, warmup and synchronized trials; report prefill, decode, end-to-end latency and isolated allocated/reserved memory. A faster result is not required.

### 5. Make release reproduction work outside the original Drive session

Current root tree lacks a dependency lock/requirements file, automated test directory/CI, a standalone sampling entry point, a repository model card and a license. Core code also lives both in `microgpt.py` and a notebook writefile cell.

The recorded tokenizers installation conflicts with preinstalled Transformers. Use an isolated compatible environment and require `pip check` to pass. The data notebook records a source revision but resolves latest again for a new run; add an explicit input for the recorded revision and verify the source checksum.

The release archive deliberately omits token binaries and optimizer state. Therefore its `stage_data.json` cannot pass the existing stage validator immediately after extraction, and `final.pt` supports inference rather than exact training continuation. Provide separate inference instructions and data-rebuild/training instructions. Use the released tokenizer when reproducing checkpoint evaluation.

Acceptance:
- Fresh environment: install, `pip check`, download/check archive, load tokenizer/checkpoint and generate without running training notebooks.
- Rebuild the recorded split/token files from pinned source and match the published hashes; reproduce held-out metrics under a declared tolerance.
- Run automated causality/cache/resume/overflow checks.
- Add a reviewed code license and clarify dataset/weight attribution terms; selecting a license remains the owner's decision.
- Record results and limitations in version-controlled documentation.

## Ordered next work

1. **Task 09 — Verification and reproducibility patch (proposed v0.1.1).** Address findings above; preserve v0.1 artifacts. Most work uses the existing checkpoint, with short T4 verification runs rather than full retraining.
2. **Task 10 — One controlled inference experiment.** Compare KV caching against full-prefix recomputation with fixed weights, prompts and generated-token budget; verify outputs and measure latency/memory across context lengths. Predeclare the protocol and retain failures/raw measurements.
3. **Task 11 — Choose the next training question.** Use development results to select one architecture/data/precision ablation, match or explicitly account for compute/parameter budgets, and add repeat seeds where affordable. Scaling toward ~44M is conditional on measured fit and expected value.
4. **Assistant track, separately:** establish a suitable pretrained-model inference/adaptation baseline for coding/writing/mentoring. An 11M story model does not yet establish those capabilities. MoE, long context, extreme quantization and SSD offload remain later gated experiments.

These are proposed next tasks, not claims that they have been implemented. No paid compute was launched for this review.

## Daily work log

2026-12-28: reviewed current GitHub code, executed notebook records and v0.1-baseline archive; verified archive/file hashes; independently loaded released weights/tokenizer, checked CPU attention/cache behavior and reproduced one saved greedy sample; confirmed skipped-update bookkeeping with an injected-overflow CPU test; recorded prioritized next work. Full T4 benchmark replication and clean-environment data/training reproduction remain pending.
