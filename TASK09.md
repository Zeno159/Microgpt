# Task 09 · Reproduce the baseline

[Open the notebook on Colab](https://colab.research.google.com/github/Zeno159/Microgpt/blob/codex/task09-verification/09_verification_and_reproducibility.ipynb) and select a T4. Use **Run all** and mount Drive. The notebook creates a fresh checkout and isolated environment, checks the GPU identity, and records each command. CUDA dependencies may take several minutes and several GB of storage.

The final cell saves `MyDrive/microgpt_task09/<run>/task09_evidence.zip`. The zip contains logs, raw trials, plots, the Git revision and dependency versions. Local resume checkpoints, token files and model weights stay outside it. If a measurement fails, keep the archive for diagnosis. A setup failure leaves the command log in the same Drive folder.

## Command-line setup

Use an empty directory. The following commands use a CPU wheel. The notebook selects the cu130 wheel for the recorded CUDA environment.

```bash
git clone --branch codex/task09-verification https://github.com/Zeno159/Microgpt.git
cd Microgpt
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m pip check
python -m pytest -q
python task09.py fetch
python task09.py sample --prompt "Once upon a time" --tokens 64
python task09.py verify-resume --tiny --out runs/small
```

Direct dependencies are pinned. The isolated environment avoids changing Colab's installed Transformers. Capture the full environment with `python -m pip freeze`. Standalone sampling needs the release bundle only. The default bundle directory is `artifacts/release`. Its published SHA-256 is `ccde9c3430f3d37b1a2de5b32913c1918f7dbef1fbfc88915b8ed2c3547801dc`. The checksum manifest lists three omitted token binaries and the original optimizer checkpoint. Final inference weights and the tokenizer are included.

## Rebuild data and evaluate

```bash
python task09.py rebuild-data
python task09.py verify-data
python task09.py evaluate --out runs/evaluation
```

Reconstruction fetches the pinned 120 MiB range, checks its digest, repeats the original story split and opening filter and reuses the released tokenizer. All three binary hashes must match. To reuse existing data, skip reconstruction and pass `--data /path/to/microgpt_baseline/data` to verify-data, evaluate and benchmark. The original folder is read-only for those commands.

The first token supplies context. The model scores only complete blocks, so the unigram must score the same shifted slice starting at index 1. Each evaluation saves the target hash and count for both predictors, a plot and a numbered report. The access ledger counts attempts in that output folder. The original evaluation and separate reproduction runs remain separate records. Use development prompts for attention checks.

## Final configuration on GPU

In a CUDA environment after setup and data verification, use fresh resume and attention output directories.

```bash
python task09.py verify-resume --device cuda --out runs/t4-resume
python task09.py evaluate --device cuda --out runs/t4-eval
python task09.py benchmark --device cuda --out runs/t4-benchmark
```

| Check | What counts as a pass |
|---|---|
| Recovery | 12 uninterrupted attempts match a fresh process restored after 5 attempts. Two additional unsaved batches are replayed. Every tensor, counter, loss, learning rate, RNG, sampler and next-batch hash matches exactly. An altered cursor changes weights. |
| Evaluation | Model and unigram use 613,376 development and 604,160 test targets. Each model NLL differs by at most 0.001 nats per BPE token from v0.1. |
| Attention | Compare logits, causality, cached chunks and single-token decoding at lengths 64, 128, 256 and 448. FP32 uses absolute/relative tolerances 0.002/0.0001. FP16 uses 0.02/0.01. |
| Measurement | Greedy IDs match across both methods. Keep all measurements even if SDPA runs slower. A changed trajectory is flagged for review. |

The short GPU recovery check starts from released weights and uses synthetic tokens, original batch size 128, SDPA, FP16 and the original schedule horizon. The default uses the original mode with deterministic algorithms disabled. If exact replay fails, try `--deterministic` in another directory and retain both reports. That second run tests a different configuration.

Each benchmark worker loads one model. The second round reverses backend order. At each length the worker discards two warmups and records five trials per round by default. CUDA timings synchronize the device. Report time to first token, prefill throughput, 63 subsequent decode steps and complete 64-token model generation. Timing excludes tokenization, loading, HTTP and text conversion. PyTorch resident, incremental peak, peak allocated and peak reserved bytes are recorded. CPU memory fields are null. SDPA selects its backend automatically.

## Compatibility

The learning-rate schedule and token budget follow attempted batches, preserving v0.1 behavior. An AdamW post-step hook counts successful updates. Format 2 saves the counters, scaler, history, model, optimizer, RNG and sampler. It rejects changes in code, training tokens, configuration or recorded runtime. Restore older optimizer checkpoints with their original code. The published final inference file still works. Local saves flush and atomically replace one file with a single writer. Drive holds derived reports, since network filesystems can have different durability guarantees.
