<div align="center">

# microGPT

**From first principles to efficient language model systems.**

A from-scratch decoder-only Transformer and an experimental platform for resource-efficient language model research.

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white) ![PyTorch](https://img.shields.io/badge/PyTorch-2.14-EE4C2C?logo=pytorch&logoColor=white) ![Parameters](https://img.shields.io/badge/Parameters-11.02M-334155) ![Status](https://img.shields.io/badge/Status-Experimental%20baseline-blue)

[Results](#results) · [Architecture](#architecture) · [Reproduce](#reproduce) · [Research roadmap](#research-roadmap)

</div>

## Overview

microGPT investigates how language models learn, how their training can be made reproducible, and how their execution can be made more efficient under constrained compute budgets. Starting with character-level probability models, the project builds up to a modern Transformer trained from random initialization, with a reusable training engine, tested checkpoint recovery, held-out evaluation and hardware-specific inference profiling.

The broader objective is to develop a research platform for efficient expert adaptation and context management, eventually supporting compact coding, writing and mentoring assistants. The current model is a story-completion baseline, not an instruction-tuned assistant.

## Results

Recorded notebook runs on a single NVIDIA Tesla T4 (14.56 GiB VRAM):

| Metric | Recorded result |
| :--- | ---: |
| Trainable model parameters | **11,015,040** |
| Training split tokens (before repeated training passes) | 29,966,329 |
| Attempted training batches | 1,525 |
| Training token positions processed (steps × batch × context) | 99,942,400 |
| Development NLL | 1.6003 |
| Held-out test NLL | **1.6045** |
| Held-out test perplexity | **4.9752** |
| Test tokens scored | 604,160 |
| Final logged training throughput | 83,043 tokens/s |
| Peak pilot training throughput | 98,106 tokens/s |
| SDPA generation throughput, 448-token prompt | 140.7 tokens/s |

Source: [training notebook](data_preparation_and_baseline_training.ipynb) and [evaluation notebook](evaluation_and_release_evidence.ipynb). NLL is in nats per BPE token; perplexity is exp(NLL). Results are saved execution outputs, not independently replicated measurements. Training token positions include repeated exposure to the corpus. The original FP16 trainer counted attempted batches. The number of successful updates in that run is unknown because overflow skips were not logged separately.

### Learning dynamics

![Training and development loss curves](loss_curves.png)

| Attempted batch | Training NLL (interval mean) | Development NLL (fixed subset) |
| ---: | ---: | ---: |
| 200 | 4.891 | 2.980 |
| 400 | 2.468 | 2.147 |
| 600 | 1.977 | 1.885 |
| 800 | 1.800 | 1.757 |
| 1,000 | 1.684 | 1.682 |
| 1,200 | 1.606 | 1.634 |
| 1,400 | 1.567 | 1.608 |
| 1,525 | 1.523 | 1.600 |

The original unigram reference reported test NLL 5.8900 using the full stream. It included the initial token and short tail excluded from the Transformer score. Task 09 aligns both predictors on 604,160 targets. The [Task 09 CPU replay](docs/cpu-evaluation.json) measured **1.604470** for microGPT and **5.890077** for the aligned unigram. The v0.1 run recorded one test NLL evaluation. Subsequent reproduction runs are separate evaluations.

### Attention efficiency

Eager attention versus PyTorch scaled dot-product attention (SDPA), same model, Tesla T4, FP16 autocast, batch size 1, median of 10 runs. Rates are tokens/s.

| Prompt tokens | Eager prefill | SDPA prefill | Eager generation | SDPA generation |
| ---: | ---: | ---: | ---: | ---: |
| 64 | 6,822 | 8,647 | 112.6 | 138.6 |
| 128 | 13,713 | 17,150 | 112.2 | 135.2 |
| 256 | 28,109 | 35,123 | 111.4 | 138.4 |
| 448 | 49,174 | 61,786 | 112.8 | 140.7 |

At 448 prompt tokens, SDPA delivered approximately **1.26× prefill throughput and 1.25× generation throughput**, with notebook-wide peak GPU allocations of 301 MiB versus 305 MiB. These peaks include both resident models and earlier tensors. Use the Task 09 measurements for single-model memory. These are workload-specific measurements, not universal speedups or proof of a particular fused kernel being selected. On CPU (FP32) the gain was not consistent: SDPA was slower for 64-token prefill and slightly slower for generation at 448 tokens.

![Prefill and generation throughput, eager vs SDPA, on CPU and Tesla T4](attention_speed.png)

### Generation example

Prompt: `Once upon a time there was a friendly rabbit called Jack. Jack was always hopping around and looking for something to do.`

> One day he saw something sparkly in the corner of the woods. He walked over to it and said, "What is that?"
> Jack was surprised but he was also curious. He asked, "What is it?"
> The rabbit smiled and said, "I'm just looking for something special. Follow me."

Excerpt from the recorded temperature 0.8, top-k 50 sample. It already shows a typical failure: Jack, a rabbit, is suddenly talking to "the rabbit". Longer samples also show repetition. Generation was capped at 120 new tokens, so the recorded end-of-story rate (2 of 20 under each decoding policy) is affected by that limit. See the evaluation notebook for complete samples.

## Architecture

```mermaid
flowchart TD
    A[Text] --> B[BPE tokenizer] --> C[Token embeddings] --> D
    subgraph Block ["Decoder block × 6"]
        D[RMSNorm] --> E[Grouped-query causal attention + RoPE] --> F[Add residual]
        F --> G[RMSNorm] --> H[SwiGLU feed-forward] --> I[Add residual]
    end
    I --> K[Final RMSNorm] --> L[Tied vocabulary projection] --> M[Next-token logits]
```

| Configuration | Value |
| :--- | :--- |
| Architecture | Autoregressive decoder-only Transformer |
| Decoder layers | 6 |
| Hidden width | 384 |
| Query / key-value heads | 6 / 2 |
| Head dimension | 64 |
| Feed-forward width | 1,024 |
| Context window | 512 tokens |
| Vocabulary | 4,096 BPE tokens |
| Normalization / position encoding | RMSNorm / RoPE |
| Feed-forward activation | SwiGLU |
| Embeddings | Tied input/output weights |
| Attention | Eager reference and SDPA; KV caching |
| Optimizer | AdamW, warmup, gradient clipping |
| Training precision / batch | FP16 / 128 sequences |
| Seed | 42 |

Modern architectural components were introduced together; their individual contributions have not yet been isolated through ablation.

## Data and training

The baseline uses a pinned subset of [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories), a synthetic simple-English story corpus (CDLA-Sharing-1.0). Stories are split by normalized-content hash, and shared openings are partially filtered across splits. The BPE tokenizer is trained exclusively on the training split.

| Split | Stories | Encoded tokens |
| :--- | ---: | ---: |
| Train | 147,425 | 29,966,329 |
| Development | 3,033 | 613,501 |
| Test | 2,964 | 604,559 |

Evaluation scores complete blocks, so scored token counts differ slightly from encoded counts. Dataset revision, source checksum and split rules are recorded in the data notebook. Near-duplicate filtering is partial, not a guarantee against semantic overlap.

The GPU pilot selects a batch size using measured throughput and a reserved-memory threshold. At batch 128, the pilot recorded 11.24 GiB peak allocated and 11.89 GiB peak reserved VRAM. The estimated training duration was 17 minutes based on pilot throughput; this is not a measured end-to-end runtime.

## Reliability and reproducibility

| Verification | Recorded outcome |
| :--- | :--- |
| Causal invariance, attention equivalence and KV-cache checks | PASS |
| Tiny-batch overfit | NLL 4.2090 → 0.00829 |
| Interrupted vs uninterrupted CPU FP32 training | Maximum parameter and loss differences: 0.0 |
| Interrupted vs uninterrupted T4 FP16 training | Maximum parameter and loss differences: 0.0 |
| Resume negative control | Nonzero loss difference on CPU and GPU |
| Eager vs SDPA FP32 relative gradient difference (GPU) | 1.71 × 10⁻⁶ |
| Training, data, baseline and evaluation stage manifests | PASS |

The training engine saves model and optimizer state, precision scaler, sampler state, step counter and Python/PyTorch RNG state, including CUDA RNG where applicable. Run identity checks and hashed stage artifacts help prevent incompatible resumes. The resume tests used a tiny model (dropout 0.1, eager attention, PyTorch deterministic mode), not the 11M training run with SDPA. Exact recovery was observed in those controlled tests, not guaranteed across arbitrary hardware or software versions.

## Reproduce

**[Open Task 09 in Colab](https://colab.research.google.com/github/Zeno159/Microgpt/blob/codex/task09-verification/09_verification_and_reproducibility.ipynb)** · [Command guide](TASK09.md) · [Decision log](DECISIONS.md) · [Model card](MODEL_CARD.md)

Select a T4 and run the notebook from top to bottom. It uses the public checkpoint, verifies the token files and records a short resume experiment plus isolated benchmarks. It saves the reports and plots under `MyDrive/microgpt_task09`. You can use this workflow without repeating training.

For CPU sampling after [installing the dependencies](TASK09.md), run

```bash
python task09.py fetch
python task09.py sample --prompt "Once upon a time" --tokens 64
```

### Historical notebook runs

Lessons 06–08 preserve v0.1 and its recorded results. Run them in a separate directory if revisiting the original experiment. Lesson 06 writes its old copy of `microgpt.py` into the working directory. Task 09 imports the current root module in a fresh checkout.

Clone the repository or open the notebooks directly in Google Colab:

```bash
git clone https://github.com/Zeno159/Microgpt.git
cd Microgpt
```

### Foundations

| Stage | Notebook |
| :--- | :--- |
| 01 — Tokenization and count-based bigram | [Open](Tokenization_and_bigram_model_understanding.ipynb) |
| 02 — Neural bigram and gradient descent | [Open](Training_a_bigram_model.ipynb) |
| 03 — Context windows, embeddings and MLP | [Open](3.Contexst%20window%2C%20embedding%20and%20MLP.ipynb) |
| 04 — Causal self-attention | [Open](Casual%20Attention.ipynb) |
| 05 — Tiny decoder-only Transformer | [Open](5.Decoder%20only%20Transformer.ipynb) |

### Research baseline

Run stages 06–08 sequentially using the same persistent run directory. Enable a GPU runtime for the recorded GPU configuration. Use a separate run directory for smoke tests and full experiments.

| Stage | Purpose | Launch |
| :--- | :--- | :--- |
| 06 | Generate shared Python module; verify model and resume | [Colab](https://colab.research.google.com/github/Zeno159/Microgpt/blob/main/training_and_resume.ipynb) |
| 07 | Prepare corpus, fit tokenizer, profile GPU, train baseline | [Colab](https://colab.research.google.com/github/Zeno159/Microgpt/blob/main/data_preparation_and_baseline_training.ipynb) |
| 08 | Held-out evaluation, generation, speed tests, evidence export | [Colab](https://colab.research.google.com/github/Zeno159/Microgpt/blob/main/evaluation_and_release_evidence.ipynb) |

Recorded environment: Python 3.13.18, PyTorch 2.14.1+cu130, CUDA build 13.0, Tesla T4. The notebooks generate `microgpt.py` and persist artifacts under Google Drive's `microgpt_baseline` directory. A dependency warning was recorded for tokenizers 0.22.2 versus the preinstalled Transformers package; use an isolated compatible environment and verify dependencies before reproduction. The recorded stages nevertheless completed.

Stage 08 exports a model card and a 39.3 MiB evidence archive in the run directory. The archive, including the final weights and tokenizer, is attached to the [v0.1-baseline release](https://github.com/Zeno159/Microgpt/releases/tag/v0.1-baseline). Task 09 separates inference, dataset reconstruction and evaluation from training reproduction.

## Research roadmap

The next phase moves beyond baseline implementation toward controlled systems research. All items below are proposed or pending unless explicitly identified as recorded results above.

### Track A — Resource-aware expert adaptation

**Research question:** Can adaptive expert selection and nonuniform low-rank capacity improve task quality under real latency and memory constraints?

- Establish a compatible 3–4B pretrained-model inference and adapter-training baseline.
- Implement a small full-expert MoE/upcycling prototype, distinct from routed adapters.
- Compare single LoRA, fixed top-1/top-2 routing and a reproduced adaptive baseline under declared parameter or compute budgets.
- Measure quality, routing overhead, expert utilization, total/active/trainable parameters, latency, VRAM and cost.

### Track B — Useful context under changing evidence

**Research question:** How should a compact assistant manage context when evidence changes across turns under memory and latency constraints?

- Freeze model weights and generation settings; compare full context, bounded retrieval and a compatible published KV-cache policy.
- Evaluate at supported 4K, 8K, 16K and 32K lengths; 64K/128K are gated stretch goals.
- Test retrieval, aggregation, corrections and stale-evidence failures using matched histories and output budgets.
- Report quality, memory, end-to-end latency and policy overhead, including failures and timeouts.

### Longer-term systems exploration

| Direction | Proposed investigation |
| :--- | :--- |
| From-scratch scaling | ~44.6M reference decoder after measured feasibility |
| Low-bit inference | QLoRA, native ternary/low-bit models and weight quantization |
| Memory-efficient context | KV compression, TurboQuant-style methods, MLA and sparse attention |
| Storage-aware execution | SSD-backed expert/KV offload, caching and prefetching |
| Training systems | Precision, packing, checkpointing, optimizer and distributed-training trade-offs |
| Assistant deployment | Coding, writing and mentoring evaluation; sandboxed tools and observability |

Research claims require prior-art review, strong baselines, matched budgets, held-out evaluation and repeated seeds where feasible. Neither novelty nor publication acceptance is claimed. Multi-billion-parameter adaptation is not multi-billion-parameter pretraining from scratch.

## Limitations and release status

- One recorded training seed on a single synthetic English corpus; no broad generalization claim.
- The current 512-token model is not instruction-tuned or safety-trained and has not been evaluated for coding or mentoring.
- Performance measurements are specific to the recorded configuration and hardware.
- Independent full training replication, isolated architecture ablations and the two research studies remain pending.

The experimental baseline has recorded training and evaluation evidence. The full research v1 release is not yet established. No repository license is asserted here.

## Selected technical references

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
- [RoFormer / Rotary Position Embedding](https://arxiv.org/abs/2104.09864)
- [Grouped-Query Attention](https://aclanthology.org/2023.emnlp-main.298/)
- [FlashAttention](https://arxiv.org/abs/2205.14135)
- [TinyStories](https://arxiv.org/abs/2305.07759)
- [QLoRA](https://arxiv.org/abs/2305.14314)
- [Sparse Upcycling](https://arxiv.org/abs/2212.05055)
- [RULER](https://arxiv.org/abs/2404.06654)
- [BitNet b1.58](https://arxiv.org/abs/2402.17764)
- [TurboQuant](https://arxiv.org/abs/2504.19874)

## Author

**Prajit Mandowara** · [GitHub](https://github.com/Zeno159)

Independent language model engineering and research project. Feedback, reproducibility reports and technical discussion are welcome through [GitHub Issues](https://github.com/Zeno159/Microgpt/issues).

---

<div align="center">
Build from first principles. Measure before optimizing. Make every result reproducible.
</div>
