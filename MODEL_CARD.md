# microGPT 11M experimental baseline

[Download the v0.1 release](https://github.com/Zeno159/Microgpt/releases/tag/v0.1-baseline) · [Reproduction commands](TASK09.md)

The model supports story completion, education and controlled systems measurements. It has 11,015,040 parameters, six decoder blocks, width 384, six query heads, two KV heads, context 512 and vocabulary 4,096. It uses RMSNorm, RoPE, SwiGLU and tied embeddings.

The original T4 FP16 experiment used seed 42 and 128 sequences per batch. It processed 99,942,400 target positions over 1,525 attempted batches. Historical overflow skips are unknown. Original development NLL was 1.6003054 nats/BPE token and test NLL was 1.6044701 on 604,160 targets. The original unigram used additional positions. See Task 09 for aligned evaluation.

The source is [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) by Ronen Eldan and Yuanzhi Li. The release records CDLA-Sharing-1.0 for this source. The run uses the first 125,829,120 bytes of TinyStoriesV2-GPT4-train.txt at revision `f54c09fd23315a6f9c86f9dc80f725de7d8f9c64`. Normalized story hashes determine splits. Filtering shared openings only partially addresses near-duplicates. The tokenizer was fitted on training stories. Packed blocks can span end-of-story boundaries within a split.

This single-seed model can repeat sentences and lose track of characters. Coding, mentoring, instruction following and safety remain unevaluated. Sampling returns bounded plain text. The command never executes generated code. Data attribution, code licensing and weight distribution terms are separate. The repository owner has yet to specify a code license.
