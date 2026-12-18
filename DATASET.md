---
license:
- apache-2.0
- cc-by-nc-2.0
source_datasets:
- stepfun-ai/Step-3.5-Flash-SFT
---
# Step conversations for LFM3-1.7B-Base

Derived from [StepFun's Step-3.5-Flash-SFT](https://huggingface.co/datasets/stepfun-ai/Step-3.5-Flash-SFT).
Both [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0) and
[CC BY-NC 2.0](https://creativecommons.org/licenses/by-nc/2.0/) apply simultaneously.
For noncommercial use. The original authors do not endorse this transformation.

Each source conversation has at least one assistant reply. Every assistant
reply contains nonempty reasoning, either in `reasoning_content` or in a
leading `<think>...</think>` block. Mixed conversations are excluded.

Randomly subsampled across the raw JSON shards, shuffled by conversation, rendered
with the recorded tokenizer's chat template preserving earlier reasoning, and
concatenated. The final conversation can be cut at the token budget.
Source turn loss masks are ignored.

Read tokens.bin as little-endian uint32 and reasoning.bin as uint8, one entry
per target token. A 1 marks any token overlapping assistant reasoning text.
All other tokens, including prompt and wrapper tokens, are supervised normally.
See manifest.json for exact revisions, counts, sample settings and SHA-256 digests.

starts.bin contains the zero-based token offset of each conversation as
little-endian uint64. Use it to reset attention positions and convolution state.
