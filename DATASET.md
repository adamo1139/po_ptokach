---
license:
- apache-2.0
- cc-by-nc-2.0
source_datasets:
- stepfun-ai/Step-3.5-Flash-SFT
---
# loopy pica

Step conversations for LFM3-1.7B-Base.

Derived from [StepFun's Step-3.5-Flash-SFT](https://huggingface.co/datasets/stepfun-ai/Step-3.5-Flash-SFT).
Both [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0) and
[CC BY-NC 2.0](https://creativecommons.org/licenses/by-nc/2.0/) apply simultaneously.
For noncommercial use. The original authors do not endorse this transformation.

Each source conversation has at least one assistant reply. Every assistant
reply contains nonempty reasoning, either in `reasoning_content` or in a
leading `<think>...</think>` block. Mixed conversations are excluded.
JSON-encoded tool arguments are decoded into objects for the LFM3 template.
Malformed tool arguments exclude the whole conversation.
Tool lists on the initial system or user turn are rendered using LFM3's
native `<tools>` block. Source calls can reference undeclared functions.

Raw JSON shards were visited in a seeded random order until the token budget
was reached. The shard list is in the manifest. Topic frequencies may reflect
the selected shards. The recorded chat template preserves earlier reasoning.
Selected conversations were shuffled and trimmed to the exact token budget.
Source turn loss masks are ignored.

Read tokens.bin as little-endian uint32 and loss_types.bin as uint8, one entry
per target token. Code 0 marks ordinary targets, 1 marks assistant reasoning,
and 2 marks user content. The training recipe weights user tokens at 0.2
throughout, reasoning at 1 then 0.05, and all other tokens at 1.
See manifest.json for exact revisions, counts, sample settings and SHA-256 digests.

starts.bin contains the zero-based token offset of each conversation as
little-endian uint64. Use it to reset attention positions and convolution state.
