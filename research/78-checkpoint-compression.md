# 78: Checkpoint compression for prefix reuse, WEAVE and RebaseKV (2026-12-01)

Desk research, read-only: engine code and papers read, nothing run, nothing measured. Marks: [V] read in the source named,
[M] measured in the file named, [E] estimate with its arithmetic.

## Recommendation

| Question | Answer |
|---|---|
| WEAVE (arXiv 2611.36893) | **Do not build now.** The recurrent state is 19 % of a Coder stash at 32K tokens, 6 % at 128K, 1 % at 1M. Compressing it 4x to 8x frees 100 to 117 MB per stash: 14 to 16 % at 32K, 5 % at 128K [E]. The KV is 70 to 99 % |
| RebaseKV (arXiv 2611.35764) | **Do not build.** It inherits attention KV across a changed prompt start; the DeltaNet state cannot be position-adjusted, so a hybrid model has no inheritable state. Tested only on dense 7B and 8B models, -2.6 points on GSM8K in its all-optimistic mode [V] |
| What to do instead | **Measure first** (experiment below): the stash holds a full KV copy per checkpoint, so a fork checkpoint and the end of the same conversation store the shared prefix twice [V code]. Sharing that prefix is likely worth more than any state codec |

## 1. What we store today

Code: `engine/server/generator.h`, `prompt_cache.cpp`, `checkpoint_file.h`, `engine/backend/backend.h` (`HostSnap`), `snap_layout.h`.
Every stash is a complete `HostSnap`: tokens, recurrent state, KV, indexer pool, drafter ring [V]. `stash_current` drops an older entry
only if it is not a checkpoint and the new tokens extend it; checkpoint entries (start of the last message, fork before a changing
end) stay beside the end of the conversation, each with its own KV copy up to its position [V `prompt_cache.cpp` lines 121 to 138].
Budget: up to `TONA_PROMPT_SLOTS` 16 conversations including the running one, `TONA_PROMPT_RAM_GB` 12 and 8 GB of RAM left free;
SSD `TONA_PROMPT_CACHE_GB` 16, oldest out [V `docs/how-it-works.md`]. The running conversation lives in VRAM (the KV split of #138 only
sets how much VRAM stays free for it); stashes never go to VRAM.

| Model | Recurrent state | Drafter ring | KV per token | Source |
|---|---|---|---|---|
| Coder (`qwen4exp`) | 134 MB (36 DeltaNet layers, F32, with conv state) | 84 MB | 15.4 KB (int8 KV 12.9 plus indexer pool 1.5, fitted: 100K tokens = 1,763 MB) | [M] `2026-10-24-conversations.md`, [V] `research/35-prompt-cache-prewarm.md` |
| Ornith (`qwen35moe`) | 63 MiB (66 MB) | not read | about 10 KB (10 attention layers x 2 KV heads x 256 x K and V, int8) | state [M] `2026-11-29-cuda-phase0-rtx5090.md`, KV [E] from the model config |

## 2. Bytes and slots

Coder, measured rates; Ornith [E]. Slots = 12 GB of RAM / stash size (the 16-slot cap and the 8 GB free rule can cut it), SSD = 16 GB / size.

| Context | Coder stash | state share | RAM slots | SSD slots | Ornith stash [E] | RAM slots | SSD slots |
|---|---|---|---|---|---|---|---|
| 32K | 724 MB | 19 % | 16.6 (cap 15 stashed) | 22 | 402 MB | 29.9 (cap) | 39.8 |
| 128K | 2,243 MB | 6 % | 5.3 | 7.1 | 1,408 MB | 8.5 | 11.4 |
| 1M | 16.4 GB | 1 % | 0 (never kept, docs: 16.8 GB) | 1.0 | 10.8 GB | 1.1 | 1.5 |

VRAM holds the running conversation only. At 128K a second conversation cannot be kept beside it, so every switch among more than 5 (Coder)
conversations pays a recompute.

## 3. WEAVE

| Point | Finding [V paper, text read] |
|---|---|
| Method | Checkpoints of one trajectory share an anchor state; each further checkpoint stores a low-rank residual, built online from the model's own chunk updates (sketches, no dense SVD), INT8 factors, rank per head from a table (8 to 64), periodic compaction (p = 2), repair of sensitive heads |
| Ratio | 4.26x (Qwen3.5-35B-A3B), 4.12x (Kimi-Linear-48B) against a BF16 state, with the anchors amortized over several checkpoints. INT8 alone: 1.89x; INT4: 3.43x with large losses |
| Quality | Lossy. Readout error 0.41 % (INT8 0.32 %, INT4 6.24 %); state P95 error 3.4 %; MMLU 84.60 to 83.76, AIME 53.33 equal, SWE-bench 34.10 to 33.84 |
| Cost | Encoder 10.6 ms per checkpoint (480 heads, Triton), 94x below dense SVD; 3.5 % interference with decode; restore not timed in the text read |
| Setting | vLLM 0.27.1, 2 x RTX PRO 6000, checkpoints every 528 to 2,112 tokens (17 to 69 GB of state), Qwen state = 3.2K tokens of KV |
| Code and licence | No repository named in the text read [V]: nothing to take over, the method would be built from Eq. 2 to 5; no licence question |
| Difference to Tona | Our state is F32 (a plain INT8 gives 4x, not 1.89x), and we keep at most three states per conversation, not one per 528 tokens. The anchor gain needs several checkpoints per trajectory; a single state is plain INT8 or INT4 with the loss shown in the paper. The state is 134 MB, the KV 505 MB at 32K |
| Where it would pay | Dense checkpoints: one state costs 134 MB = 8.7K tokens of KV for the Coder (paper's Qwen: 3.2K). A finer grid (every 4K tokens) would pay 134 MB per point; WEAVE would bring that to about 20 MB [E] |

Saving per stash [E]: state 134 MB x (1 - 1/4) = 100 MB with INT8, 117 MB at an 8x codec (4.26x of the paper's BF16 baseline doubles on an F32 state).

## 4. RebaseKV (read, code at github.com/jiayujack/rebasekv, Apache-2.0 [V gh api])

| Point | Finding |
|---|---|
| Method | At an agent handoff with a changed role prompt, decode from a position-adjusted KV inherited from the previous agent while the exact prefill runs on a second stream; replay the drafted tokens on the exact cache after a short window |
| Result | First token 2.95x faster (46 against 135 ms, five-agent GSM8K, Qwen2.5-7B, A100); accuracy -2.6 points all-optimistic, equal with the exact path for format-fixing agents |
| Why not for us | Our workload is a hybrid model: the DeltaNet state of the old prefix cannot be shifted to a new prefix, so 36 of 48 (Coder) or 30 of 40 (Ornith) layers have nothing to inherit. A second concurrent prefill competes with the megakernel for the GPU. The goal (first token while the prefill runs) is already met by a prefix hit; the case it covers (changed start, same continuation) is rare in our traces: the checkpoint at the start of the last message handles the common reviewer pattern (1.7 against 48 s) |

## 5. TTFT for a session that resumes after eviction [E]

Recompute time from measured prefill: Coder 1,780 to 1,930 tok/s at 130K, Ornith 2,192 tok/s at 128K [M] `2026-11-20-lever-audit.md`.
Restore from RAM 0.1 to 0.33 s [M]; from SSD about 0.75 s for 2.2 GB at 3 GB/s [E].

| Case at 128K | Without codec | With a 117 MB state saving | TTFT effect |
|---|---|---|---|
| Resume after eviction (Coder) | 131,072 / 1,850 = 71 s | same | the cost of a miss |
| Resume from RAM | 0.3 s | 0.3 s | none: restore moves fewer bytes, 117 of 2,243 MB |
| 6 sessions, random order, Coder | slots 5.3: hit 88 % | slots 5.64: hit 94 % | 0.056 x 71 s = 4.0 s per resume on average |
| 8 sessions, Coder | hit 66 % | 70.5 % | 3.0 s |
| 8 sessions, Ornith | slots 8.5: hit 100 % | 100 % | none |

Cyclic round-robin access with LRU gives no hits above the slot count whatever the size, so the table is the optimistic case. The
gain is a few seconds in a corner (more than 5 conversations of 128K at once), against a 71 s miss. The same arithmetic for dropping
the duplicate KV of a fork checkpoint: two checkpoints at 100K and 128K cost 1,763 + 2,243 = 4.0 GB; with the shared prefix stored once
2.4 GB, 40 % less [E], about 13 times the 117 MB of the state codec.

## 6. Smallest experiment (no GPU, CPU only, minutes)

Question: how much of the stash is duplicate, and is the Coder's state residual low-rank?

1. Take the checkpoint files of two related checkpoints of one conversation from a `TONA_PROMPT_CACHE` directory (fork at A, end at B, written by one Claude Code run; `checkpoint_file.h` gives the layout: head, logits, state, KV, pool, drafter ring).
2. Compare KV[0..A) of both byte for byte: the share of equal bytes and the bytes saved if stored once.
3. Subtract the two states per DeltaNet layer and head (128 x 128, F32), compute the SVD rank for 95 % of the residual energy, and the error of a plain INT8 and INT4 round trip. Plan, expectation and decision rule first in a measurement file (rule 2): expectation: equal KV bytes up to A; median residual rank of at most 8 for A to B of 4K to 40K tokens (the paper reports 2 to 5 on Qwen3.5).
4. Decision: build KV prefix sharing if the duplicate is at least 20 % of the stash bytes of conversations with two checkpoints; build a state codec (INT8 first, WEAVE only for a dense checkpoint grid) only if the state is above 20 % of the stash after that; then the quality check of rule 3 (top-1 and KL after restore) needs one GPU run.

## 7. Prior art

Change type: none.

- [WEAVE, arXiv 2611.36893](https://arxiv.org/abs/2611.36893), status: read (text). Not taken now, see section 3.
- [RebaseKV, arXiv 2611.35764](https://arxiv.org/abs/2611.35764), status: read (text). Not taken, see section 4.
- [Marconi, arXiv 2411.19379](https://arxiv.org/abs/2411.19379), [Sparse Prefix Caching, arXiv 2605.05219](https://arxiv.org/abs/2605.05219), [Tail-Replay, arXiv 2608.30310](https://arxiv.org/abs/2608.30310): the prefix-cache family already in [10](10-prefix-cache-hybrid.md); WEAVE cites the first two.

Search: tools/papers/scan.py topics v1; topics: kv-cache, memory-pressure, long-context; terms: "recurrent state checkpoint", "prefix cache hybrid", "state compression"; window: 2025-12-01..2026-11-30 (12 months); sources: arXiv scan of 2026-11-26..2026-11-27 (screened in research/papers-screened.tsv), research/papers.md, research/papers-screened.tsv, the two papers.
