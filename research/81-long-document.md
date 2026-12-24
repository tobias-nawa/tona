# 81 — Fast question answering over large documents (100K-150K tokens) in Tona

Research note for issue #60, 2026-11-29. Research only: no engine code changed, nothing built, nothing run on the GPU.

Marks: **[read]** our measurement file or source read completely for the statement; **[abstract]** arXiv abstract page read;
**[snippet]** search result only (not verified); **[calc]** own calculation from read numbers; **[estimate]** extrapolation, no
measurement. Rates are named: **prefill** (prompt tokens per s) or **decode** (generated tokens per s). Authors' numbers are
theirs, on their hardware.

## 0. Summary

1. **150K tokens cost 2 minutes of prefill on Bolt and about 75 s on Ornith today** [estimate from the 64K/128K rows].
   No single kernel lever gets Bolt below about 85 s; the compute ceiling is about 2.3x today's rate (section 1).
2. **"First answer within seconds" needs a different path, not a faster prefill:** ingest in the background on upload, a
   retrieval lane (chapters picked by BM25 + outline) that answers from 15-30K tokens while the full ingestion runs, and a
   persisted checkpoint so every follow-up is a cache hit (sections 2, 5, 7).
3. **Every follow-up can be instant already:** document first, question last, checkpoint at the start of the last message
   exists today [read: `research/35`, `docs/how-it-works.md`]. A follow-up then costs the question's prefill plus the first
   token, about 0.5-1 s at 150K [estimate].
4. **Bolt's attention has no RoPE** [read: `engine/model/nemotron_h_moe.h`], so its KV is position independent in the narrow
   sense, but the Mamba-2 state is not composable: documents combine as a prefix chain, not as independent blocks (section 3).
5. **Decode at 150K stays at 30-35 tok/s on Bolt** (7 % of a pass is KV read); on Ornith the attention decode is about 5x
   above its bandwidth bound at 128K, that is the decode lever (section 4).
6. **Quality is the open risk:** no vendor number exists for Bolt or Ornith past 64K. Our first measurement (section 10, 40 questions over
   5 documents of 67K-175K tokens) finds both models at 38 of 40 in full context and 38-39 of 40 with the retrieval lane; the set is easy, so
   speed levers that change numbers still need their own check (section 5).

## 1. Prefill: ceiling, state, levers

### 1.1 Where the time goes (read)

| | Bolt (88 blocks: 40 Mamba-2, 8 attention, 40 latent MoE) | Ornith (40 blocks: 30 DeltaNet, 10 attention, MoE) |
|---|---|---|
| Rate today, **prefill** | 1,415 / 1,578 / 1,429 (code), 1,524 (document) at 2K / 16K / 64K; no run above 64K | 2,582 / 4,082 / 2,964 / 2,192 at 2K / 16K / 64K / 128K |
| Linear part per token (no attention) | about 0.57-0.61 ms [calc from 16K and 64K rows] | about 0.19 ms at 64K [calc: 12.5 s of 19.85 s] |
| Attention kernel | 8 layers, hd 128, 32 Q / 2 KV heads, 49-51 % of WMMA peak | 10 layers, hd 256, 49 % of peak |
| Dense f16 GEMM | 37 % of kernel time, about 28 % of peak (P1, 2026-11-19, before the attention kernel) | 17-23 %, 58 % of peak at 16K |
| Expert GEMM | 12.5 % (IQ2_XXS, dequantisation fused in LDS) | 17-24 %, 39 % of peak |
| Recurrent part | Mamba-2 chunked SSD 4.2 % | DeltaNet 10-19 %, at 2.5x its VALU bound |
| Element-wise (norm, conv, relu2, sum) | about 13 % | about 16 % |
| Idle gaps | none worth a share | 45 % at 2K (PCIe waits), 3.8 % at 16K, 2.6 % at 64K |

Sources: `research/measurements/2026-11-19-bolt-opt2.md` (P1), `2026-11-20-ornith-prefill.md` (Result 1),
`2026-11-20-ornith-bolt-clean-state.md`, `2026-11-19-prefill-attention.md`, BENCHMARKS rows 2026-11-19/20.

### 1.2 The 150K curve [calc]

Causal attention costs 2 N² H·d FLOP per layer; both models have H·d = 4,096 per layer, so Bolt (8 layers) is 80 % of
Ornith's attention (10 layers). From Ornith's measured 7.4 s at 64K (336 TFLOP at 49 % of peak) and Bolt's 5.9 s:

| N | Bolt attention | Bolt total | Ornith attention | Ornith total |
|---|---:|---:|---:|---:|
| 64K | 5.9 s (13 %) | 46 s (measured 1,429 tok/s) | 7.4 s (37 %) | 22 s (measured 2,964) |
| 100K | 14 s | about 75 s | 17 s | about 40 s |
| 150K | 31 s (25 %) | **about 120 s (110-140), 1,250 tok/s** | 39 s (57 %) | **about 75 s (70-85), 2,000 tok/s** |

The Ornith 128K row is 11 % above this model, so 150K carries that margin [calc]. **Estimates, not measured**: Bolt past 64K
and both at 150K have never run. Attention is a quarter of Bolt's 150K prefill and more than half of Ornith's: sparse prefill
attention helps Ornith far more.

### 1.3 Ceiling per layer type [calc]

Weights per token: Ornith 1.43 G dense + 1.01 G expert, so 4.9 GFLOP; Bolt about 18 GFLOP (9 B active, 2 FLOP per weight)
[estimate, active parameter count from the model name].

| | Peak-based rate (f16, 93 TFLOPS) | Today | Realistic ceiling (GEMM at 75 % of peak, VALU-bound recurrence, memory-bound element-wise at 315 GB/s) |
|---|---:|---:|---|
| Ornith, 16K | 18,600 tok/s | 4,082 (22 %) | about 7,800 tok/s (1.9x); with fp8/int8 GEMMs about 10,500 [estimate] |
| Bolt, 16K | 5,100 tok/s | 1,578-1,615 (31 %) | about 3,600 tok/s (2.3x) [estimate] |

The gap per family, from the profile: Ornith expert GEMM 0.88 s against 0.35 s roofline at 16K, dense GEMM 0.85 against 0.49,
DeltaNet 0.70 against about 0.3, element-wise 0.56 s that a fusion pass can halve. Bolt's dense GEMM at 28 % of peak is the
largest single gap: raising it to Ornith's 58 % would take about 18 % off the Bolt prefill [calc: half of 37 %].
**The ceiling is about 2x today; we are at 31 %/22 % of the f16 peak; the next step is the Bolt dense GEMM tile (Ornith's
kernel reaches 58 %) and the Ornith expert GEMM (39 %).** Not measured: Bolt's per-family split after the attention rewrite.

### 1.4 Levers

| Lever | Gain at 150K | Quality | Status / prior art |
|---|---|---|---|
| **8-bit prefill** (#100) | Bolt +9.5 % cold, +10.2 % warm at 16K with `TONA_PREFILL_FP8=1` [read: bolt-opt2 P2]; Ornith +2.7 % at 16K; int8 route estimated 6-11 % more, new kernel per quant type, and slower in the first micro test (0.61-0.97x) [read: 2026-11-20-ornith-int8-prefill] | Bolt FP8: mean KL +0.0023 on 64 positions, top-1 equal; one text only | Exists, off by default. Needs the Rule-3 check on a long document. |
| **Kernel fusion, dense GEMM tiling** | Bolt 10-18 %, Ornith 6-8 % (levers table in `2026-11-20-ornith-prefill.md`) | bit-exact | Not built; the Bolt dense GEMM is the biggest gap |
| **Sparse prefill attention** (FlexPrefill arXiv 2502.20766 ICLR 2025 [snippet]; XAttention antidiagonal scoring [snippet]; SpargeAttn [snippet]; MInference [snippet]; FlashPrefill 2603.06199: up to 27.78x at 256K, 1.71x at 4K, no slowdown at short length [abstract]; BFLA 2605.12193: up to 4x TTFT, "matches or outperforms dense" on LongBench v2, RULER, InfiniteBench on Qwen3.6/3.8 [abstract]; TriangleMix, ACL Findings 2026: 1.9-3.4x attention kernel, dense in some layers [snippet]) | Attention only: Bolt 150K 31 s of 120 s, at 4x saves about 23 s (-19 %); Ornith 39 s of 75 s, saves about 29 s (-39 %) [calc] | Training-free, lossy. All papers test on attention or Qwen models; none on Mamba-2 or DeltaNet hybrids with 8-10 attention layers. We have 8-10 layers, so per-layer error cannot hide in 60 others. | Not built. First read the BFLA and FlashPrefill kernels for the RDNA4 WMMA tile (our kernel is a 16-row tile per wave). |
| **Token skipping** (GemFilter 2409.17422, early-layer attention picks tokens, "1000x input reduction", LongBench near SnapKV [snippet]; Speculative Prefill 2502.02789 ICML 2025, small model scores tokens, 7.66x TTFT on 405B [abstract in `research/papers.md`]; cross-family variant 2603.02631 ICLR 2026, up to about 18x TTFT, LongBench and RULER [snippet]; SPTS 2601.13155 [snippet]) | Keep 25 %: Bolt about 30-35 s | Changes the prompt, depends on the question, so the state is not reusable for a different question; tables and code are exact-match text. Our own screening already marks it "inexact for code". | Only as a preview lane (section 2.3), never as the cached state |
| **Layer-wise / chunk-pipelined, CPU+GPU overlap** | Layered prefill is bit-equal and done for Ornith from 640 tokens; Bolt stays chunk by chunk because 122+ free slots are needed [read]. The 12.9 GB of PCIe copies are a 2K problem (45 % idle), not a 150K one (2.6-3.8 % idle) | none | At 150K nothing is left here. The CPU does not help prefill: its expert path peaks at 44-69 GB/s memory-bound [read: ornith-o1-o2-cpu], no FLOPs to spare against 93 TFLOPS. |

**The ceiling is 2.3x (Bolt) at the same numbers; we are at 120 s; the next steps are the dense GEMM, FP8 behind a long-document
quality check, then sparse attention. Together: Bolt 120 s -> about 80-85 s, Ornith 75 s -> about 40 s [estimate].** No lever
brings 150K under 30 s without dropping tokens.

## 2. Ingestion pipeline

### 2.1 Document first, question last (read + calc)

Our cache keys on the exact token prefix. A question placed before the document makes every different question a different
prefix: a full re-prefill per question. So: `[system][document][question]`, with the document identical byte for byte
(same extraction, same chunk markers, same tokenization) in every request. The existing checkpoint "start of the last message
after >= 4,096 computed tokens" then holds the document state [read: `research/35` section 1]. This is the order that
LongBench-v2/HELMET evaluations also use; "question first" helps the model read selectively but not our cache, and a 150K
document with a question first is only attractive in the token-skipping lane.

### 2.2 Ingest on upload (the largest user-visible gain)

- **What exists:** `max_tokens: 0` stores the prompt checkpoints on the SSD at the lowest priority [read: how-it-works,
  "Warm-up"]. Prefill slices of 4,096 tokens next to a running conversation exist.
- **What is missing:** a document object with an id, progress, pin, priority. The server today only sees prompts.
- **Streaming pages into the prefill:** a prefix state is built left to right, so pages can enter as the parser finishes
  them (parse 200 PDF pages takes seconds, not minutes [estimate, no measurement]); the gain is the parse time only, the
  prefill rate is the limit. Bolt's Mamba-2 scan is chunked on an absolute 64-token grid, so a prefill in pieces gives equal
  bits [read: bolt-opt1]; a boundary every 2,048 tokens is safe.
- **Time budget:** Bolt 120 s at 150K, so the user must wait or use the retrieval lane. A user types the first question after
  10-60 s [estimate]; the remaining wait is 60-110 s. The state of the art in cloud APIs is the same pattern: Anthropic
  documents `max_tokens: 0` pre-warming [read: `research/35`].
- **Expected size of the stored state at 150K** [calc]: Bolt 40 Mamba-2 layers x 128 heads x 64 x 128 f32 = 160 MiB plus
  8 attention layers x 2 KV heads x 128 x 2 x about 1.1 B/value = about 4.6 KB per token = 0.69 GB, total about 0.85 GB. Ornith
  KV 0.75 GB at 64K [read: modeldb record], so about 1.7 GB at 150K plus DeltaNet state. SSD read at 2.65 GB/s: 0.3-0.7 s. The RAM
  budget (12 GB prompt cache, "at least 8 GB free") holds 7 Bolt documents of 150K, or 4 Ornith ones.

### 2.3 Fast lane while the ingestion runs

Question known, document not yet ingested (or ingest still running), user waits:

1. Parse into structure (headings, tables as units, code blocks whole). Build a BM25 index and an outline: seconds [estimate].
   A dense index with bge-m3 (in `data/modeldb/`) costs about 170 TFLOP for 150K tokens, 6+ s on the GPU, which collides with the
   ingestion; BM25 + headings first, dense optional [calc].
2. Select the top chapters whole (not 512-token chunks) up to 15-30K tokens, in original document order. DOS RAG (Laitenberger,
   Manning, Liu, v2 Jan 2026): retrieve-then-read with passages kept in document order matches multi-stage pipelines and wins
   under token budgets; the full document still wins when it fits [snippet via search].
3. Prefill 15-30K: Bolt 10-20 s, Ornith 4-8 s; answer. Then the full-document answer replaces or confirms it when ready.

**RAG against long context:** Loong (2406.17419): adding RAG did not help a strong long-context model; it only filtered
evidence that would be truncated. LaRA: at 32K long context averages 2.4 % above RAG, RAG's advantage grows with length
[snippets]. Reading: full context for cross-chapter questions (compare, count, "which clauses conflict"), retrieval for
lookup; Tona can have both because the full state is a background product.

## 3. Reuse across documents (position-independent caching)

| Method | What | Applies to us? |
|---|---|---|
| CacheBlend (Yao et al.) | recompute about 15 % of tokens, chosen by KV deviation, fuses precomputed KV | Attention-only [snippet] |
| EPIC 2410.15332 | static recompute of the first tokens of each chunk (attention sink); up to 3x TTFT over CacheBlend, loss within 7 % [snippet] | Attention-only |
| Block-Attention (ICLR) | trained: block-local attention, KV reusable | Needs a fine-tune; none for our models [snippet] |
| TurboRAG (EMNLP 2025) | per-passage KV, RoPE re-ordering, independent-attention mask; TTFT up to 9.4x on LongBench multi-doc [snippet] | Attention-only, needs RoPE re-rotation |
| Comb 2602.01519 | trained encoder for native PIC, TTFT -51 to -94 %, comparable accuracy [abstract], DeepSeek-V2-Lite | Needs training; hybrids not addressed |
| 2026 successors (SemPIC 2607.28069, LazyAttention 2606.04302, KV Packet, C²KV, ProphetKV, QCFuse) | named in a SemPIC search listing [snippet] | Not read |

**What this means for the hybrids.**

- **Attention layers.** Bolt's attention has no RoPE, so cached K/V can be concatenated without re-rotation; Ornith's 10 attention
  layers use RoPE (rotation is cheap and exact, `research/32` discusses re-rotation). The problem is not position but context:
  layer l's K/V of document B depend on the hidden state, and the hidden state of B depends on A through every Mamba/DeltaNet
  layer below. Concatenating independent KV is therefore an approximation in every layer, not only the attention ones.
- **Recurrent state.** LinearKV (2608.11231, abstract read): one cached state as the initial state is enough; composing all
  local states into the exact prefix state is "unnecessary and sometimes harmful". On Mamba-2 exact composition recovers 46.6 %
  of full quality, a single cached block initializer 86.8 %; on GDN both reach up to 92 %; TTFT 0.46x of full prefill;
  LongBench QA and RULER at 8K-32K only, small models. Tail-Replay (2608.30310, in `research/10`): rebuild the DeltaNet state
  from a 5-10 % suffix, 92.8-99.9 % quality, 9-14x TTFT at 32K.
- **Verdict:** there is no exact method. Reuse that is exact: **prefix chain**. Documents enter in a canonical order (upload
  order), state(A), state(A+B) computed on top of A, so asking about A+B costs only B's prefill. Asking about B alone, or about
  A+C when B sits between, costs a prefill of what follows the first mismatch. Marconi-style checkpoint placement (arXiv
  2411.19379, `research/10`) fits: a checkpoint at every document boundary, evicted by recompute cost per byte.
- **Lossy options, later and only with a quality test:** per-document state with a short recompute window on the first tokens
  of the next document (EPIC idea on the attention layers) plus LinearKV's single-state initializer. Gain: a second 100K
  document in about 0.46x of 75 s instead of 75 s; not worth the quality risk before the single-document path is fast.

## 4. Decode at 100K-1M

### 4.1 Measured and expected (read / calc)

| | 2K | 16K | 64K | 128K | 150K [estimate] |
|---|---:|---:|---:|---:|---:|
| Bolt **decode**, tok/s (1.00 tok/pass, 24.9 ms pass at 2K) | 40.1 | 38.6 | 36.3 | not measured | about 32 (30-35) |
| Ornith **decode**, tok/s (2.1-2.4 tok/pass, 20.8 ms pass at 2K) | 114.3 | 95.5 | 64.7 | 47.5 | about 43 |

Bolt: +2.6 ms pass time per 64K (mixture of KV read and a lower expert hit rate, 83-85 % against 88 % [read: bolt-opt2]). Linear
to 150K: +6 ms, 31 ms, 32 tok/s. The KV is 4.6 KB per token, so 150K is 0.69 GB, 2.2 ms at 315 GB/s: **a pass at 150K could
reach about 27 ms (37 tok/s) at the bandwidth bound; today's margin is about 5 ms or 15 %** [calc]. Sparse decode therefore
buys Bolt at most 7 % of a pass; a hybrid with 8 attention layers is the advantage here, KV is not the problem.

Ornith: 128K pass 45.7 ms against 20.8 ms at 2K, +25 ms; the 1.4 GB KV is 4.4 ms at 315 GB/s. **The attention decode is about
5x above its bandwidth bound at 128K; at the bound a pass is about 25 ms, 86 tok/s against 47.5** [calc, same 2.17 tokens per
pass]. Mostly latency of the kernel (as research/15 found for the QSA kernel: 19 µs per call is latency-bound) rather than
bytes. The next step is the GQA-shared WMMA decode kernel of `research/15` section 4, not sparsity.

### 4.2 Sparse decode and KV quantisation (prior art)

- Quest (page-level query-aware selection, up to 7.03x attention latency, 2.23x end to end, no loss claimed [snippet]),
  RetrievalAttention (ANN search over the KV, 1-3 % of the data touched, 128K on a 24 GB card [snippet]), AB-Sparse 2605.12110
  (adaptive block size, +2.5 LongBench points over Quest at 64K-256K [snippet]).
- **Closest to our models:** 2611.06133, "Accelerating Long-Context Decoding in Large-Scale Hybrid LLMs Without Retraining"
  [abstract]: sliding window + pinned prefix + budgeted retrieved tokens per layer, searched per layer; six hybrid models of three
  families (4B-397B, Qwen3.5 and Ornith-1.0 among them); decode 1.16-1.26x at 64K and 2.06-2.23x at 256K; "accuracy preserved on
  21 long-context datasets". Matches the arithmetic above: the gain appears when KV dominates the pass (Ornith at 256K), not at
  Bolt's 150K.
- CVSA 2611.10634 (softmax-coverage check, within 1.13 LongBench points, 6.21x decode step at 128K [abstract in
  `research/papers.md`]). The int8 KV already halves the bytes against f16; fp8/4-bit KV (UltraQuant, KVarN in `research/papers.md`)
  would matter only for the Ornith RAM-resident cells above 128,000 per layer.
- **Decode must not slow down:** during the ingestion of another document, prefill runs in 4,096-token slices next to decode
  [read]; one decode pass takes 25-45 ms, a slice of 4,096 tokens at 1,500 tok/s takes 2.7 s on Bolt. That slice size is the
  stall a chat user sees (the slice runs between passes; the plan from `research/measurements/2026-10-26-prefill-slices`
  is the reference). A smaller slice (1,024 tokens, 0.7 s) while a decode is active is a measurement to take first.

### 4.3 1M

Coder is tested to 1M (decode 56.5, prefill 1,073 tok/s, retrieval of the latest of several revisions 39 % at 1M [read]).
Bolt and Ornith: 262,144 native, Bolt `context_max` 262,144, Ornith 1M with YaRN [read: modeldb]. A 1M document is out of scope for
Bolt; for Ornith it needs YaRN (`research/32`), 16-23 min prefill [estimate from there], and no quality number exists.

## 5. Quality

### 5.1 What exists

- **Benchmarks:** LongBench v2 (2412.15204, in `research/papers.md`), HELMET 2410.02694, RULER, NoLiMa 2502.05167, Loong 2406.17419
  (multi-doc), LongBench-Cite (LongCite 2409.02897) for citations, DocFinQA (financial filings), NoCha (books); 2026:
  SagaScale 2601.09723 (full-length novels) [snippet]. We have `bench/needle` (needle, retrieval of revisions) and
  `bench/`-corpus, not a document-QA set with tables and code.
- **Hybrids past 64K:**
  - Nemotron-H-47B-Reasoning: RULER 84 % at 128K against 46 % for Llama-Nemotron [snippet, NVIDIA blog].
  - Nemotron 3 Super 120B-A12B base: RULER 88.26 at 128K, 71.00 at 1M; Nemotron 3 Ultra 550B: 92.49 / 86.22 / 84.54 / 76.83 at
    128K / 256K / 512K / 1M [snippets of the reports, tables extracted badly: check against the PDFs].
  - Qwen3-Next with YaRN: RULER 98.5 at 4K, 93.5 at 256K, 80.3 at 1M [read: papers.md].
  - **Bolt itself: no RULER or long-document number found** (vendor page, listings and the model card page say 256K only; NVIDIA's
    page names no long-context benchmark). Ornith 1.5: same, vendor numbers are coding.
  - Mamba-2-Hybrid (2406.07887): strong at retrieval, tracking and aggregation, but three multi-document QA tasks were hard
    [snippet]; a 1.5B TransMamba hybrid scores 38.8 on LongBench v2 against 31.6 for the transformer [snippet, small model].
- **Cross-chapter reasoning** is what an SAP admin guide or a contract bundle asks. Needle benchmarks (RULER) overestimate it.
  Our own Coder result is the warning: retrieval of the latest of several revisions of a fact is 51 % at 64K and 39 % at 1M [read].

### 5.2 Full context, retrieval, or both

- **Default (ranked):** (1) full document in context when it fits and the first question is not urgent, (2) retrieve whole chapters
  first for the immediate answer (section 2.3), then the full-context answer as the final one, (3) for a document bundle above the
  context (Bolt > 250K): per-document summary tree + retrieval of whole sections, each answer cites section ids.
- DOS-RAG (document order kept) and "summary-based retrieval comparable to long context, chunk retrieval lags" (Li et al. 2025)
  [snippets] support whole-chapter units over 512-token chunks.

### 5.3 Citations with positions

LongCite (2409.02897, ACL Findings 2025): sentence-level citations beat chunk-level, because chunk cuts leave incomplete sentences;
trained 8B/9B models cite in one pass [snippet]. 2604.01432 argues finer is not always better [snippet]. For Tona no training is
needed: number every paragraph, table row and code block in the prompt (`[p12.3]`), ask for ids in the answer, check ids against
the document and map them to page and character offsets on the host (the host knows the parse). Cost: about 3-5 % more tokens
for the markers [estimate]; verification is a string lookup, so a citation that does not exist is detectable and can be
flagged. Quality of the model's own citing on Bolt/Ornith: not measured.

## 6. Model choice per hardware class

| | Bolt 74B-A9B (24 GB file, IQ2_XXS + NVFP4) | Ornith 1.5-35B-A3B (21.7 GB, Q4_K_M) | Coder IQ1_M (58 GB) |
|---|---|---|---|
| Context, native / max | 262,144 / 262,144 [read: modeldb] | 262,144 / 1M (YaRN) | 262,144 / 1M, tested to 1M |
| **Prefill** at 150K [estimate] | about 120 s | about 75 s | about 80-90 s (1,855 tok/s at 130K [read]) |
| **Decode** at 150K [estimate] | about 32 | about 43 (MTP) | about 64 (MTP, 130K [read]) |
| Attention share of 150K prefill | 25 % | 57 % | QSA (sparse, 12 layers) |
| State at 150K | about 0.85 GB | about 1.7 GB + DeltaNet | 1,763 MB at 100K [read: research/35] |
| Long-doc quality | unknown past 64K | unknown | RULER vendor 93.0 at 512K-1M (QSA) [read: papers.md]; own needle weak on revisions |
| Notes | Mamba-2 state small; knowledge model in the offer | faster, thinks about code | best coding; knowledge/Text weaker |

Reading: for the document task Bolt is the model with the cheapest long state and the best documented hybrid family, Ornith is
1.6x faster at prefill and better where attention is fed through sparse prefill. **The decision between them is a quality
measurement, not an engineering one: run both on the same 30-50 document questions at 32K / 100K / 150K (§7 step 1).** The offer
rule "one recommendation plus one alternative per hardware class" applies; the 12 and 24-32 GB classes keep their own long-context
limits (VRAM for KV in the hot head: 128,000 cells per attention layer at about 13.5 % of free VRAM [read]); PC 12 GB and smaller:
the small Ornith with the same limits, quality unproven; Mac: concepts in `docs/hardware/`, rates as estimates.

## 7. What to build, ranked by user-visible gain

Time to first answer (TTFA) and follow-up latency for 150K tokens on Bolt (Ornith in brackets), each step on top of the previous.
All values are estimates until measured; today's row is the first-question cost of the prefill [calc] and the follow-up of a hit
[estimate, from 100-330 ms stash fetch and the question's prefill].

| # | Lever | TTFA of the first question | Follow-up | Quality risk |
|---|---|---|---|---|
| 0 | Today (prompt with document and question) | 120 s (75 s) | 0.5-1 s if the checkpoint is in RAM or SSD, else 120 s | none |
| 1 | **Document object: ingest on upload, document first, persisted checkpoint, pin** | 120 s minus the user's delay (about 60-100 s typical; 0.5 s if the user waits) | 0.5-1 s, also after a restart (SSD read 0.3-0.7 s) | none |
| 2 | **Retrieval lane** (outline + BM25, whole chapters 15-30K, prefill 10-20 s) while lever 1 runs | **8-20 s** (4-9 s) | 8-20 s until the ingestion is done, then 0.5-1 s | lower on cross-chapter questions; mark the answer "preview" |
| 3 | **Compute: dense GEMM tile, fusion, FP8 behind a quality gate** | full ingest 85-95 s (55-65 s); preview lane 7-15 s | unchanged | FP8 only: KL +0.0023, to be measured on documents |
| 4 | **Sparse prefill attention (BFLA / FlashPrefill type)** | full ingest 70-80 s (35-45 s) | unchanged | training-free, unmeasured on hybrids with 8-10 attention layers |
| 5 | **Document set as a prefix chain** (checkpoint per document boundary) | second document: its own prefill only (50 s for 100K on Bolt) | 0.5-1 s | none (exact) |
| 6 | Token skipping preview lane (keep 25 %), position-independent blocks with recompute | 30-35 s (not cached) | not reusable | high for tables and code; later, if ever |

**The five levers for 150K, in the order a user feels them:**

1. **Ingest on upload plus persisted checkpoint.** TTFA down by the time the user needs to form the question, every follow-up 0.5-1 s.
2. **Retrieval lane.** The only way to answer in seconds; TTFA 8-20 s Bolt, 4-9 s Ornith.
3. **Prefill compute** (dense GEMM, fusion, FP8). Full ingest 120 s -> 85-95 s on Bolt.
4. **Sparse prefill attention.** Full ingest -> 70-80 s on Bolt, 35-45 s on Ornith; the larger gain is on Ornith.
5. **Prefix chain for several documents.** Exact; the second document costs only its own prefill.

### 7.1 Measure first (planning for the measurement files, none run here)

All on the PC for reference speed (rule: **prefill**/**decode** named, 3+ rounds, quiet check, plan first):

1. **Bolt and Ornith prefill at 100K and 150K, and Bolt decode at 128K/150K** (one `tona-bolt-bench`-style run each; confirms or
   corrects section 1.2 and 4.1). Expectation: Bolt 1,250 +- 15 % tok/s, Ornith 2,000 +- 15 %. Decision: if Bolt falls under 1,000 tok/s
   at 150K, the sparse attention moves from rank 4 to rank 3.
2. **Long-document quality set** (30-50 questions over 2-3 real documents with tables and code at 32K / 100K / 150K; run on the VM
   for quality, not on the PC, per the "PC or VM" rule): Bolt against Ornith, full context against retrieval lane. Decision: model
   choice (section 6) and the retrieval lane's chapter budget.
3. **FP8 prefill Rule-3 check on a long document** (delta-NLL on 30+ tokens, top-1): decides lever 3.
4. **Prefill slice size next to a running decode** (1,024 against 4,096 tokens, decode pass time during a slice): decides how
   ingestion and chat coexist.
5. **BFLA / FlashPrefill on Bolt's 8 attention layers** (kernel microbench first, then quality at 64K): decides lever 4.

### 7.2 Tona API (next to the OpenAI and Anthropic ones; names are a proposal)

| Call | Purpose |
|---|---|
| `POST /v1/tona/documents` (body or upload; options `model`, `priority`, `pin`) -> `{id, tokens, status}` | parse and register, start the background ingestion at the lowest priority |
| `GET /v1/tona/documents/{id}` -> `{status: parsing / ingesting / ready, ingested_tokens, total_tokens, eta_s, state_bytes, stored: ram / ssd}` | progress for the progress bar |
| `POST /v1/tona/documents/{id}/pin` and `/unpin` | keep warm (RAM stash first, SSD second), never evicted by the LRU |
| `POST /v1/tona/documents/{id}/ask` `{question, mode: auto / full / preview, citations: true}` | `auto` answers from the retrieval lane while `ingesting`, from the full state when `ready`; the answer carries `mode` so the UI can say "preview" |
| response `citations: [{id, page, start, end, quote}]` | ids checked on the host against the parsed document |
| `GET /v1/tona/documents/{id}/outline` | headings and tables for the UI, built by the parse |
| `DELETE /v1/tona/documents/{id}` | drops state and files |

The state is keyed by the document's token fingerprint (exists: fingerprint + token hash [read]); two users with the same document
share it, as with every checkpoint today (isolation by token equality only). That is a privacy question for a shared machine
and belongs to the issue's design, not to this note.

## 8. Open and unverified

- Bolt past 64K prefill, decode at 128K/150K: never measured (section 1.2, 4.1 are extrapolations).
- Bolt's active parameter FLOPs (18 GFLOP/token) from the model name, not from the tensor list.
- All sparse-prefill and token-skipping papers: abstracts or snippets, on attention models, authors' hardware.
- Bolt's long-context quality: no vendor number; the Nemotron 3.5 report covers Super and Lightning, not Bolt (section 9). Our own
  measurement: `research/measurements/2026-11-29-docqa-bolt-ornith.md` (section 10).
- DocFinQA, NoCha, HELMET results for hybrids: not found; benchmark names only.
- RAG-versus-long-context results are for other models.

## 9. Long-context numbers of the Nemotron 3.5 report (arXiv 2610.38095) [read]

Source: the PDF of "Nemotron 3.5 Super and Lightning" (NVIDIA, 2026-10-28), tables 10, 18, 19, 22, 23, 35 and the long-context
paragraphs, read from the extracted text. The report covers **Super (120B-A12B) and Lightning (30B-A3B); Bolt does not occur in it**
(the word is absent). Whether Bolt (74B-A9B) shares the recipe is unknown here, so these numbers show what the family reaches, not what
Bolt reaches. Authors' numbers, their hardware and harness.

| Benchmark (Table 10, instruct/reasoning checkpoint) | N3.5 Super 120B-A12B | N3 Ultra 550B-A55B | Qwen3.5 122B-A10B | Qwen3.8 Flash-Next | DS-V4 Flash | Inkling Small | GLM-5.3 Flash |
|---|---:|---:|---:|---:|---:|---:|---:|
| AA-LCR (100 questions, about 100K tokens of documents, 16 repeats) | 68.63 | 75.19 | 75.13 | 78.38 | 79.69 | 77.31 | 79.50 |
| GraphWalks, up to 1M (950 prompts, F1) | 89.71 | 63.28 | 86.12 | 76.15 | 65.38 | 55.74 | 88.41 |
| MMLongBench-Doc (images, 100 pages) | 62.82 | n/a | 63.74 | 67.93 | n/a | 49.06 | 65.83 |

| Other long-context statements of the report | Value |
|---|---|
| RULER-1M of Super after the 1M continued pretraining, after 256K mid-training, after a 9B-token recovery stage (section 2.4) | 79.9, 33.5, 81.0 |
| Table 22: Lightning BF16 against NVFP4 (W4A16): AA-LCR, RULER-v1 (1M) | 52.38 / 50.00; 91.52 / 90.83 |
| Table 23: Super BF16 against released NVFP4: AA-LCR, GraphWalks, MMLongBench-Doc | 68.62 / 67.69; 89.71 / 90.34; 62.82 / 62.82 |
| Table 19: accuracy change of Super against the BF16 reference with FP8 KV cache and W4A4 experts, q/k/v in BF16 / MXFP8 / FP8: GraphWalks, MMLongBench-Doc, AA-LCR, MRCR-128k (pp) | -0.52 / +0.15 / -0.83; -0.76 / -0.90 / -0.34; +1.12 / -0.12 / +1.56; **-2.81 / -2.65 / -3.63** |
| Table 35/36 (BF16 reference, MRCR-128k, model not named in the captions): accuracy by served context 0-8K, 8-32K, 32-64K, 64-131K | 0.768, 0.552, 0.559, 0.596 |
| Table 36: MRCR-128k BF16 by number of near-identical candidates 2, 4, 8 | 0.800, 0.637, 0.378 |

Readings [calc]: (1) The family keeps retrieval-style long-context scores after quantisation (recovery 95-101 % for AA-LCR,
GraphWalks, RULER), but **multi-needle disambiguation (MRCR-128k) loses 2.7-3.6 points at FP8 KV cache** and collapses from 0.80 to
0.38 with the number of lookalike candidates; the report ties that to FP8 attention-score resolution. Our questions contain no
lookalike candidates except the revision questions in `bench/needle --hard`, so a clean docqa result does not clear this risk.
(2) The mid-training drop of RULER-1M from 79.9 to 33.5 is a reminder that long-context quality of this family is fragile to
training steps; a quantised 74B derivative (Bolt: IQ2_XXS experts) needs its own measurement. (3) Super's AA-LCR of 68.6 is below
five of six open competitors (75-80); the family's strength is GraphWalks, not document reasoning. (4) No number past 128K for
document QA exists in the report; AA-LCR averages 108K tokens.

## 10. Own measurement: document QA set, Bolt and Ornith (2026-11-29) [read]

`bench/docqa/` (40 questions, 5 public documents of 67K-175K tokens with tables and code, LLM-free scorer) and
`research/measurements/2026-11-29-docqa-bolt-ornith.md`. CUDA build on a cloud RTX 5060 Ti, greedy, thinking off, one pass per cell.

| Correct of 40 | Full document | Retrieval lane (outline + BM25, 20K-29K tokens) |
|---|---:|---:|
| Ornith 1.5 35B-A3B | 38 | 38 |
| Bolt 74B-A9B | 38 | 39 |

- The set does not separate the models (an interval of 38 of 40 spans 83-99 %). The kinds of failure differ: **Bolt names a plausible value for 1-2 of 5
  questions the document cannot answer; Ornith never did (0 of 10). Ornith misses 2 of 7 cross-section questions (identically in both lanes), Bolt none.**
- The retrieval lane loses nothing here and answers from a cold start in 16 s (Ornith) or 25 s (Bolt) instead of 51-209 s for the first full-context answer; BM25
  finds the gold section for 35 of 35 questions, so a retrieval miss is not measured.
- Cold **prefill** on this VM: Ornith 991-1,341 tok/s, Bolt 865-1,071 tok/s (Bolt about 0.75-0.8x of Ornith, against 0.6x in section 1.2). A follow-up question
  from the cached checkpoint takes 4-7 s.
- Open: lookalike candidates (the report's weak spot, section 9), questions over three or more passages, documents above 175K, a retrieval miss.

> Note (#1637): `bench/needle` was changed after this was measured (neutral wording, one independent request per question, larger token limits, outcomes counted apart). Needle hit rates in this file are not comparable with runs of the changed test; the numbers above are unchanged.
