# Expert cache and prefetch for the CUDA offload engines (RTX 4090 VM), 2026-11-30

Change type: technique. Goal: fewer or hidden PCIe copies per pass (Bolt 310 MB, Ornith 107 MB per timeline unit, `2026-11-30-cuda-ornith-bolt-profile-4090.md`), placement only, so bit-identical text.

## Prior art

Own record first (`research/papers.md`, `research/measurements/`):
- Own measurement, HIP reference, Coder: the router of layer l+1 applied to the input of layer l predicts the next layer's experts (top-10 truth: 65 % with 10 candidates, 80 % with 16, 88 % with 24, 92 % with 32; 85.5 % of the misses of the union were in the top 24); preloading during the pass: decode +8 % (`2026-10-24-expert-prediction.md`, status: kept in the HIP engine, `TONA_PREFETCH`).
- Own simulation: eviction is near the limit, "more hits only come from more slots" (soft eviction, LRFU, gap to Belady, `2026-10-25-cache-policy.md`); admission (CRF, ClassLRU) below the +1 point rule (`2026-11-02-cache-admission-sim.md`, status: rejected); co-activation predictors across layers weak (`2026-11-15-expert-coactivation.md`, vertical l to l+d about 10 % over the base).
- [In-depth Analysis on Caching and Pre-fetching in MoE Offloading, arXiv 2511.05814](https://arxiv.org/abs/2511.05814), status: read (abstract): preloading can hurt when it evicts something useful. Adopted: victims of a prefetch are chosen outside the predicted set and outside the experts used in the last passes; measured as the kept hit rate.
- [SP-MoE, arXiv 2510.10302](https://arxiv.org/abs/2510.10302), status: abstract: the draft pass predicts the experts of the target, prefetch over PCIe runs parallel to the draft phase, 1.07 to 3.5x TPOT. Not adopted first: needs the drafter's routing; Ornith MTP and Bolt dflash would need a second predictor, tested only after the router lookahead.
- [DraftExpert, arXiv 2607.24434](https://arxiv.org/abs/2607.24434), status: abstract: speculation with experts in RAM, prefetch hit rates 86 to 88 %, 1.45x decode. Same family as the above.
- [AcceptMoE, arXiv 2608.02989](https://arxiv.org/abs/2608.02989), status: abstract: limiting the expert set of a verification pass by router demand cuts H2D traffic by 74 to 77 %, but changes the text. Not adopted: not bit-identical.
- [Prefetch-Steered Routing, arXiv 2610.34721](https://arxiv.org/abs/2610.34721), status: abstract: cache-aware routing changes the outputs. Not adopted (text must not change).
- [DALI, arXiv 2602.03495](https://arxiv.org/abs/2602.03495), status: abstract: CPU/GPU assignment by equal completion time plus residual prefetch; same idea as our split model and as the lookahead.
- llama.cpp PR [#29887](https://github.com/ggml-org/llama.cpp/pull/29887) (GPU expert cache, merged 2026-10-07) and [#31497](https://github.com/ggml-org/llama.cpp/pull/31497) (do not apply the MoE cache to the draft model), status: merged and open: the draft pass must not fill the cache of the target.

Search: tools/papers/scan.py topics v1; topics: moe-offload; terms: "MoE offload", "expert cache", "expert offloading"; window: 2025-11-30..2026-11-29 (12 months); sources: arXiv (290 hits, 4 not yet in `research/papers.md`, none about expert caches: Remoe serverless, GPU-NDP scheduling), GitHub PRs and issues, research/papers.md.
Seen only as abstracts; no full text read in this session.

## Step 2: what the traces say (this host, passive default)

Method: `TONA_ROUTE_TRACE=file` (new, `route_trace.h`): per layer of every pass, every routed expert with its cache state at the start of the plan (h hit, m miss). Server decode, code task, 3 requests of 256 tokens, MTP (Ornith) and dflash (Bolt); `TONA_VRAM_GB=14`; the first 20 % of the passes are warm-up and not counted; reader `rta.py` (unions per layer and pass). One trace per model (about 260 and 160 passes), so the numbers are indications.

| | Ornith MTP | Bolt dflash |
|---|---|---|
| MoE layers, slots per layer (of 256 / 512 experts) | 40, 148 | 40, 122 |
| distinct experts per layer and pass | 19.9 | 35.8 |
| hit rate over the unions | 88.6 % | 81.4 % |
| misses per layer and pass | 2.27 | 6.66 |
| hit rate by layer, min / median / max | 71.6 (layer 0) / 90.4 / 96.0 | 63.5 (layer 0) / 83.2 / 98.9 |
| misses with a reuse distance above 32 passes | 59.7 % | 24.0 % |
| misses not used again within 20 passes | 32.0 % | 21.3 % |
| experts of this pass also used in the previous pass of the layer | 38.7 % | 41.7 % |
| layer-passes without a miss | 23 % | 11 % |

Reading: the copy volume is bound by capacity: more than half of the Ornith misses come back after more than 32 passes (a cache of 148 slots cannot hold them), a third of the copied experts are not used again within 20 passes. A better eviction or admission policy has little to win (same finding as the HIP simulation); the previous pass predicts less than 42 % of the next, so a temporal predictor is weak. What can still be removed is the idle time behind the copies (36 % and 32 to 39 % of the timeline), not the bytes: prefetch hides the copy, it does not reduce it. Prediction quality of the router lookahead for Ornith and Bolt is not measured yet (needs the lookahead kernel); the Coder number above is from the HIP engine.
