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

## Router lookahead: how well it predicts (Ornith, Bolt)

Method: `TONA_CUDA_LOOKAHEAD=1 TONA_LA_STATS=1` (`lookahead.h`): the router of the next MoE layer on the input of this one, the top 24 experts per token, scored against the experts that the next layer routes (unions over the tokens of a pass, one request series, 8000 layer plans for Ornith, 4000 for Bolt).

| Candidates per token | Ornith recall of all experts | Ornith recall of the misses | Ornith not resident / used | Bolt recall | Bolt of the misses | Bolt not resident / used |
|---|---|---|---|---|---|---|
| top 8 | 74.8 % | 65.6 % | 3.1 / 1.8 | 69.5 % | 61.7 % | 6.6 / 4.1 |
| top 16 | 90.9 % | 86.6 % | 8.2 / 2.3 | 88.2 % | 83.6 % | 15.8 / 5.5 |
| top 24 | 95.2 % | 92.8 % | 14.1 / 2.5 | 93.7 % | 91.0 % | 25.3 / 6.0 |

The Mamba blocks between the MoE blocks of Bolt do not spoil it. Precision of the narrow top is 58 to 62 %: a copy that is wasted costs PCIe time and a victim slot, which is why the best count is small.

## Prefetch (built): copy the predicted experts into the next layer before it starts

`prefetch_next`: after the plan of layer l, the experts of the top candidates of layer l + 1 (rank by rank over the tokens, at most N, only those not resident) go into victim slots of its cache on the copy stream (victims outside the top 24 of the prediction), the layer's fill event is recorded after them, so its hit kernels wait for them. Only placement changes; every server run has one SHA per model; `tona-check --widths 42 --ref 4` on Ornith: 20 rows, 0 not bit-identical.

Ornith MTP, passive wait policy, 3 interleaved rounds, tok/s (mean of n = 6): off 211.9 | 1 copy 224.8 | 2 copies from the top 8: **230.4 to 230.8 (+8.9 %)** | 3: 226.2 | 4: 222.3 | 6: 217.9 | 2 from the top 4: 222.8, top 3: 216.1, top 2: 214.2 | 8 from the top 16: 149.5 (-23 %).
Bolt dflash: off 172.1 | 2: 180.7 | **4: 191.9 (+11.5 %)** | 6: 190.3 | 8: 186.1 | 6 from the top 16: 185.0 | 10 from the top 16: 160.8.
Defaults: 2 for the Ornith engine, 4 for Bolt (`kPrefetchOrnith`, `kPrefetchBolt`).

Final measurement with the defaults, n = 9 warm requests per cell, 3 interleaved rounds, one SHA per model (`TONA_CUDA_PREFETCH=0` is off, `GOMP_SPINCOUNT=100000` the spin arm):

| | passive, prefetch off | passive, prefetch on | spin, prefetch off | spin, prefetch on |
|---|---|---|---|---|
| Ornith MTP | 209.2 (205.9 to 213.0) | **228.2 (+9.1 %)** | **243.8 (+16.5 %)** | 217.3 |
| Bolt dflash | 171.7 (170.5 to 172.8) | **192.0 (+11.8 %)** | 186.7 (160.7 to 194.8) | 185.9 |

With a cheap CPU call (the spin arm) every miss goes to the CPU and the copies of the prefetch only compete for the PCIe link and the victim slots: prefetch plus spin is slower than spin alone on both models. Prefetch is therefore off when the share model sends all misses to the CPU (`prefetch_active()`); the spin arm after that change: Ornith 248 to 252 tok/s, Bolt 189 to 193 (one round). On Bolt the passive prefetch (192) is as fast as spin (187 to 193), on Ornith spin is faster (244 against 228): input for the adaptive spin of #100.

## Coder (q4 engine), same method

Lookahead statistics (4000 layer plans): 34.9 distinct experts per layer and pass, 2.84 misses; top 8 candidates: recall 63.1 %, of the misses 50.4 %, 2.9 candidates not resident of which 1.4 used (the Coder routes 10 experts per token, so the narrow top is less precise than on Ornith and Bolt); top 16: 84.3 % and 76.9 %.
Sweep, MTP server, passive, 3 interleaved rounds (n = 6), one SHA `ee8b0efdbb740a89`: off 196.7 | 1 copy 198.3 | 2: 202.6 | **3: 204.4 (+3.9 %)** | 4: 202.3. `tona-check --widths 42 --ref 4` with prefetch 2: 20 rows, 0 not bit-identical. Default 3 (`kPrefetchCoder`).
Final check of the defaults (2 rounds, n = 4): prefetch off 194.4 | on 204.5 (+5.2 %) | spin (prefetch switches itself off) 214.7 (+10.4 %), same SHA.

Summary of the three engines, passive wait policy, defaults on: Ornith +9.1 %, Bolt +11.8 %, Coder +3.9 to +5.2 %; with spin the Coder (+10 %) and Ornith (+17 %) gain more from the CPU than from the prefetch, Bolt equal (spin 187 to 193, prefetch 192).

## Coder predictor: can the hit share of the prefetch rise? (trace study, no code built)

Plan: the prefetch of the Coder covers 32 to 38 % of the misses with 3 copies. Question: does a better candidate list raise this clearly (the build threshold: +10 points of covered misses at equal copies)? Method: one Coder MTP decode (256 tokens, SHA `ee8b0efdbb740a89`), prefetch off (`TONA_CUDA_PREFETCH=0`, otherwise the prefetch hides the misses it covers), `TONA_CUDA_LOOKAHEAD=1 TONA_ROUTE_TRACE=<file>`; the trace now also prints the 24 candidates per token of each layer after a `|`. Offline replay of 1457 layer passes (passes before 20 skipped), 2.8 misses per pass.

| Candidate list | Covered misses | Precision (copies used) |
|---|---|---|
| top 8 (union over the tokens) | 44.0 % | |
| top 16 | 71.3 % | |
| top 8 plus experts requested in this layer in the last 3 passes | 45.3 % | |
| 3 copies, rank by rank over the tokens (built) | 37.6 % | 34.5 % |
| 3 copies, by the number of tokens that list the expert in the top 8 | 36.4 % | 33.4 % |
| 3 copies, by the sum of 1 / rank | 35.3 % | 32.4 % |

Verdict: no clear lift, nothing built. The history of the layer adds 1.3 points; the other rankings are 1 to 2 points below the rank-by-rank order. The coverage is limited by the quality of the candidates, not by the order: the top 16 hold 71 % of the misses, but copying 16 experts costs more than it saves (Ornith 8 of 16: -23 %). A two-layer lookahead runs the router of layer l + 2 on the input of layer l; the prediction of l + 1 from l is already the 44 % case, a larger distance only lowers it (prior art: research/measurements/2026-10-24-expert-prediction.md), so it is not built. The drafter idea (SP-MoE) does not carry over: the MTP head of the Coder is one MoE layer with its own experts, its routing says nothing about the 48 target layers. Reopen when a predictor with learned per-layer weights is available (trained on the traces of this file's method).

## Coder: ceiling of any predictor (oracle prefetch)

Plan: how much can a perfect predictor add? Method: one recording run (Coder MTP, `TONA_DETERMINISTIC=1`, prefetch off, `TONA_ROUTE_TRACE`, 3 requests of 256 tokens), then replay runs in which the prefetch copies the experts that layer l + 1 really routes in that pass and layer (looked up in the trace by pass and layer; the share of layer plans whose replayed routes differ from the real ones was counted: 0 of 6000). Copy budget 3, 4 and 6, always the non-resident ones, victims outside the truth set. Placement only, one SHA `ee8b0efdbb740a89` in every arm. Every arm runs with `TONA_DETERMINISTIC=1` (the mode costs speed: off is 174 here against 197 without it), compared inside this block only. 3 interleaved rounds, 2 warm requests per round (n = 6 per arm), server decode tok/s, passive wait policy, machine quiet.

| Arm | tok/s (min to max) | against off | against today's prefetch |
|---|---|---|---|
| prefetch off | 174.3 (171.5 to 177.5) | | |
| today (3 copies, router candidates) | 176.4 (174.6 to 178.1) | +1.2 % | |
| oracle, 3 copies | 192.4 (189.9 to 194.0) | +10.4 % | **+9.1 %** |
| oracle, 4 copies | 191.9 (189.5 to 194.0) | +10.1 % | +8.8 % |
| oracle, 6 copies | 191.4 (189.5 to 193.5) | +9.8 % | +8.5 % |

Verdict: the ceiling is above the 3 % threshold: a perfect predictor adds 9 % on top of today's prefetch in this block, and more than 3 copies do not help (the real misses are 2.8 per layer pass). The gain of today's prefetch is smaller in this mode (+1.2 % against +5.2 % without `TONA_DETERMINISTIC`), so the absolute ceiling in the normal mode is not measured (the routes do not repeat there). Next step: research of learned per-layer predictors and sizing. The oracle code is a diagnostic patch and is not committed.

## Coder: low-rank correction of the stale gate (offline fit, no engine code built)

Plan: the lookahead applies the router of layer l + 1 to the input x_l of layer l (stale gate). Question: does a per-layer low-rank residual on top of it, fitted offline, lift the prefetch by 10 points of avoided misses at equal copies (build threshold)? Data: Coder MTP server, `TONA_CUDA_PREFETCH=0` with a diagnostic dump (not committed): per layer pass x_l (hidden size 2560), the true router logits of layer l and the stale-gate logits of layer l + 1, fp16. 130 requests, 50 % prose continuation and 50 % code explanation from the repository, 200 tokens each at temperature 0.7: 9189 passes, 30682 tokens, 8.9 GB. The first 80 % of the passes are the training data (24 493 tokens), the last 20 % (1838 passes) are held out. Fit per layer: ridge regression of (true logits of l + 1 minus stale logits) on x_l, then the rank-r projection of the fitted values (reduced-rank regression); rank 64 has 0.33 M parameters per layer (0.7 MB in fp16).

Recall of the true top-10 experts of the next layer (union over the tokens of a pass) by the top 8 / top 16 candidates per token, held out, 8 layers (0, 6 ... 42):

| Candidates | top 8 | top 16 |
|---|---|---|
| stale gate (built) | 62.6 % | 83.2 % |
| plus rank 16 | 72.8 % | 93.7 % |
| plus rank 64 | 74.9 % | 95.4 % |
| plus full ridge (rank 256) | 75.5 % | 95.9 % |

The stale gate value agrees with the live statistic (63.1 %). Misses, by replay of the held-out passes through a per-layer LRU of 162 slots (as the engine) with the prefetch of the engine (candidates rank by rank over the tokens, the first N not resident, victims outside the top 24 of the prediction), 46 layers, all fitted at rank 64, the first 300 passes are warm-up:

| Prefetch | misses (against none) | copies | copies used |
|---|---|---|---|
| none | 110 403 | 0 | |
| stale gate, 3 copies (built) | 69 705 (-36.9 %) | 64 304 | 64 % |
| learned, 3 copies | 60 403 (-45.3 %) | 56 949 | 85 % |
| oracle, 3 copies | 35 067 (-68.2 %) | 75 137 | 100 % |
| stale, 4 | 66 184 (-40.1 %) | 69 952 | 64 % |
| learned, 4 | 55 834 (-49.4 %) | 62 330 | 85 % |
| stale, 6 | 62 793 (-43.1 %) | 75 579 | 64 % |
| learned, 6 | 51 303 (-53.5 %) | 67 714 | 85 % |

The replay of the built prefetch avoids 36.9 % of the misses; the live share was 37.6 % (the same quantity, measured in the engine), so the replay is a fair model. At equal copies the correction avoids 8.4 more points of misses (3 copies), 9.3 (4) and 10.4 (6), and makes 11 % fewer copies (85 % are used). The learned predictor at 3 copies closes 27 % of the distance between the built prefetch and the oracle (31.3 points). With the +9.1 % ceiling of the oracle (same section above, deterministic block) that is about +2.5 % at 3 copies and about +3.5 % at 4 (estimate by proportion, not measured). Cost of the correction at inference: one matrix product of 2560 x 64 and 64 x 256 per token and layer, about 0.7 MB read per layer (about 1 us); no training in the engine, the matrices are fitted from the traces of the model.

Verdict: below the +10 points at 3 copies (8.4), at the threshold at 4 to 6 copies, and every copy is used more often. Build decision: open (coordinator). Limits: one model, one corpus mix (the held-out passes are from the same mix, the generated text at temperature 0.7), the model is MTP-served, so passes carry 1 to 6 tokens; the fit is per model, so a shipped correction needs a fitted file per model.
