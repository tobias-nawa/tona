# Semantic arm of the search index on the CPU: LateOn-Code-edge, int8 (plan, then results)

Study: [74-search-semantic-arm.md](../74-search-semantic-arm.md) (option A, approved), #48. This file is the plan of the CPU part for the model LateOn-Code-edge
(17M, 48 dimensions per token) at revision `4bcdf5ed93f791259eb130b577a240f753d68dd8`. The runs under coder load (GPU busy) are not part of it; they wait for the
maintainer's go.

## Question and decision

Does the CPU path of option A fit the budget and keep the ranking? (a) the query encoder, (b) the MaxSim scan over 10,000 chunks, (c) the index build per 10,000
chunks, each alone on the CPU; (d) does the int8 ONNX model, with int8 stored vectors, keep the MRR@10 of the float model on the yardstick.

| Outcome | Decision |
|---|---|
| (a) p95 under 10 ms and (b) p95 under 30 ms at 8 threads, 10,000 chunks | the semantic side stays under 40 ms, the fused query under the 100 ms budget: build the sidecar as proposed |
| (a) or (b) over that, but the sum under 60 ms | build it; plan the centroid stage for larger indexes earlier |
| the sum over 60 ms | thread count, int8 kernel or the choice of the exhaustive scan is reconsidered before any code |
| (c) over 15 min per 10,000 chunks | build in the background with a throttle and a progress bar is not enough: look at batching and length sorting first, then the GPU build of option B for the first index |
| (d) int8 loses 0.01 macro MRR@10 or more against the float ONNX model, or a class interval excludes zero with a mean below -0.005 | the float ONNX model (68 MB, about 4 x slower) is the default, or the int8 export is redone with calibration |

## Scope and size (AGENTS.md rule 2, measurement.md "Size of a run")

Corpus and queries: the yardstick of `bench/retrieval` at `3bbd2a90`: 2,709 files, chunks of 256 tokens of the LateOn tokenizer with an overlap of 32 (as in the dense
stages), the dev split of the quoting set (652 symbol-doc, 647 heading, 617 symbol-name, 14 commit) and the paraphrase set (340 behaviour, 255 heading-para, 350 symbol-doc-para).
The earlier stages measured the same model with the Hugging Face float reference (PyLate, GPU): macro MRR@10 0.691, 30,780 chunks, 7.58 M token vectors.

| Stage | What runs | Size and arithmetic | Duration |
|---|---|---|---|
| S1 parity | 200 chunks and 50 queries through the float reference (PyLate), the ONNX float file and the int8 file: per-token cosine; top-1 of MaxSim of 50 queries against 2,000 chunks | tiny | minutes |
| S2a encode | the query encoder alone: dev queries (about 2,900), batch 1, ONNX int8 and float, 1, 4, 8, 16 threads, 5 rounds; p50 and p95 per thread count | 2,900 x 5 x 8 settings; a call takes 1 to 10 ms [E] | about 10 min |
| S2b scan | exhaustive int8 MaxSim over the first 10,000 chunks of the corpus (2.47 M vectors, 118 MB), queries of 20 tokens (dev queries cut or padded to their own length), C++ AVX-512 VNNI kernel, 1, 4, 8, 16 threads, 5 rounds; check: the scores equal the float scores after the scale (ranking identical for 100 queries) | per query 20 x 2.47 M x 48 = 2.4 G MAC; at 60 GMAC/s per core about 40 ms on one core, 5 ms on 8 [E] | about 5 min |
| S2c build | encode the first 10,000 chunks (2.47 M tokens) with the int8 file, batches of 32 sorted by length, 8 and 16 threads; the float file once at 16 threads | 2.47 M x 34 MFLOP (conservative: all 17M parameters) = 8.4e13 FLOP; at 0.5 TOPS effective about 170 s [E] | about 10 min (float about 4 x) |
| S3 quality | all chunks of the corpus encoded with the float and with the int8 file (shards on disk, resumable); MaxSim over all chunks with the vectors as the sidecar stores them (int8, one scale per vector); file-level MRR@10, hit@10 per class, paired bootstrap of int8 against float and of both against the recorded 0.691 | 30,780 chunks, 7.58 M vectors: 3 x the build of S2c for int8 (about 10 to 30 min), float about 4 x; in stages of at most 30 min | about 1.5 h in stages |

Rankings are deterministic (no sampling), timing rounds only vary the clock; the quality rule is the one of the lexical stages (interval of the paired difference contains zero, or mean above -0.005).

## Expectation

S1: float ONNX against the reference cosine at least 0.999 per token (llama.cpp's open PR reports 0.99998 for a sibling model [V]); int8 at least 0.98 mean, top-1 of the MaxSim ranking the same in at least 47 of 50 queries.
S2a: int8 at 8 threads p50 3 to 5 ms (all 17M parameters at 34 MFLOP per token x 20 tokens = 0.7 GFLOP, 0.2 to 0.5 TOPS, plus 2 ms for the runtime call); the float file 3 to 4 x slower. S2b: 5 ms at 8
threads, 40 ms on one thread, with a tolerance of a factor 2 (memory: 118 MB read per query, 2 ms at 50 GB/s). S2c: 170 s at 0.5 TOPS, a factor 3 either way (the one number least known: ONNX Runtime on Zen 5 with int8 has no published figure found).
S3: int8 within 0.01 macro of the float ONNX model, which itself lands within 0.01 of the recorded 0.691 (other chunk counts, the skiplist and the ONNX graph differ slightly from PyLate).

## Active tooling

ONNX Runtime 1.32.0 (CPU execution provider, default graph optimization), Python harness `bench/retrieval/onnx_late.py` (tokenizers, numpy), the C++ kernel `bench/retrieval/maxsim_bench.cpp` built with
`-O3 -march=znver5`, PyLate through the pinned `work/venv-retrieval` for S1. No profiler, no `TONA_*` variable. Files and revisions: the 15 files of `lightonai/LateOn-Code-edge` at the commit above, sha256 of each recorded in the results.

## Conditions

`tools/hw_report.py` and `tools/quiet_check.py` before and after every stage; the machine is shared: a warning is reported and the run is not repeated unless the numbers differ between rounds.

## Results (2026-11-30)

**Conditions.** `tools/hw_report.py` (taken before S2a, load average 2.75): AMD Ryzen 9 9950X, 16 cores / 32 threads, 60.5 GiB RAM, Fedora Linux 44, kernel 7.3.4, commit `adc03ef5` (dirty tree), no
`TONA_*` variable, no sandbox. Quiet check: warning before every stage and after (VRAM of the GPU held by others, which this CPU run does not use; from S2c on a load average of 17 to 39 and
13 to 23 % of the CPU threads used by other work, swapping 1 to 2 pages per second). Verdict of the tool for S2c, S2b and S3: DISTURBED. These numbers are upper bounds for a quiet machine; the
rounds of S2a and S2b agree within 5 %, the single runs of S2c and S3 were not repeated (a repeat on a quiet machine is cheap, about 10 minutes, and is due before the numbers go into BENCHMARKS.md).

**Model files** (`lightonai/LateOn-Code-edge`, commit `4bcdf5ed93f791259eb130b577a240f753d68dd8`, downloaded into `work/models/lateon-code-edge/`, sha256 checked against the Hugging Face file records):

| File | Bytes | sha256 |
|---|---|---|
| `1_Dense/config.json` | 160 | `778498303dd2b9b40b127a779f2ca2a49da8d6cf9d850492710c6db3cf7bb34b` |
| `1_Dense/model.safetensors` | 524376 | `9efb17fcb2106cd8fcb01d57a9cd9c997a487ad20630ec8e44ce3f9d89efe0a7` |
| `2_Dense/config.json` | 159 | `468e536293d2aae980aac3577250d2d1305b562e30eafc782feefcf15a5a9ba8` |
| `2_Dense/model.safetensors` | 98392 | `a7a388138b3c4bb1a81c8c3bcb9de123f1e652b9e9464a72707ca19ee86a26b1` |
| `config.json` | 1252 | `c1413b20ad05927b8226aa2223b3ae104cd04c8541fe1300bdcf455fc8667601` |
| `config_sentence_transformers.json` | 762 | `34942289dec20e285b07132aa1d09980ed776a0bc34e531dd7b49c4701876871` |
| `model.onnx` | 67970609 | `ac5a92a685512b163c3c591438f518379309d2a98c4818a9c6e2986f789dc8ef` |
| `model.safetensors` | 67195976 | `7ffc36b8ff71367249cd5220dbdd4bdbe177bc0e305b2e978a8b598bd8296f04` |
| `model_int8.onnx` | 17228399 | `eac35bdaa862e2762e6455337f7a3e704b05dbc4259f00929fcc8e10207f11c7` |
| `modules.json` | 319 | `930b80c6d74f342665da7c56d01a9d906176ba3c74dd9f332cea8922121c4bbf` |
| `onnx_config.json` | 792 | `fa4fef89820dcdc33c5504c62c1d5efc19603cfbfebf02368a70d51a4dbe6651` |
| `sentence_bert_config.json` | 57 | `fb7288b98b76cbd57650bc99cd902152eb045d0c8a9e30c274cf2a46f04fcf30` |
| `special_tokens_map.json` | 581 | `6edfb9d64c0d7e5cbaa53516e90280fe1f42ba5ea7923d005a5f9b6e082142cf` |
| `tokenizer.json` | 3583847 | `a388b94942e98e5c661c6c23f919842285738bfd123a0d148dea0c56287505d0` |
| `tokenizer_config.json` | 21373 | `1621afee1f3dbc2c42901841ca46016c83102a8e070d32b90f80f80b214172a4` |

**S1 parity** (200 chunks, 50 queries, reference = sentence-transformers `MultiVectorEncoder`, float32): ONNX float file: same vector count for 200 of 200 chunks, per-token cosine mean 1.0000000, minimum
0.9999998, top-1 of the MaxSim ranking equal for 50 of 50 queries. **ONNX int8 file (`model_int8.onnx`, as shipped by the authors): cosine mean 0.956, minimum 0.533, top-1 equal for 18 of 50 queries**:
it fails the expectation (0.98 and 47 of 50).

**S2a, query encoder alone** (batch 1, 2,875 dev queries of 22.1 tokens on average, 5 rounds; ms):

| File | threads | p50 | p95 |
|---|---|---|---|
| float | 1 | 1.07 | 1.94 to 1.99 |
| float | 4 | 0.65 to 0.67 | 1.03 to 1.08 |
| float | 8 | 0.67 to 0.68 | 0.96 to 1.02 |
| float | 16 | 1.37 to 1.40 (one round 7.7, disturbed) | 2.1 to 2.2 (one round 19.5) |
| int8 | 1 | 0.58 to 0.59 | 0.98 to 1.03 |
| int8 | 4 | 0.51 to 0.53 | 0.79 to 0.86 |
| int8 | 8 | 0.57 to 0.59 | 0.84 to 0.92 |
| int8 | 16 | 1.55 to 1.68 | 2.25 to 2.44 |

The estimate of 3 to 5 ms was an order of magnitude too high: 22 tokens through a 7-layer, 256-wide encoder is under 1 ms. The float file is fast enough; four to eight threads are the best setting (16 is slower).

**S2b, MaxSim scan** (`maxsim_bench.cpp`, AVX-512 VNNI int8, 10,000 chunks = 1,972,008 token vectors of 48 dimensions, 100 queries of 20.1 tokens on average, 5 rounds; ms):

| threads | p50 | p95 | max |
|---|---|---|---|
| 1 | 11.75 | 16.42 | 38.43 |
| 4 | 3.03 | 4.27 | 4.93 |
| 8 | 1.77 | 3.31 | 4.07 |
| 16 | 1.32 | 1.85 | 2.32 |

Check against the float MaxSim of the dequantised index (100 queries): top-1 equal 98 of 100, top-20 overlap 0.977 (the query is quantised to int8 too; the differences are ties). At 30,558 chunks (3 x the vectors) the scan takes p50 4.7 to 4.9 ms,
p95 5.7 to 6.3 ms at 16 threads (S3). The index file of 10,000 chunks is 102.6 MB (1.97 M vectors x 52 bytes: 48 int8 and a float scale), 197 vectors per chunk (the punctuation tokens are dropped), not the 118 MB of the estimate.

**S2c, build** (10,000 chunks, batches of 32 sorted by length; the machine was loaded):

| File | threads | seconds | chunks per s |
|---|---|---|---|
| float | 16 | 46.9 | 213 |
| int8 | 16 | 50.4 | 199 |
| int8 | 8 | 43.4 | 231 |
| float | 8 | 139.5 (load average 30 to 39) | 72 |

The estimate was 170 s; the measured 47 s is 3.6 times better, and the int8 file is not faster than the float file at all (a dynamic quantisation that ORT does not run faster on this CPU). The float file at 16 threads builds
30,558 chunks in 138 s.

**S3, quality** (yardstick dev split, 2,875 queries, 30,558 chunks of 256 tokens with overlap 32, file-level MRR@10; the pipeline of the sidecar: ONNX encoder, int8 vectors with one scale each, the C++ scan; macro over the six classes with at least 100 queries):

| class (n) | recorded float reference (PyLate, GPU) | float ONNX file | int8 ONNX file | int8 against float, paired 95 % interval |
|---|---|---|---|---|
| behaviour (340) | 0.419 | 0.426 | 0.335 | -0.091 [-0.125, -0.058] |
| heading-para (255) | 0.596 | 0.606 | 0.523 | -0.083 [-0.121, -0.045] |
| symbol-doc-para (350) | 0.568 | 0.573 | 0.542 | -0.030 [-0.067, +0.005] |
| heading (647) | 0.875 | 0.882 | 0.815 | -0.066 [-0.087, -0.046] |
| symbol-doc (652) | 0.977 | 0.966 | 0.961 | -0.005 [-0.017, +0.006] |
| symbol-name (617) | 0.711 | 0.701 | 0.626 | -0.076 [-0.104, -0.049] |
| **macro** | 0.691 | **0.6925** | **0.634** | -0.059 |

(Recorded row `late:lateon-edge` of [2026-11-30-retrieval-dense-stages.md](2026-11-30-retrieval-dense-stages.md); the corpus has 30,558 chunks here against 30,780 there.) The float ONNX file with int8 stored vectors reproduces the macro of the float reference (0.6925 against 0.691): **int8 storage of the vectors costs nothing; the int8 ONNX model costs 0.059 macro** and fails the rule
(every class but two has an interval below zero).

**Decisions from the plan's table:** (a) and (b) pass with a wide margin (encode p95 about 1 ms, scan p95 3.3 ms at 8 threads for 10,000 chunks); (c) passes (47 s); (d) the int8 ONNX model is dropped, the **float ONNX file (68 MB) is the default** and costs no
speed that matters. Drop record of the int8 file: the cause is the quantisation of the encoder (cosine 0.956 per token), not of the stored vectors; not re-exported with calibration because the float file meets every budget with a factor of 10 or more.
Not measured: the same runs while the coder decodes (waits for the maintainer's go), and the 16-thread runs on a quiet machine.

## Plan: the search load beside the coder's decode (written before the run)

**Question.** The sidecar `tona-embed` shares the CPU with the coder, whose expert misses are computed on the CPU (AVX-512). How much decode rate does a search load cost, and how many threads should
the sidecar use so that the cost stays under the 2 % that a stability or side feature may take (AGENTS.md; the number decides the sidecar's thread count)?

**Decision.** The thread count with the highest search rate whose decode loss is under 2 % (paired against `base`); if no setting with a useful rate stays under 2 %, the sidecar encodes only
while the coder is idle (the elastic mode of the engine, #116).

**Scope.** `bench/retrieval/coder_load.py`: one `tona-server` start of the coder (build `engine-main-eca4a0ea`, main before this branch; the load programs are not part of it) on a free port
(8097, never 8662), context 32,768, model and MTP drafter as `scripts/ab.py`, server memory limit as `ab_server` (systemd scope). One decode request per case and round: the same prompt (a code
request), 600 tokens, temperature 0; rate = the server's `predicted_per_second` (decode, MTP on). 3 rounds, the cases in the same order each round (interleaved, so drift hits all cases alike):

| Case | Load beside the decode |
|---|---|
| `base` | none |
| `query` 4 and 8 | query encoder (float ONNX, T threads) in a loop and the MaxSim scan (10,000 chunks, T threads, a child process), both unpaced for the whole decode: an upper bound, since the sidecar runs them one after the other, one query per keystroke pause |
| `build` 2, 4, 8 | the document encoder (float ONNX, T threads) on chunks of the corpus, in a loop for the whole decode: the index build as it would run while the coder works |

The load starts 3 s before the decode request. Per request: decode tok/s, plus for `query` the encode and scan p50/p95 under load and for `build` the chunks per second. 6 cases x 3 rounds x about
20 s = 6 to 8 minutes after the server start (about 3 to 5 minutes to load the model). Size: the question needs the difference of two decode rates; the spread of one decode rate on this
setup is about 1 % (earlier A/B runs, [BENCHMARKS.md](../../BENCHMARKS.md)), so 3 rounds resolve a loss of 2 % only when the loss is clear; a case near the limit is repeated with more rounds.

**Expectation.** Base decode: the Coder MTP code rate of the current build (about 70 to 80 tok/s on the reference GPU, BENCHMARKS.md). The coder's CPU threads run at the physical core count
(`runtime_env.h`); a search load with T threads takes T of the 16 cores (32 threads) from them: `build` at 2 threads costs 0 to 2 %, at 4 about 2 to 5 %, at 8 about 5 to 15 % (guess from the share of the expert
work on the CPU; this run measures it). `query` bursts are short (about 10 ms of work per query), so the loss per keystroke is small, the `query` case here is the unpaced worst case:
expected 3 to 10 %. Query latencies under load: p50 within 2 times and p95 within 3 times of the quiet values (0.65 ms encode, 1.8 ms scan at 8 threads). A result outside these ranges is a finding.

**Active tooling.** No profiler, no `TONA_DIAG`; the server runs with the shipped expert profile; `TONA_*` variables of the shell are removed by `ab_server`; the desktop is in use (the PC may be used,
the exclusive job waits for the desktop to be idle and for the golden checks). Queue: `scripts/gpu_queue.py --kind exclusive`. Conditions: `tools/hw_report.py` and `tools/quiet_check.py` before and after.

## Repeat of S2c and S3 on the quieter machine (2026-11-30, cpu job through `scripts/gpu_queue.py`)

**Conditions.** CPU use by others 4.2 % of the threads before the run, load average 4.1 before (16 after, from this run's own 16 threads); `quiet_check` before: "do not measure" because another job held 14.8 GiB of the GPU's VRAM
and the system swapped lightly (35 pages in 1 s) with 20 GiB RAM available; this run does not touch the GPU, so the CPU numbers stand; after: warning (load average of the run itself, VRAM held by others). The
compile of `maxsim_bench` ran for a few seconds inside the S2c window (the first build below); the other rounds are clean.

| S2c, 10,000 chunks, fp32 file | threads | seconds | chunks per s |
|---|---|---|---|
| round 1 | 16 | 41.6 | 240 |
| round 1 | 8 | 39.7 | 252 |
| round 2 | 16 | 40.8 | 245 |
| round 2 | 8 | 39.8 | 251 |

The loaded build of the first run (47 s at 16 threads) was an upper bound; quiet it is 41 s, and 8 threads is as fast as 16 (the encoder's batches of 32 do not scale beyond 8). S3 (fp32 file, 30,558 chunks, 16 threads): build 122 s,
**macro MRR@10 0.6925, every class identical to the first run** (the encoder is deterministic; the numbers do not depend on the load), scan p50 4.57 ms, p95 5.67 ms.

## Results: the search load beside the coder's decode (2026-11-30)

**Conditions.** `exclusive` job of `scripts/gpu_queue.py`, `coder_load.py` as planned: build `engine-main-eca4a0ea`, Coder IQ1_M, MTP head Q8_0, context 32,768, code request of 600 tokens, temperature 0, 3 rounds, same case order.
`hw_report`: Ryzen 9 9950X, RX 9060 XT (2.36 GiB VRAM held by others, 0 % busy), 60.5 GiB RAM (45.5 available), load average 2.83 before, 0.8 % CPU use by others. `quiet_check` before: warning
(VRAM held by others, light swap, CPU 0.5 % busy); after: warning (load average 9.1 from the run itself). The tool marks the pair DISTURBED because of the load average; the decode rates of `base` agree within 1 %
over the three rounds (85.2, 84.2, 84.2), so the comparison stands. Rates below are **decode** tok/s of the server (MTP on); the load rates are the search side.

| Case (load beside the decode) | decode tok/s, 3 rounds | mean | against base | search side |
|---|---|---|---|---|
| base (no load) | 85.2, 84.2, 84.2 | 84.5 | 0 | |
| query, 4 threads | 78.1, 78.6, 79.0 | 78.6 | -7.1 % | encode p50 0.73 ms, p95 1.26 ms; scan p50 3.0 ms, p95 4.3 ms |
| query, 8 threads | 73.6, 74.7, 73.5 | 74.0 | -12.5 % | encode p50 1.25 ms, p95 2.3 ms; scan p50 1.8 ms, p95 2.6 ms |
| build, 2 threads | 77.1, 78.2, 78.4 | 77.9 | -7.8 % | 107 chunks per s |
| build, 4 threads | 75.2, 75.4, 74.9 | 75.2 | -11.1 % | 150 chunks per s |
| build, 8 threads | 70.0, 69.8, 68.4 | 69.4 | -17.9 % | 184 chunks per s |

**Possibly disturbed.** The golden checks of another job ran from a worktree with its own GPU lock, in parallel with exclusive jobs between about 21:27 and 21:48 (the golden server held 13 GB VRAM and 25 GB GTT from 21:43). This run (21:19 to 21:35) may overlap with them; its decode losses are possibly disturbed. The repeat after the lock was shared again is the one that counts.

**Reading against the plan.** The expectation was a loss of 0 to 2 % at 2 threads; measured is **-7.8 %**, and every case loses more than the 2 % limit. The query case is the unpaced worst case (encoder and scan both
run all the time, 2 x T threads busy), so the loss per real query is far smaller, but a stream of queries or a build, however small, costs the coder 8 to 18 %: the coder's CPU expert work and the
search load compete for the same cores and the memory bandwidth, and the loss is almost linear in the threads taken. The search itself stays fast under load (encode p95 1.3 ms, scan p95 4.3 ms at 4 threads, about
2 times the quiet values; build 107 to 184 chunks per s against 250 quiet).

**Decision.** (1) The sidecar does not build or encode in bulk while the coder decodes: the build runs in the pauses between requests (the elastic mode of the engine, #116) and uses 8 threads then (as fast as 16, quiet
measurement above). (2) A single query during a decode costs about 10 ms of work (encode 0.7 ms plus scan 3 ms at 4 threads); one query in the 100 ms to 1 s window of a keystroke pause is a duty cycle of 1 to 10 %, i.e.
a loss of the coder's decode of well under 1 % on average, which is inside the limit; to be confirmed with a paced run. (3) Not measured: 1 and 2 threads of the query path and a paced query load (a second run was queued,
but the coder did not start: another job held 14.7 GiB of the GPU's VRAM at that moment, "VRAM only fits 0 expert slots"); the run is repeated when the machine is free (`coder_load.py --cases base:0,query:1,query:2,build:1`).
Note: the text hash of the decode differs between the cases `base`, `query` and `build` (greedy, same prompt); the first request after the warm-up differs from the later ones, the `build` cases agree with each other.

**Corrections to the section above (found while preparing the repeat).**
1. The scan statistics of the `query` cases are not valid as loaded values: the child scan process ran for a fixed window of 60 s, longer than the decode (about 7 s), so its p50 and p95 mostly cover time without load. The encoder latencies and all decode rates are not affected (they stop with the decode). `maxsim_bench` now ends on SIGINT and `coder_load.py` stops it with the decode; the repeat replaces the scan columns.
2. The differing text hashes of the decode: 16 of 18 requests produce the same text (hash `8a204b46880da0bd`) under every load, including `base`; only the first two requests after the warm-up differ. The difference is a cold-start effect, not a function of the load. The repeat with `TONA_DETERMINISTIC=1` confirms it.

**Cause of the failed starts (21:39 to 21:48).** The golden checks of another job ran from a worktree with its own GPU lock, so they ran beside the exclusive jobs; the lock is shared again. The repeat (`load3`) runs after the fix.

## Results of the repeat beside the coder (`load3`, 2026-11-30 22:13 to 22:17, after the shared lock was restored)

**Conditions.** `exclusive` job through `scripts/gpu_queue.py`; same build, model and prompt as the first run; two server starts (a: default environment, 3 rounds; b: `TONA_DETERMINISTIC=1`, 2 rounds). `quiet_check` before: ok (no finding); after: warning
(load average 8.9 from the run itself), marked DISTURBED by the tool for that reason only. `hw_report` and the quiet checks of both starts are in `/var/tmp/claude/sem/load3/`. This run replaces the first one (possibly overlapped by golden checks).
Decode tok/s of the server, MTP on. The base rate drifts inside a round (the first `base` of a round 88.6 and 90.4, the last 86.2 in run a): the loss figures have an uncertainty of about 1.3 percentage points. The first `base` of run a (83.2) is the cold start and is left out of the mean.

| Run | Case (load beside the decode) | decode tok/s, rounds | against base | search side |
|---|---|---|---|---|
| a | base | 86.2, 88.6, 86.2, 88.6, 86.2 (mean 87.2) | 0 | |
| a | query, 1 thread, unpaced | 83.8, 84.5, 84.2 | -3.4 % | encode p50 1.0 ms, p95 1.8 ms; scan (10,000 chunks) p50 11.9 ms, p95 17 ms |
| a | query, 2 threads, unpaced | 82.8, 83.4, 82.8 | -4.8 % | encode p50 0.8 ms, p95 1.3 ms; scan p50 6.1 ms, p95 9.0 ms |
| a | paced, 2 threads (one query per 250 ms) | 85.2, 85.6, 85.1 | -2.1 % | encode p50 1.6 ms, p95 2.3 ms; scan p50 5.9 ms, p95 9.6 ms |
| a | build, 1 thread | 83.6, 83.5, 82.8 | -4.4 % | 67 chunks per s |
| b | base | 87.7, 87.8, 90.4, 89.6 (mean 88.9) | 0 | |
| b | query, 4 threads, unpaced | 80.6, 82.4 | -8.4 % | encode p50 0.73 ms, p95 1.25 ms; scan p50 3.4 ms, p95 5.2 ms |
| b | build, 4 threads | 76.7, 76.6 | -13.8 % | 150 chunks per s |

**Readings.**
1. A paced query load, which is what typing in the search box produces, costs the coder about 2 % (within the uncertainty of the base drift); an unpaced query loop costs 3 to 8 % depending on its threads, a build 4 % at one thread and 14 % at four. The build therefore waits for an idle engine (decided).
2. The search stays fast beside the decode: the encode of a query takes 1 to 2 ms, the scan of 10,000 chunks 3 to 6 ms at 4 threads; a query during a decode answers in under 10 ms (the scan columns are now measured over the decode only).
3. Text hash: in run b (`TONA_DETERMINISTIC=1`) all 10 requests, with and without load, give the same text (`adb3a6212df7f573`); in run a only the first two requests after the warm-up differ from the common text. The load does not change the text; the differences of run a are the cold start of the non-deterministic mode (the adaptive CPU share of the experts), not an effect of the search load. Refuted: that the load changes the float order.
