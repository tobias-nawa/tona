# Ministral 3 14B Instruct — Apple M1 Max Metal Backend Verification & Benchmarks (2026-12-03)

## Plan

- **Scope:** Verify and benchmark the new `mistral3` Metal backend (`engine/backends/metal/arch/ministral3/`,
  `engine/backends/metal/kernels/ministral3.metal`) on Apple M1 Max 32 GB using
  `ministral-3-14b-instruct-2512-q4_k_m.gguf` (8.24 GB, 40 dense GQA layers, `d=5120`, `d_ff=16384`, `32Q/8KV` heads,
  `head_dim=128`, NORM interleaved YaRN RoPE + Llama-4 query temperature scaling, FP16 KV cache):
  1. Synthetic GPU unit test (`test_ministral3_metal`, 24 steps crossing `pos >= yarn_orig_ctx` for Llama-4 scaling,
     width bit-identity 1..8 + rollback + stash, 2-slot `forward_multi`, prefill cut invariance).
  2. Real-model `tona-check --ref 6 --widths 42 --prefill 7` (`TONA_DETERMINISTIC=1`) plus 2-slot `TONA_SEQS=2` width
     check.
  3. Live `tona-server` French & Spanish chat completion smoke test.
  4. 3-round `tona-bench --backend metal` at 512p and 4096p (`-d 64 -r 3 --ctx 8192`).
- **Expectation:**
  - CPU oracle match: 6/6 top-1 identical, worst relative logit deviation `< 5e-3` (FP16 KV cache).
  - Width bit-identity & prefill cut invariance: 0 bit-diffs, byte-equal state across cuts.
  - Decode ceiling on M1 Max (`334 GB/s` measured read bandwidth, `8.24 GB` dense weights): ~40.5 tok/s theoretical;
    first-cut dense Q4_K matvec expected ~12–20 tok/s decode, ~110–170 tok/s prefill.
- **Active tooling:** Release Metal build (`-DTONA_BACKEND_METAL=ON -DCMAKE_BUILD_TYPE=Release`), default runtime
  settings for `tona-bench` (`TONA_METAL_KV_FP16=1`, MMA on); `TONA_DETERMINISTIC=1` for `tona-check` and `tona-server`
  smoke tests. No profiler attached.

## Test conditions

- CPU: Apple M1 Max, 10 cores / 10 threads
- GPU: Apple M1 Max, 32.0 GiB unified memory
- RAM: 32.0 GiB
- OS: macOS 27.0.1, kernel 27.0.0 (arm64)
- Driver and toolkit: Apple Metal (MSL 3.2)
- TONA_* variables: none set (for `tona-bench`); `TONA_DETERMINISTIC=1` (for `tona-check` and smoke test)
- cgroup limits of this shell: none set
- Load average (1, 5, 15 min): 1.7, 1.79, 2.28
- CPU use by other programs over 0.5 s: 6.3 % of all threads
- sandbox: no
- Base commit: `9e9dfa03` (`feat/ministral3-hip`)
- Quiet check (before, 2026-12-03 17:24:34): `ok`
- Quiet check (after, 2026-12-03 17:27:39): `ok`

## Verification results

- `ctest -R ministral3`: 2/2 passed (`ministral3` unit test `0.39 s`, `ministral3_metal` GPU test `0.50 s`).
- `TONA_DETERMINISTIC=1 tona-check ... --ref 6 --widths 42 --prefill 7`:
  - CPU oracle: **6/6 top-1 equal**, worst relative deviation **`1.52e-04`**.
  - Widths (seed 42, 1 slot): **9 passes, 44 rows, 0 not bit-identical**, save point at 8.
  - Widths (seed 42, 2 slots, `TONA_SEQS=2`): **9 passes, 81 rows, 0 not bit-identical**, save point at 7.
  - Prefill cut invariance (seed 7): **state byte-equal** across all 3 rounds; 12 tokens prefilled, max `|d nll|`
    `1.58e-04`; then **7/7 top-1 equal**, worst relative deviation **`1.02e-04`**.
- `tona-server` French & Spanish chat completion smoke test (`temperature=0`, `TONA_DETERMINISTIC=1`): fluent,
  coherent French and Spanish explanations of photosynthesis via `/v1/chat/completions`.

## Benchmark results (3 rounds, `--ctx 8192`, `-d 64`)

| Prompt | Prefill median (range) | Decode median (range) | Pass median (range) | Major page-ins |
|---:|---:|---:|---:|---:|
| 512 | **146.40 tok/s** (`146.37..146.48`) | **15.11 tok/s** (`15.08..15.14`) | 66.17 ms (`66.05..66.30`) | 3 |
| 4096 | **124.27 tok/s** (`124.27..124.29`) | **12.59 tok/s** (`12.55..12.59`) | 79.45 ms (`79.41..79.68`) | 3 |

## Reading against plan

- Accuracy, width bit-identity (1 and 2 slots), and prefill cut invariance all passed cleanly within expectation
  (`1.52e-04` vs `< 5e-3` target; 0 bit-diffs).
- Prefill (`146.40` / `124.27 tok/s`) and decode (`15.11` / `12.59 tok/s`) landed squarely in the expected first-cut
  band with sub-1 % run-to-run spread and only 3 major page-ins across the entire run.
