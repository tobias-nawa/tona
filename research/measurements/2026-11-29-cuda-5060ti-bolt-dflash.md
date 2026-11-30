# Bolt with the LiLiCorr drafter on the RTX 5060 Ti 16 GB, and the prefill after all pass widths (#40)

Date 2026-11-29. VM: RTX 5060 Ti 16 GB (sm_120, PCIe 4.0 x8), GPU 0 only, AMD EPYC 7742 (30.7-core cgroup quota,
`OMP_NUM_THREADS=24`), nvcc 13.2. The VM is a shared cloud host: other tenants may load it; `tools/quiet_check.py` is
run before and after every series. Follow-up of [2026-11-29-cuda-5060ti-unified.md](2026-11-29-cuda-5060ti-unified.md).

## Plan

**Questions.**
1. Why does Bolt with `--dflash` give 37.8 tok/s on this card (code, plain decode 36.9) while the RTX 3090 Ti gets
   +124 %? Candidates: acceptance, verify-pass cost per width, drafter time, offload traffic, a slow kernel on sm_120.
2. Why does `tona-check --prefill 42 --widths 42` in one run end in `cublasLtMatmul error 14`?

**Scope.**
- Diagnosis (exploratory, not quoted as results): `TONA_DRAFT_LOG` of the server (accepted tokens and pass time per
  width), `tona-bolt-bench --widths 1,2,..,8` (teacher-forced real text, pass time and expert counters), a per-pass
  diagnostic print (time, CPU time, CPU experts) in a scratch build, `cudaMemGetInfo` at the failing call.
- Measured series, builds A = `486511d4` (the tree before this work) and B = `1803bd6f` (this work), both Release,
  `-DTONA_CUDA_ARCHS=120 -DTONA_MARCH=x86-64-v3`, 3 rounds, arms interleaved (A B / B A / A B) so host drift does not
  decide: `tona-server --ctx 18000` Bolt plain (`TONA_SPEC_OFF=1`) and `--dflash`, code / prose / 16K, 1 cold + 5 warm
  requests, 200 (128 at 16K) tokens, temperature 0, `TONA_DETERMINISTIC=0` (the default of a user: up to 7 drafts);
  `tona-bolt-bench` Bolt decode B=1 (`--repeat 6`) and `--widths 1,2,4,8` (prompt 2048, `TONA_DETERMINISTIC=1`).
- Bit-identity: `TONA_DETERMINISTIC=1` server SHA of plain and dflash for A and B (code, prose, 16K), bench
  `generated ids hash`, `--check-widths 2,3,4,8`, `tona-check --widths 42 --ref 4` on Bolt.
- Finding 2: `tona-check --prefill 42 --widths 42` (`TONA_CUDA_PREFILL_MIN=1`) on Ornith, Bolt and Coder with A and B.
  Cost of the larger default reserve: Ornith and Coder decode B=1 (`--repeat 6`) A against B, 3 rounds.

**Expectation.**
- Cause of finding 1: the offloaded verify pass computes the missed experts on the CPU; the misses of a width-4 pass
  are about 3 times those of width 1, so the pass time grows with the width on this CPU. The pass-cost table of
  `cuda_pass_costs_nemotron_h` (35.3 ms at width 4) comes from a warm state and is too low (source: pass table in
  `nh_plan.h`, bench B=2/4/8 of the M4c file). Expected before the fix: width-4 pass 60 to 80 ms in the server.
- After the fix (every miss over PCIe, about 1 MB per expert at ~12 GB/s against 0.3 ms on the CPU): width-1 pass
  19 to 25 ms (plain 40 to 50 tok/s, +20 to +40 %), width-4 pass 28 to 35 ms, dflash code 90 to 130 tok/s, prose and
  16K lower. Tolerance +-15 %: the PCIe rate on a shared host is not known better than that.
- Tokens equal bit for bit (a promoted expert runs the same kernel as a hit; placement invariance is documented in
  `engine/backend/cuda/AGENTS.md`): SHA of A and B equal, 0 widths rows differing.
- Reserve: 256 MiB more reserve costs about 4 expert slots per layer on Ornith: decode within 2 %.

**Active tooling.** `TONA_DRAFT_LOG` in the diagnostic runs only; the measured series have `TONA_DIAG` off, no profiler,
no trace. Environment of the series: `TONA_BACKEND=cuda`, `OMP_NUM_THREADS=24`, `CUDA_VISIBLE_DEVICES=0`;
`TONA_CUDA_CPU_KEEP` unset in B (default 0 with pinned experts), `-1` only in the bit-identity comparison.

## Results

**Builds.** A = `486511d4` (tree before this work), B = `1803bd6f` (two commits: promotion of misses with the new pass-cost
table; 768 MiB reserve), both built from `git archive` of the SHA on the VM. Raw data: `work/results/vast/2026-11-29-w51/`
(not in the repository). **Test conditions:** EPYC 7742, 2x RTX 5060 Ti 15.9 GiB (only GPU 0 used, the other belongs to
another tenant), 503 GiB RAM, Ubuntu 24.04, driver 595.104.02, CUDA 13.2 (`tools/hw_report.py` on the VM). The VM is a
shared cloud host. `quiet_check` before and after each of the three rounds: `ok -> ok` (all six).

### Finding 1: why `--dflash` gave nothing on 16 GB (diagnosis, A build, exploratory runs)

| Quantity | Value |
|---|---|
| Acceptance (server, code) | 2.55 of 3 drafts accepted, 3.5 tokens per pass (deterministic), 4.3 to 5.9 tokens per pass with up to 7 drafts: high |
| Plain pass, width 1 (server `TONA_DRAFT_LOG`) | 31 ms median |
| Verify pass, 3 drafts (width 4) | **78 to 87 ms** median (cost table in `nh_plan.h`: 35.3 ms) |
| Verify pass, 6 and 7 drafts | 116 and 131 to 137 ms median (table: 42 and 43.5 ms) |
| `tona-bolt-bench --widths` pass | 33.7 / 37.4 / 58.8 / 80.9 ms at width 1 / 2 / 4 / 8 |
| Experts of such a pass (bench width 1 / 4 / 8) | 56 / 134 / 235 computed by the CPU per pass, 82 of 100 ms of the width-8 pass spent in the CPU expert call |
| CPU time per missed expert | 0.30 ms (bench), 0.7 ms (server, widths 7 and 8) on 24 threads of the EPYC |
| Drafter and injection per cycle | 6.7 ms (cycle time minus pass time at the measured tokens per pass) |
| Expert slots per layer | 136 with the drafter against 150 without (drafter VRAM) |
| PCIe traffic | none: `0.0 read by the GPU over PCIe per token`, every miss goes to the CPU |

Cause: Bolt on 16 GB is offloaded (136 to 150 of 240 to 496 experts per layer in VRAM) and every missed expert was computed
on the CPU, one layer after the other. A verify pass of 4 or more tokens touches the experts of all its tokens, so its
CPU part grows from 56 to 135 to 235 experts per pass and the pass takes 2.5 to 4 times a plain pass (the cost table came
from a warm-cache state). Acceptance and drafter are fine; 3.5 tokens in a 80 ms pass plus 7 ms drafter is 40 tok/s, equal
to plain decode. No slow kernel on sm_120 is involved (the same drafter kernels run in 6.7 ms).

Fix (`NhOffloadEngine::promote_misses`): after routing, every missed expert is copied (pinned host memory, ~1 MB each) into
a victim slot of the LRU cache on the copy stream and the GPU computes it like a hit; `TONA_CUDA_CPU_KEEP=k` leaves k
misses per layer to the CPU, `-1` restores the old path. Default 0 when the experts are pinned. A promoted expert runs the
same kernel as a hit, so the result does not depend on the placement.

### Speed, A against B (3 rounds, interleaved A B / B A / A B; `TONA_DETERMINISTIC=0`, up to 7 drafts)

`tona-server --ctx 18000`, Bolt, temperature 0, decode tok/s, median (min-max) of 15 warm requests (3 rounds x 5). Plain =
`TONA_SPEC_OFF=1`. The spread inside a build is below 2 % in every cell.

| Workload | A plain | B plain | B against A | A dflash | B dflash | B dflash against B plain | B dflash against A plain |
|---|---|---|---|---|---|---|---|
| code | 36.1 (35.4-36.5) | 59.2 (59.2-59.2) | +64 % | 38.0 (36.0-38.7) | 128.7 (128.5-129.3) | +117 % | +256 % |
| prose | 28.2 (27.8-28.6) | 56.9 (56.9-57.0) | +102 % | 21.3 (21.1-21.6) | 85.3 (85.1-85.4) | +50 % | +202 % |
| 16K | 31.6 (30.0-31.9) | 55.4 (55.4-55.4) | +75 % | 23.8 (21.2-24.2) | 62.0 (61.9-62.2) | +12 % | +96 % |

`TONA_DETERMINISTIC=1` (up to 3 drafts, one round): A plain / dflash 35.9 / 37.9 (code), 28.5 / 25.4 (prose), 31.4 / 25.8
(16K); B plain / dflash 59.2 / 102.2, 56.9 / 79.3, 55.4 / 62.8.

`tona-bolt-bench` (prompt 2048, `TONA_DETERMINISTIC=1`), decode B=1 `--repeat 6`, warm runs (5 per round, 3 rounds): A 37.2
(36.9-37.3), B 55.9 (55.9-55.9) tok/s, +50 %. Pass time per width (3 rounds): A 33.7 (33.7-33.9) / 37.5 (37.4-37.6) / 58.7
(58.6-59.0) / 81.1 (80.6-81.7) ms at width 1 / 2 / 4 / 8; B 19.35 (all three) / 22.55 / 30.7 (30.6-30.8) / 41.0 (40.8-41.3) ms.

Against the plan: the width-1 pass (19 to 25 ms) and width-4 pass (28 to 35 ms) are as expected and dflash code (90 to 130)
is at the upper end; **plain decode is above the expectation** (59 against 40 to 50 tok/s): the single-token misses
(1.4 per layer) were CPU-bound too, so the fix speeds up plain decode by 64 to 102 %, not only the verify. dflash gains less on
16K (+12 %), where the acceptance and the attention share are lower; prose +50 %. On A the drafter lost against plain on prose and
16K (-24 %, -25 %); on B it wins everywhere.

### Correctness and Rule 3

Tokens do not change, so no quality measurement is needed (Rule 3: bit-exact). Evidence:
- `TONA_DETERMINISTIC=1` server SHA of the output: A plain, A dflash, B plain, B dflash equal on code (`9d68ad61a7912dbf`),
  prose (`859661f4a5e548f6`) and 16K (`e4596e7037377417`); also the 3 x 5 requests of every cell of the speed series.
- `tona-bolt-bench --repeat 3` generated-ids hash and first-logits hash with `TONA_CUDA_CPU_KEEP=-1` and `0`: equal (256 tokens).
- `tona-bolt-bench --check-widths 2,3,4,8`, both settings: 0 positions differ from passes of one token.
- `tona-check ... --widths 42 --ref 4` on Bolt (B): 0 of 91 rows not bit-identical, same as A.
- `test_cuda_plan` (host test): ok.

### Finding 2: `--prefill 42 --widths 42` in one run

Cause: out of VRAM, not a cuBLASLt state interaction. At the failing call (`m=7 n=512 k=2048`, an expert GEMM of the first
prefill after the widths pass) `cudaMemGetInfo` reported 2 MiB free and the sticky error was `cudaErrorMemoryAllocation`:
cuBLASLt loads the kernel of a new GEMM shape lazily. At the start of the prefill the card had 102 MiB free with the 512 MiB
default reserve when the prefill ran alone (1898 of 2048 MiB with a 2048 MiB reserve) and 100 MiB less after the widths pass
(the CUDA graphs of all pass widths). `CUDA_MODULE_LOADING=EAGER` and reserves of 640, 768, 1024, 1536 and 2048 MiB pass; 512
fails; the shape of the failure (error 13 or 14) depends on the build. A long-running server that has used all widths hits
the same limit at its next long prompt.

Fix: the default reserve of a headless card is 768 MiB (`kVramReserveBytes`, `cuda_default_reserve_mb`), three backends, host
test `test_default_reserve`. B passes the combined run on Ornith (cut invariance byte-equal 3 of 3, prefill `mean |d nll|`
7.5e-02 over 41 tokens against the decode run: unchanged order of magnitude of the earlier runs, own prefill check
`mean |d nll| < 0.01` against the oracle is not part of this run); A ends with error 14 on Ornith. Bolt and Coder pass on both
builds. Coder: `Cut invariance ... state DIFFERS` in rounds 0 and 2 on **both** A and B (not touched by this work, open).

Cost of the larger reserve: Ornith decode B=1 (`--repeat 6`, 3 rounds, warm median) A 121.3 (121.1-121.6), B 120.4
(119.2-121.0) tok/s (-0.7 %); Coder A 37.86, B 37.49 tok/s (-1.0 %); Bolt plain server slots 150 -> 146 per layer.
Within the 2 % of the plan.

### Open

- The split between PCIe and CPU is fixed to "everything over PCIe". On this host (EPYC 7742, PCIe 4.0 x8) keeping 1, 2 or
  4 misses per layer on the CPU was slower at every width (bench, pass ms at width 1 / 8: keep 0 19.2 / 39.9, keep 1 23.5 / 40.4,
  keep 2 27.3 / 44.4, keep 4 31.0 / 53.4, old path 33.7 / 80.9). A host with a much faster CPU than PCIe link may want a share on the CPU; no
  adaptive split is built.
- Ornith and Coder offload (`offload.cu`, `q4_seq.cu`) still compute every miss on the CPU: the same change is likely to speed them up.
- Experts not pinned in RAM keep the CPU path (the copy would be pageable).
