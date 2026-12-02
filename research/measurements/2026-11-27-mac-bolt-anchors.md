# Mac: Bolt 74B-A9B on Metal, decode and prefill at 16K to 128K with 1 to 4 agents (#75)

## Plan (written before the run)

- **Scope**: `scripts/bench-anchors.py` (branch `mac/coder-anchors`, the script of
  `2026-11-26-mac-coder-anchors.md`), build of this branch, `nemotron-bolt-74b-a9b-24gb` (22.0 GB: Mamba-2
  projections NVFP4, experts IQ2_XXS, the rest Q8_0 and F32), no drafter (Bolt has no MTP layer). One server start per
  point with `--ctx CONTEXT` and `TONA_SEQS=AGENTS`; each agent sends its own prompt just under the context; round 0
  is the prefill, rounds 1 to 4 decode 128 tokens at depth with the prompt reused. First a smoke test, 4K×1 with one
  start and 3 rounds, the basis for this plan's numbers (written into the result, not used to change the plan). Points
  and starts: 16K×1 (3), 16K×2 (2), 16K×4 (2), 64K×1 (2), 64K×2 (1), 128K×1 (1). Expected duration 2 to 3 hours,
  most of it the prefill of 64K×2 and 128K×1.
- **What fits** (weights a no-copy mapping of the file; per slot the Mamba-2 state and conv window three times, 0.48 GB,
  and f32 K and V of the 8 attention layers, 16 KiB per position; scratch for a 2048-token prefill chunk about 0.6 GB;
  `arch/nemotron_h/pass.mm`): 16K×1 23.3 GB, 16K×2 24.1, 16K×4 25.5, 64K×1 24.1, 64K×2 25.6, 128K×1 25.1 GB against the
  Metal working set of 26.8 GB. 64K×4 (28.5), 128K×2 (27.6) and 256K×1 (27.1) do not fit and are not run. With about
  11 GB held by other programs, RAM for us is about 23 GB, so from 16K×2 on the OS may evict pages of the mapping
  (read again from the SSD, no swap); the load log shows page-ins.
- **Expectation** (from the shapes and Ornith's anchors of the same backend, `2026-11-27-mac-ornith-anchors.md`):
  - A decode token reads about 4.8 GB of weights: Mamba-2 2.47 GB, MoE 1.45 GB (9 experts, shared expert, latent
    projections, router), attention 0.30 GB, LM head 0.57 GB. Ornith's 4K smoke test read about 1.9 GB per token in
    25.3 ms (75 GB/s effective); at that rate Bolt takes about 64 ms per token. Decode 4K×1 10 to 20 tok/s.
  - The KV per position is 16 KiB (Ornith 40 KiB); with the decode attention at Ornith's 40 GB/s that is about 0.4 ms
    per 1,000 positions: decode 16K×1 9 to 18 tok/s, 64K×1 7 to 15, 128K×1 5 to 12.
  - Prefill: Ornith 429 tok/s at 4K with 3B active parameters, Bolt has 9B: 4K 100 to 250 tok/s, 16K 90 to 200, 64K
    50 to 150, 128K 30 to 120 (the prefill attention `attend_flat` walks every position per Q head, quadratic in the
    prompt; the Mamba-2 scan is linear).
  - Agents: the slots run one after the other (`runner.mm` Runner::forward) and there is no drafter: per agent 1/N of
    one agent, together within 10 % of one agent; a drop beyond 10 % is read against page-ins in the load log.
  - Decision rule: a point outside its range is a finding with the load log beside it.
- **Correctness first** (before this run, `tona-check` against `cpu/ref_nemotron_h.cpp`): real model 45 of 45 steps
  top-1 equal, worst relative deviation 3.20e-07; mini model 213 of 213; widths bit-identical with 1 and 2 slots; prefill
  cuts byte-equal (checks in the pull request).
- **Active tooling**: `ab_load.LoadLog` per start (own and other CPU, GPU share, swap-ins, page-ins, backup share);
  no profiler, no diagnostics, no `TONA_*` variable except `TONA_SEQS`; port 8675. The background backup was stopped
  before the run and is restarted after it.

## Result (2026-11-27 06:16 to 09:19)

Quiet check before (06:16:11): do not measure, other programs 25.3 % of all CPU threads, load average 7.1; the machine
was quieted once (the background backup stopped) and measured anyway, as the project's rule for an unattended run
says. After (09:19:36): ok. Load per start (ab_load sums): other programs 72 to 114 % of one core during the 4K and 16K
starts up to 16K×2, 8 to 15 % from 16K×4 on; our server 83 to 93 % of the GPU's time; swap-ins at most 132 MB, page-ins
at most 10.6 GB (64K×2); the backup started again by its own schedule during 64K×1 and 64K×2 (share 0.66 and 0.31 of
the start). The decode rates did not move with the other load (16K×1: 17.2 to 17.4 tok/s at 110 % and at 9 % other
CPU). Test conditions, server logs and raw requests in `2026-11-27-mac-bolt-anchors-logs/` (the smoke test as
`smoke*`). Decode from rounds 1 to 4 (prompt reused), prefill from round 0. No drafter: 1.00 tokens per pass.

| Context | Agents | Prompt tokens | Decode per agent (tok/s) | Decode together | Prefill (tok/s) | Starts × rounds | Plan |
|---|---|---|---|---|---|---|---|
| 4K (smoke) | 1 | 3,377 | 20.9 (20.8 to 21.0) | 20.9 | 112.0 (one value) | 1 × 2 | basis of the plan |
| 16K | 1 | 15,546 | **17.3** (17.2 to 17.4) | 17.3 | **116.5** (116.4 to 116.6) | 3 × 4 | as planned (9 to 18; 90 to 200) |
| 16K | 2 | 15,206 each | **8.7** (8.66 to 8.73) | **17.4** (17.3 to 17.5) | 115.4 (115.3 to 115.4) | 2 × 4 | as planned (together within 10 % of one agent) |
| 16K | 4 | about 15,370 each | **4.26** (4.24 to 4.28) | **17.0** (16.9 to 17.1) | 113.9 (113.8 to 113.9) | 2 × 4 | as planned |
| 64K | 1 | 64,883 | **10.0** (10.02 to 10.06) | 10.0 | **57.3** (57.3, both starts) | 2 × 4 | as planned (7 to 15; 50 to 150) |
| 64K | 2 | 64,320 each | **5.09** (5.08 to 5.09) | **10.2** (10.16 to 10.17) | 56.9 (one value) | 1 × 4 | as planned |
| 128K | 1 | about 130,500 | none | none | none: the request ran out of the client's 1 h deadline | 1 × 0 | **failed** (30 to 120) |

Spread is at most 1.0 % around the median everywhere.

Read against the plan:

- **128K×1 failed on time, not on memory.** The prefill of the 130,500-token prompt had not ended when
  `scripts/ab_server.py` gave up after 3,600 s (request 08:19, timeout 09:19; the server log has no error). Time per
  prefill token: 8.58 ms over a 15,546-token prompt (mean position 7.8K), 17.45 ms over 64,883 (mean 32.4K): about
  5.8 ms plus 0.36 ms per 1,000 positions of mean depth. At 128K (mean 65K) that is about 29 ms per token, about
  34 tok/s and 64 minutes for the prompt: over the deadline, within the plan's range of the rate. The quadratic term
  is the prefill attention (`attend_flat` walks every position per Q head and token; the Mamba-2 scan is linear).
  Next step: a tiled prefill attention that reads each K and V row once for a tile of tokens and the 16 Q heads of
  its KV head; with it the 128K point is measured again.
- **Decode attention reads at about 19 GB/s.** Time per decode token: 47.9 ms at 3,377 positions, 57.8 at 15,546,
  99.8 at 64,883: 0.81 to 0.85 ms per 1,000 positions, twice the plan's 0.4. One position is 16 KiB of f32 K and V over
  the 8 attention layers, so the decode attention (`attend_dpart_plain`, `attend_djoin_plain`, `kernels/dense.metal`)
  reads it at about 19 GB/s. It runs a threadgroup per (part, Q head), so each of the 16 Q heads of a KV head reads
  that head's rows again (Ornith, 8 Q heads per KV head, reached 40 GB/s with the same kernel). Next step: one
  threadgroup per (part, KV head) for all its Q heads; the ceiling at 64K is then about 45 + 64.9 × 0.05 = 48 ms,
  about 21 tok/s, against 10.0 now.
- **The weights cost about 45 ms per token** (47.9 ms at 3,377 positions minus 2.8 ms of attention) for about 4.8 GB:
  about 107 GB/s, a third of the 334 GB/s the GPU reads (`2026-11-11` bandwidth row in BENCHMARKS.md). The Mamba-2
  projections are half of it (2.47 GB NVFP4); their mat-vec decodes 8 weights per call with two table reads, the place
  to look next for decode.
- **Agents**: together equals one agent within 2 % at 16K (17.0 to 17.4 against 17.3) and 64K (10.2 against 10.0); the
  slots run one after the other and there is no drafter, as planned. The page-ins of 64K×2 (10.6 GB) left no mark on its
  rates.
