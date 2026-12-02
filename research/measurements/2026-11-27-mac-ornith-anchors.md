# Mac: Ornith 1.5 35B-A3B on Metal, decode and prefill at 16K to 64K with 1 to 4 agents (#75)

## Plan (written before the run)

- **Scope**: `scripts/bench-anchors.py` (branch `mac/coder-anchors`, the script of
  `2026-11-26-mac-coder-anchors.md`), build of this branch, `ornith-1.5-35b-a3b` Q4_K_M (21.7 GB), no drafter (the
  embedded MTP layer is not used yet). One server start per point with `--ctx CONTEXT` and `TONA_SEQS=AGENTS`; each
  agent sends its own prompt just under the context; round 0 is the prefill, rounds 1 to 4 decode 128 tokens at depth
  with the prompt reused. Points and starts: 16K×1 (3 starts), 16K×2 (2), 16K×4 (2), 32K×1 (2, the setting the Mac
  class offers), 64K×1 (2). Expected duration 50 to 80 minutes.
- **What fits** (weights are a no-copy mapping of the file, KV f32 at 40 KiB per position, `arch/qwen35moe/pass.mm`):
  16K×1 22.4 GB, 16K×2 23.1, 16K×4 24.4, 32K×1 23.1, 64K×1 24.4 GB against the Metal working set of 26.8 GB. 64K×2
  and 128K×1 need 27.1 GB and are not run. With about 11 GB held by other programs, RAM for us is about 23 GB, so from
  16K×4 on the OS may evict pages of the mapping (read again from the SSD, no swap).
- **Expectation** (smoke test 2026-11-27 04:39, 4K×1, one start: decode 39.2 to 39.7 tok/s, prefill 429 tok/s; the
  quality run before it is no yardstick, it held two backends):
  - decode 16K×1 30 to 38 tok/s (the attention reads 0.67 GB of f32 KV per token at 16K on top of about 1.8 GB of
    weights), 32K×1 25 to 36, 64K×1 18 to 32;
  - prefill 16K 300 to 430 tok/s, 32K 250 to 400, 64K 150 to 350 (the dense attention grows with the depth);
  - agents: the slots run one after the other (`runner.mm` Runner::forward) and there is no drafter, so there is no
    draft-budget effect as in #82: per agent 1/N of one agent, together within 10 % of one agent; a drop beyond 10 %
    at 16K×4 is read as page eviction (page-ins in the load log).
  - Decision rule: a point outside its range is a finding with the load log beside it.
- **Active tooling**: `ab_load.LoadLog` per start (own and other CPU, GPU share, swap-ins, page-ins, backup share);
  no profiler, no diagnostics, no `TONA_*` variable except `TONA_SEQS`; port 8675. A background backup may run by
  its own schedule (it was restarted after the Coder anchors); its share per start is logged.

## Result (2026-11-27 04:40 to 05:29)

Quiet check before (04:40:03): warning, other programs 12.6 % of all CPU threads, load average 3.0 (the smoke test
had just ended); after (05:29:39): ok. Test conditions, server logs, raw requests and the smoke test (`smoke-*`) in
`2026-11-27-mac-ornith-anchors-logs/`. Load per start (ab_load sums): other programs 8 to 15 % of one core, our server
86 to 92 % of the GPU's time, swap-ins at most 3.2 MB, page-ins at most 2.1 GB (64K×1); a background backup ran by its
own schedule during 32K×1 and 64K×1 (share 1.0 and 0.91 of the start's time). Decode from rounds 1 to 4 (prompt
reused), prefill from round 0, as in the Coder's anchors. No drafter: 1.00 tokens per pass in every request.

| Context | Agents | Prompt tokens | Decode per agent (tok/s) | Decode together | Prefill (tok/s) | Starts × rounds | Plan |
|---|---|---|---|---|---|---|---|
| 4K (smoke) | 1 | 3,457 | 39.5 (39.2 to 39.7) | 39.5 | 429.4 (one value) | 1 × 3 | basis of the plan |
| 16K | 1 | 15,179 | **26.4** (26.0 to 26.6) | 26.4 | **281.4** (280.1 to 281.5) | 3 × 4 | **below** (30 to 38; 300 to 430) |
| 16K | 2 | about 15,200 each | **13.2** (13.2 to 13.4) | **26.1** (26.0 to 26.4) | 262.5 (262.4 to 262.6) | 2 × 4 | as planned (together within 10 % of one agent) |
| 16K | 4 | about 15,200 each | **6.6** (6.5 to 6.6) | **26.2** (26.0 to 26.3) | 254.2 (252.9 to 255.5) | 2 × 4 | as planned; no page eviction (page-ins 0.7 GB) |
| 32K | 1 | 31,837 | **18.4** (18.3 to 18.6) | 18.4 | **183.7** (183.7 to 183.8) | 2 × 4 | **below** (25 to 36; 250 to 400) |
| 64K | 1 | 64,810 | **11.4** (11.4 to 11.5) | 11.4 | **107.4** (107.4 to 107.5) | 2 × 4 | **below** (18 to 32; 150 to 350) |

Spread is small everywhere (at most 1.3 % around the median), the backup at 32K and 64K included.

Read against the plan:

- **The depth costs more than planned, and the attention is the reason.** Time per token: 25.3 ms at 3,457
  positions, 37.9 ms at 15,179, 54.3 ms at 31,837, 87.7 ms at 64,810: about 1.02 to 1.08 ms per 1,000 positions,
  constant over the range. One position is 40 KiB of f32 K and V over the 10 attention layers (`arch/qwen35moe/pass.mm`
  allocates `floats((max_ctx + 8) * nkv)` per layer), so the decode attention (`attend_dpart`, `attend_djoin` in
  `kernels/dense.metal`) reads its KV at about 40 GB/s, 12 % of the 334 GB/s the GPU reads
  (`2026-11-11` bandwidth row in BENCHMARKS.md). The ceiling at 64K with the same f32 cache at full read bandwidth is
  about 25.3 + 61.4 × 0.12 = 33 ms, about 30 tok/s; with an int8 cache, as the Coder's path keeps it, a quarter of
  the bytes on top. Next steps, in this order: a decode attention that reads at bandwidth (more positions per
  threadgroup, K and V as half4 loads), then an int8 KV cache with the quality check.
- The prefill falls with the depth for the same reason (dense causal attention over the whole prompt in
  `attend_t`): 429 → 281 → 184 → 107 tok/s.
- **Agents as planned**: without a drafter, two or four agents together decode within 1.2 % of one agent (26.1 and
  26.2 against 26.4): the slots run one after the other, each pass at the speed of one agent. This is the control for
  #82: there the drafter's shared budget, not the sequential slots alone, halved the sum.
- Memory: no swap (at most 3.2 MB swapped in), 16K×4 at 24.4 GB of the 26.8 GB working set without eviction.

## Anchors for the speed estimate

Measured on this machine (M1 Max 32 GB, 26.8 GB working set), Ornith 1.5 35B-A3B Q4_K_M without a drafter:

| Model | Context tokens | Agents | Decode per agent | Decode together | Prefill | Spread (decode) |
|---|---|---|---|---|---|---|
| ornith-1.5-35b-a3b | 16384 | 1 | 26.4 | 26.4 | 281.4 | 26.0 to 26.6 |
| ornith-1.5-35b-a3b | 16384 | 2 | 13.2 | 26.1 | 262.5 | 13.2 to 13.4 |
| ornith-1.5-35b-a3b | 16384 | 4 | 6.6 | 26.2 | 254.2 | 6.5 to 6.6 |
| ornith-1.5-35b-a3b | 32768 | 1 | 18.4 | 18.4 | 183.7 | 18.3 to 18.6 |
| ornith-1.5-35b-a3b | 65536 | 1 | 11.4 | 11.4 | 107.4 | 11.4 to 11.5 |

Not to offer on this machine: 64K×2 and 128K×1 (above the working set, not run).
