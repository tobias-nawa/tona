# CUDA KV split: plan (not yet measured)

Status: kernels and plans are written and compile for `sm_89` and `sm_120`; nothing ran on a card. Run
`scripts/cuda-kv-split-check.sh full`, then replace this plan block with the results, the `tools/hw_report.py` and
`tools/quiet_check.py` output before and after, and add the rows to [BENCHMARKS.md](../../BENCHMARKS.md).

## Question

Can CUDA hold the same context as HIP on a card with 8 to 16 GB (Ornith, Bolt, Coder), by keeping the first `hot` cells of
every attention layer in VRAM and the rest in mapped pinned RAM that the kernels read in place, at identical tokens and
no slowdown where the whole cache fits?

## State before (code)

| Item | CUDA before | HIP |
|---|---|---|
| Row of one cell, Ornith, one attention layer (K and V) | 2,048 B (F16) | 1,152 B (int8 plus F32 scale per 32 values) |
| Plan | charges `max_ctx * row` of every sequence to VRAM; no fit, no start | split always, policy 128,000 cells and 13.5% of free VRAM |
| Ornith at 262,144 cells | 5.4 GB of F16 KV on 16 GB takes the room of expert slots; fails on 8 to 12 GB | works on 8 GB |

## Design numbers (Ornith, 10 attention layers plus the MTP layer, 262,144 cells, cells in VRAM by the 13.5% rule)

| Free VRAM (GB) | HIP int8 | CUDA F16 |
|---|---|---|
| 8 | 54,784 | 19,200 |
| 12 | 101,632 | 45,568 |
| 15 | 128,000 | 65,536 |
| 22 | 128,000 | 111,616 |
| 30 | 128,000 | 128,000 |

F16 rows need 1.78 times the VRAM for the same cells and move 1.78 times the bytes per cold cell. Decision: the split
first, in F16 (bit-exact, no quality gate, gives the usable context on every card). int8 rows second, as a separate PR with
the quality gate of rule 3 (`tona-check` NLL, symmetric language set), because they change the numbers and touch every
attention kernel. Mode `TONA_KV_SPLIT=auto` (default) splits only when the whole cache does not fit, so contexts that fit
run the old path; `=1` applies the policy at every context (frees VRAM for expert slots); `=0` never splits.

## Steps, expectation, criteria

| Step | Size | Expectation | Pass | Drop |
|---|---|---|---|---|
| Kernel identity (`test_cuda_kv_split`, `_q4`) | split at 37, 1000, 1024, 4093 cells; decode, prefill, write | bit-equal | all equal | any difference |
| Golden identity, split forced at 2K and 16K cells against whole | Coder, base and reuse cases | byte-equal | equal | any difference |
| Fitting context, auto against off | 32K, 12 rounds at most | no change | equal within the margin of `ab.py` | slower than the margin |
| Cold cost | 64K context, 16K cells hot, 48K cold | cold read per token = cold cells x row / link rate: Ornith 48K x 20,480 B (10 layers) = 1.0 GB, about 50 ms at 20 GB/s (PCIe 4.0 x16), about 3 times that on PCIe 3.0 x8 | measured within 1.5 times the estimate | more than 2 times: stage tiles with `cp.async`, then re-measure |
| Always against auto | 262,144, 16 GB and 24 GB cards | auto unchanged; always frees VRAM for slots | decide the default by decode at 4K and 64K | keep auto |
| RSS after load | forced split | grows by the cold bytes (cudaHostAlloc commits pages) | within 5% of `kv_cold_bytes` | counts against the RAM budget as is |

Cards and host: one 16 GB card of Ada or Blackwell class (`sm_89` or `sm_120`) is the case that matters; a 24 GB card is
needed only for always against auto. At least 64 GB of host RAM for `full`. Expected run time: `quick` about 15 minutes
(build included), `full` about 2 hours. Windows (WDDM) limits of mapped pinned memory are not covered: run `quick` there.

## Prior art

- CUDA zero-copy (mapped pinned memory): the kernel read rate is capped by the link, not the card, and explicit copies use
  the same link ([NVIDIA forum, zero-copy bandwidth](https://forums.developer.nvidia.com/t/zero-copy-performance-problem/35132)).
  Zero-copy pays when the host data is read once and the subset is known at run time; our decode reads each cold cell once
  per token, so no staging copy is saved or lost. No published number for PCIe 4.0 or 5.0 kernel reads from pinned memory
  was found: the step above measures it.
- KV offload systems move the cache over PCIe and hide it behind compute (FlexGen), fetch only critical entries (InfiniGen,
  [arXiv 2406.19707](https://arxiv.org/pdf/2406.19707)), overlap or recompute (KVPR,
  [arXiv 2411.17089](https://arxiv.org/html/2411.17089v2)), or move attention to the CPU (NEO, FastDecode). They agree that
  PCIe is the limit once cells are cold. Tona keeps the hot prefix in VRAM and reads the cold part in place; the HIP result
  (`2026-11-20-kv-hot-head.md`) is the reference.
