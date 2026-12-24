# CUDA KV cache: int8 rows and the split (plan, not yet measured)

Status: kernels, plans and tests are written. The split and plan code builds with nvcc 13.5.37 (the version pinned in
`scripts/ci-linux-cuda-toolchain.sh`) for `sm_80`, `sm_86`, `sm_89` and `sm_120` without warnings; the int8 code passes the
clang CUDA front end for `sm_89`. Nothing ran on a card. Run `scripts/cuda-kv-split-check.sh full` (one session, steps below), then replace this plan
block with the results, the `tools/hw_report.py` and `tools/quiet_check.py` output before and after, and add the rows to
[BENCHMARKS.md](../../BENCHMARKS.md).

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

## Design numbers (Ornith, 10 attention layers plus the MTP layer, 262,144 cells, split forced)

Cells of every attention layer that stay in VRAM, from the planner (`plan_offload_vram_split` with the Ornith weight sizes of
`test_cuda_kv_plan`; card size less 200 MiB; policy 128,000 cells and 13.5% of the free VRAM). The MTP cache stays F16.

| Card (GB) | F16 rows (2,048 B per layer) | int8 rows (1,152 B per layer) |
|---|---|---|
| 8 | 49,920 | 88,576 |
| 10 | 64,000 | 113,920 |
| 12 | 78,080 | 128,000 |
| 16 | 106,496 | 128,000 |
| 24 | 128,000 | 128,000 |

Cold cells per token: 48K cold cells read 1.0 GB in F16 and 0.55 GB in int8 (1.78 times less on the link and in pinned RAM).
With `auto` (default) a cache that fits whole is not split; the format applies to it as well.

## Decision rules (written before any run)

Default format is int8 for the three models if every rule below holds; a model that fails R1 or R2 keeps F16 by its own
default in its backend (`kv_options_from_env(dev, false)`), the others stay int8.

- **R1 quality** (`tona-prefill-ab` for Ornith, Bolt and the Coder; `tona-width-nll --prefill --seq` for Inkling and Ministral, which keeps one backend resident and scores the prefill and a 256-token tail, A = F16 cache, B = int8 cache: a prefill of 16,384 tokens in one call, then 10,000 teacher-forced
  tokens one at a time, on code and English; 3,000 and 5,000 on the German set, `scripts/nll-compare.py`, rule of `docs/backends/README.md#checks` item 2 on the mean of -log p of B minus A, per
  text): upper end of the 95% interval below 0.01 nats passes; mean below 0.01 with the upper end above is undecided, then
  `scripts/bench-effort.py medium` once on both formats and the model passes if the score is within the 1 to 2 of 46 that
  the reference varies; a mean at or above 0.01 fails. All three texts must pass. KL and top-1 are reported. The German set is
  the 10 pages of the handbook fixtures (about 9,000 tokens), so its interval is wider.
- **R1b correctness** (`tona-check` against the CPU reference, 32 steps): the F16 cache must be at its recorded deviation; the
  int8 cache is judged by R1, not by the tolerance of the F16 check, because the CPU reference keeps K and V in F16.
- **R2 speed** (decode, `scripts/ab.py --workload ctx`, 12 rounds at most, alternating): at 2K and 16K (cache whole in VRAM)
  int8 is within 2% of F16 or faster; the dequantize on load must not cost more than 2% (stability allowance). At 64K
  (split at 16K cells) int8 is faster than F16, expectation 1.3 to 1.78 times the cold-read time saved; if it is not faster
  the cold read is not the limit and F16 stays for the split case.
- **R3 split cost**: unchanged rule of the table below, with the int8 row sizes.
- **R4 always against auto** at 65,536 with int8: decide the default of `TONA_KV_SPLIT` by decode; `auto` stays unless
  `always` wins by 3% or more at 2K and 16K.
- A model that passes R1 but is slower than F16 by more than 2% at 2K or 16K gets int8 for the split case only (format chosen
  per plan: F16 when the whole cache fits); that variant is a separate change and its own measurement.

## Steps, expectation, criteria

| Step | Size | Expectation | Pass | Drop |
|---|---|---|---|---|
| Kernel identity (`test_cuda_kv_split`, `_q4`) | split at 37, 1000, 1024, 4093 cells; decode, prefill, write | bit-equal | all equal | any difference |
| int8 kernels (`test_cuda_kv_int8`, `_state`) | the same split points; all read paths, both write kernels, snapshot, restore, copy, other format refused | halves paths equal the F16 cache of the oracle values bit for bit, float paths within 2e-3, split equals whole bit for bit, write kernels equal the oracle rows | all equal | any difference |
| Golden identity, split forced at 2K and 16K cells against whole | Coder, base and reuse cases | byte-equal | equal | any difference |
| Fitting context, auto against off | 32K, 12 rounds at most | no change | equal within the margin of `ab.py` | slower than the margin |
| Cold cost | 64K context, 16K cells hot, 48K cold | cold read per token = cold cells x row / link rate: Ornith 48K x 20,480 B (10 layers) = 1.0 GB, about 50 ms at 20 GB/s (PCIe 4.0 x16), about 3 times that on PCIe 3.0 x8 | measured within 1.5 times the estimate | more than 2 times: stage tiles with `cp.async`, then re-measure |
| Always against auto | 262,144, 16 GB and 24 GB cards | auto unchanged; always frees VRAM for slots | decide the default by decode at 4K and 64K | keep auto |
| RSS after load | forced split | grows by the cold bytes (cudaHostAlloc commits pages) | within 5% of `kv_cold_bytes` | counts against the RAM budget as is |

Inkling 2 Mini and Ministral 3 use the same row and the same function (`engine/models/kv_int8.h`); their kernel tests
(`test_cuda_ik_attn`, `test_cuda_ik_tile`, `test_cuda_ministral3_kv8`), plans (`test_inkling_*`) and R1 to R2 apply to them with
`TONA_INKLING_KV` and `TONA_MINISTRAL_KV` as the format variable; their plans for context 262,144 are read from the server log
(`tools/kv_session_probe.py probe`) in both formats. The device rounding of ties is a test of its own
(`test_cuda_kv_int8`, ties and the values next to them against the host).

## Session on the rented card

`scripts/cuda-kv-split-check.sh full` runs everything in one session and asks nothing. Results are in `work/rental-kv`
(`table.md`, `steps.tsv`, `logs/`, `probe/`, `quality/`, `setup.json`); a second start skips passed steps and repeats failed
ones, a step whose earlier step failed is blocked, and a step ends as FAILED at three times its planned minutes (`table.md`
shows the last 30 log lines of every failed step). A crash, a hang or a full disk in one model never ends the session: the next
model starts, and files of finished models are deleted when a download needs the room.
Order, what could stop the release first (correctness, then context, then quality, speed last) (minutes are estimates, the script prints the measured ones and the disk change per step):

| Group | Steps | Minutes | Disk (GB) |
|---|---|---|---|
| Environment, configure | hardware report, quiet check, CMake | 2 | 1 |
| Build | plan and kernel tests (30), engine tools (15) | 45 | 15 |
| Plans and host tests | seven tests without GPU work | 7 | 0 |
| Kernels | split (Ornith, Bolt, Coder), int8, state, Inkling, Ministral | 13 | 0 |
| Mini models | `tools/backend_mini_check.py --backend cuda`: all minis, the two tie models, Bienenelfe | 10 | 1 |
| Setup | `tona setup --dry-run --json` | 1 | 0 |
| Ministral, Inkling | download (20 each), CPU reference (10), disconnect step (8, Inkling), two plans (5 each), setup against the engine log (1), quality gate (25) | 130 | 21 |
| Ornith, Bolt | the same | 130 | 45 |
| Coder | the same, plus the drafter | 75 | 59 |
| Golden identity | whole record, split at 2K and 16K cells | 48 | 1 |
| Speed | seven `scripts/ab.py` runs | 100 | 0 |

About 9 hours and 150 GB for the whole list on a card of 16 GB; the session needs about 64 GB of host RAM for the Coder.
`quick` stops after the setup step (about 1 hour, 15 GB). The comparison of setup and engine checks the backend name, the
VRAM budget of the setup against the VRAM the engine uses, and that the engine plans at least the context the setup offers.

Disconnect step (`tools/kv_session_probe.py abort`, Inkling, Ornith and Coder; `KVRENT_ABORT_MODELS` changes the list): a client
sends a streamed request with a prompt of about 60,000 tokens (counted by `/v1/messages/count_tokens`) and closes the connection
5 s later; the result is the seconds until the server answers the next short request, next to the same request on an idle
server. Expectation: the server drops the prompt at the disconnect, so the next answer comes within one prefill chunk of the
disconnect; a value near the full prefill time means the server keeps working for the client that left.

Cards and host: one 16 GB card of Ada or Blackwell class (`sm_89` or `sm_120`) is the case that matters; a 24 GB card is
needed only for always against auto. At least 64 GB of host RAM for `full`. Expected run time (estimate, not measured): see the session table. Windows (WDDM) limits of mapped pinned memory are not covered: run `quick` there.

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
