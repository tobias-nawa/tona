# Measurement policy: which runs, how many, how large

A fixed recipe per kind of change. Refines rule 2 of [AGENTS.md](../../AGENTS.md); checks: [verification.md](verification.md);
quality checks: [backends/README.md](../backends/README.md#checks). Every measurement file opens with `tools/hw_report.py` and
`tools/quiet_check.py` before and after; measure only on a quiet machine
([optimize-for-your-hardware.md](optimize-for-your-hardware.md)).

## Principles

1. **Plan first:** recipes, expectation with tolerance and source, active tooling; say why a run deviates.
2. **Size every run from its decision, before it is queued** (section [Size of a run](#size-of-a-run)): a `--ctx` cost
   shows with a short prompt, an attention cost needs a long one.
3. **Deterministic counters before rates** (expert hit rate, MB reloaded, pinned GB, kernel time per pass); a tok/s rate
   confirms.
4. **Cheapest recipe first, stop at the first failure.**
5. **The big model where scale matters** (long context, memory pressure, long sessions).
6. **One GPU block per change** (`TONA_GPU_LOCK`, default `work/gpu.lock`).
7. **Sums, no program names** (available RAM and VRAM, desktop VRAM, swap, load, CPU and GPU share);
   `tools/gates/measurement_privacy.py` rejects a `"top"` field in `research/measurements/*.jsonl`.
8. **A measured gain is never dropped at the first try** (section [Before a gain is dropped](#before-a-gain-is-dropped)),
   however small and also when it misses the keep threshold of the plan.
9. **Stages, read after each:** a run longer than about 30 minutes is split into stages of 10 to 30 minutes; the plan
   names each stage's question and its stop or adjust rule. After a stage, read the results and fix what they show (a
   scoring error, a knob, a bug) before the next stage is queued, so a long run is never redone for a small change.
10. **Build first:** do not measure code that is about to be rebuilt heavily, unless its numbers are a baseline that
    cannot be recreated later; build, then measure the new version.
11. **Check a score before reading it:** an automatic quality score (string or needle match, a single judge) is
    compared with blind judgment on a sample first (two judges, arms hidden, agreement as kappa per class). A score
    that disagrees is fixed or replaced before any result from it is reported.
12. **Small gains above spread count:** there is no arbitrary minimum-gain bar (such as 5%); steady 1% to 2% wins above
    measurement spread add up. State any trade-off openly with its numbers.
13. **Verify before claiming a root cause:** check code, logs, or counters before stating an explanation. Label any
    unverified hypothesis explicitly as unchecked and name the check.
14. **Coding and agentic evaluations:** apply the checklist in
    [71-agentic-eval-methodology.md](../../research/71-agentic-eval-methodology.md) before queuing a run (pass every
    sampling parameter explicitly to each engine so hidden server defaults cannot skew arms, choose thinking mode from
    the model card, and never label `passed2` as `pass@2`).

## Models

| Model | Path | Use |
|---|---|---|
| big | `work/models/coder-iq1_m/` (58.4 GB, `toolchain/models.toml`; drafters in `work/models/draft/`) | every recipe unless it names tiny |
| tiny | `work/models/mini/` ([testing.md](testing.md#the-mini-model); `GOLDEN_MODEL=mini`) | determinism, host logic, stash and restore, prompt cache, API, stress; never speed or quality |

For host code (C2, C3) run R3 on tiny first (about 48 s); R3 on big still decides.

## Workloads

Named workloads of `scripts/ab.py`; prompts from `scripts/make_corpus.py` (one commit) and `scripts/bench-set.py`.

| Name | Requests | Prompt | Decode | Server `--ctx` | Measures |
|---|---|---|---|---|---|
| `short` | 2: summarize code, write a unit test | 2K tokens each | 400 | 140000 | decode tok/s, expert cache hits/misses per request |
| `ctx` | `short`, once per context | 2K | 400 | 140000 and 262144 (service default) | `--ctx`-dependent costs: buffers, pinning, slots |
| `mid` | 1: summarize code | 30K | 200 | 140000 | prefill tok/s at full groups, decode after |
| `long` | 1: summarize code | 130K | 200 | 140000 | prefill and decode where attention dominates; bit-exact SHA |
| `set` | 14: 11 code, 3 text | bench-set | up to 400 | 32768 | decode of the production path (MTP drafter) |
| `prose` | 2: explain a slice of the prose corpus (`scripts/make_prose_corpus.py`) | 2K and 16K | 400 | 32768 | Bolt: prefill of new text, decode of prose |
| `longdoc` | 1: report on a long document | 65536 | 200 | 98304 | long-document prefill and decode (Bolt: attention in 8 layers) |
| `huge` | 1 each: summarize code | 512K and 1M | 200 | 1048576, `TONA_SEQS=1` | prefill and decode past 262K |

## Recipes

| Recipe | Model | What runs | Rounds |
|---|---|---|---|
| R0 gates | none | `just lint` | 1 |
| R1 unit | none | `just test` | 1 |
| R2 kernels | none | `scripts/isa-diff.py <base build> <your build>`: `all kernels identical` | 1 |
| R3 golden | big | `scripts/gpu-status.sh`: the checks `tools/select_checks.py` names (all five when undecided) | 1 |
| R4 bit-exact | big | `scripts/ab.py` with `TONA_DETERMINISTIC=1`, `mid` and `long`; SHAs equal `bench/sha.toml` | 1 |
| R5 speed | big | `scripts/ab.py`, workloads below, base against yours | `ab.py` decides |
| R6 quality | big | [backends/README.md](../backends/README.md#checks): Δ-NLL, top-1, task benchmark when the rule says | as there |
| R7 long context | big | `scripts/ab.py` workload `huge`; `bench/needle --hard` at the targeted lengths, one text each | 1 per arm |
| R8 pressure | big | 20 requests, 10 under page-cache pressure, `TONA_DIAG=1`: `scripts/r8_pressure.py --build <build> --pressure-files '<glob of big unused files>'` (RAM only, capped, port 8091) | 1; a second only if the first misses the expectation |

Compare memory policies (`TONA_PRIORITY`) interleaved per pair, never one series after the other: `r8_pressure.py --policies work,balanced --pairs 20` (`--sequential` warns). Two sequential series showed 2 to 4 times the evicted time for one policy that the interleaved series did not reproduce ([2026-11-29-pr45-long-context.md](../../research/measurements/2026-11-29-pr45-long-context.md)).

| The change affects | R5 workloads |
|---|---|
| decode, no attention change | `short`, `set` |
| decode with attention, KV or indexer | `short`, `long`, `set` |
| prefill | `mid`; plus `long` for attention or indexer |
| allocation depending on `--ctx` | `ctx` |

## Classes of change

`tools/select_checks.py` names the class; when undecided the higher class applies.

| Class | What changed | Recipes |
|---|---|---|
| C0 | docs, `research/`, comments, `*.md` | R0 |
| C1 | `scripts/`, `tools/`, `bench/` feeding no golden check | R0, R1 |
| C2 | host code off the hot path (API parsing, installer, updater, CLI) | R0, R1, R3 |
| C3 | host code on the hot path (generator, scheduler, stash, prompt cache, memory planning, pinning) | R0, R1, R3, R5; R4 when stash or prompt cache changed |
| C4 | device-code refactor, no number change | R0, R2; kernels not identical: as C5 |
| C5 | device code that changes machine code | R0, R1, R3, R4, R5 |
| C6 | numbers change on purpose | R0, R1, R6, R5, then R3 with re-recorded references |
| C7 | long context (limits, RoPE/YaRN, indexer, top-k, KV layout, `TONA_SEQS`, past 262K) | C5 or C6, plus R7 |
| C8 | stability (stalls, memory pressure, host memory type, time limits, recovery) | C3, plus R8 on the final build |

## How many rounds

**Rates (tok/s):** `scripts/ab.py` alternates the builds and stops when every rate is decided (faster, slower, equal
within the 0.5% margin; a stability fix may cost up to 2%). With known noise (`bench/noise.toml`) one round may decide
if it lies inside the plan's expectation; otherwise 2 to 6 rounds; "undecided" after six is reported. Details:
[testing.md](testing.md#speed-comparison-scriptsabpy).

**Counts (slow requests, faults, aborts):** zero events in *n* trials bound the rate below 3/*n* at 95% (0 in 20: below
15%; 0 in 40: 7.5%; 0 in 100: 3%). To show a fix lowers a rate from *p*₀ to *p*₁, state *n* in the plan so the
expected counts differ clearly. A rate near 1% is not hunted with repetitions; `TONA_DIAG=1` and scale runs catch it.

## Size of a run

Every plan carries a size block before the run is queued, also for generation runs, evaluations, sweeps and chains:

1. **Question and decision:** what the run decides, and what happens for each possible result.
2. **Smallest size that decides it, with the arithmetic:** samples, tokens, rounds or prompts, from the effect that
   matters and the spread (for example: a mean with sd *s* over *n* samples has an interval of about ±2*s*/√*n*; zero
   failures in *n* trials bound the rate below 3/*n*).
3. **Cost:** GPU or machine time of that size.
4. **Stop rule:** what ends the run early, checked about every minute by the script or its watcher: the proof is there,
   the proof can no longer come, or the first error. A run does not go on to its planned size after its question is
   answered.

Rules:

- A size that cannot reach the decision is not run at that size: change the method (a proof, a unit test, a counter)
  or the question.
- A size larger than the arithmetic needs is cut, or the plan names the reason.
- Who queues or reviews a run checks the size block, including runs planned by someone else or by an agent; a number
  is not passed on unchecked.

## First-request warm-up

HIP warms the server up after the load (`server/warm_up.h`); CUDA and Metal do not, because nobody has measured whether
their first request pays a one-time start. Same build in both arms, warm-up off against on, with no discarded request
in between, so the first request of every start is the measured one:

```sh
scripts/ab.py --a engine --b engine --a-env TONA_WARMUP=0 --b-env TONA_WARMUP=1 \
    --workload server --targets 2000:200 --start-warmup off --round-warmup off --no-warmup \
    --primary prefill --margin 2 --expect 'prefill:+0..+25%' --expect 'decode:-1..+1%' \
    --expect-source 'first request against later requests on HIP, 2026-12-01-coder-prefill-states.md' \
    --why-size 'one 2K prompt per start shows the cold start of the first request; 200 tokens check decode'
```

Run it on the backend's own hardware and its recommended model (`--model`). If B prefills faster than A beyond the 2% margin, the backend pays a start: add its registry name to `kWarmUpBackends` in
`engine/server/warm_up_text.cpp`, and a model of the backend alone can instead return true from
`Backend::needs_warm_up()`. If the arms are equal, record that in the measurement file and leave the list as it is.

## Document reading on arm64 (NEON GEMM)

MinerU's vision encoder and the CPU audio models run `gemm_f16_blocked` / `gemm_f32_blocked`. On arm64 they use the NEON
kernels in `engine/cpu/ops/gemm_neon.cpp`, which keep the summation order of the AVX2 and AVX-512 kernels. Metal does
not serve these models, so a Mac reads documents on the CPU. Bit identity first, then speed, on the Mac:

```sh
ctest --test-dir work/build/engine -R "gemm_neon|gemm_dot|audio_ops" --output-on-failure
```

Speed is seconds per page of one run of `bench/ocr/run.py` over the same page set, before (a build of `main`) and after
(this branch), 3 runs each, alternating, with the machine quiet (`tools/quiet_check.py` before and after). Prefill and
decode rates do not apply: the unit is wall seconds per page, split into vision encoder and text decode if the run
prints them.

| Criterion | Rule |
|---|---|
| Pass | transcripts byte-identical between the builds, and seconds per page lower by more than the spread of the 3 runs |
| Expected | ceiling about 0.8 TFLOPS fp32 NEON on 8 performance cores of an M1 Max (Firestorm core about 102 GFLOPS); the scalar path is far below it, so several times faster is plausible and unmeasured |
| Drop | any transcript differs (bit identity broken), or no gain beyond the spread after the cause is measured (tile sizes `kMr`, `kNr`, `kBlockBytes`) |

## Before a gain is dropped

A change that measured any gain (or a gain on some widths, workloads or rates and none on others) is dropped only after
all four steps, done in this order and recorded in the measurement file:

1. **Cause measured:** why the gain is small or missing where it is missing (profiler, counters, a targeted run), not
   guessed.
2. **Cost attacked:** at least one variant that removes the measured cause (for example a different synchronization,
   a larger cut, a different block shape), measured like the first.
3. **Fresh search:** papers, PRs and issues for this exact pattern (`tools/papers/scan.py`,
   [research/papers.md](../../research/papers.md)), with date, topics and window.
4. **Drop record:** "not taken because X (measured); cause Y; tried Z with result W; searched on DATE (topics, window):
   found V / nothing new".

The plan's keep threshold decides only after these steps. Who reviews a change checks that a dropped gain has its drop
record; a drop without one is sent back.

## Lookback sessions

The computed tokens of an agent session follow the number of steps the agent takes, so two runs with the same settings
differ by 30% or more. Compare `scripts/lookback_excess.py` per run directory (server log plus `dump/*.json` of the
requests): `excess` is what was computed again beyond the new client text (`excess_client` after the client's own
compaction, `excess_engine` after our batches), and `ttft_per_req` is the seconds to the first token per request.
`refused` counts requests the server refused (prompt longer than the window; their dumps are left out, paired by size
and time, and the script stops when that pairing is not unique), `summaries`, `summary_gen` and `summary_gen_s` are the
client's own compaction requests and the tokens and seconds they generated, and `busy_s` is the prefill plus generation
seconds of the session. Report n runs per arm.

## Scale run

At least every three days and before every release, on `main`, with a plan. Recipes: all five golden checks (prefill
with `GOLDEN_PROMPT_NB=1`, 359 s), R4, R5 with `set` and the curve `mid`, `long`, `huge` (one build), R7 needle at 128K
and 1M, R8, and the peaks at the service default context (host RSS, GTT, VRAM, pinned GB). Expectation: the previous
scale run with tolerances; every number outside gets an issue. File: `research/measurements/<date>-scale-run.md` and a
row file `research/measurements/<date>-scale-run.row.md` (`date`, `question`, `setup`, `result`, `file`); run
`just benchmarks` (or `python3 tools/gates/benchmarks.py`) to regenerate `BENCHMARKS.md`.

## Before a release

The scale run, R6 on the release candidate, and three runs of every number the README publishes, with spread.
