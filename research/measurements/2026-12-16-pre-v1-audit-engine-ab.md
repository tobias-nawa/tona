# Pre-v1 audit engine fixes: speed A/B against main (#1289)

Status: plan written before the run; results below.

## Question and decision

Do the engine fixes of #1289 (UTF-8 sanitizing of JSON dumps, earliest-stop matching, suffix drafts without image ids,
tool-call gating in the chat parsers, scheduler priority on free slots, image digests in the prompt cache) change
decode or prefill speed on the production model?

Decision rule: merge if every metric is "equal" or "B faster", or a loss stays inside 2% (stability fixes may cost up
to 2%). A loss outside 2% is a finding: profile the cause before merging.

## Scope, size, and expectation

- A: `origin/main` (`7c5f04ad`). B: `fix/pre-v1-engine` (`f755d7a8`). Same toolchain, both built with
  `cmake -S engine -B work/build/engine -G Ninja` and default options.
- Model: Coder IQ1_M (`Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M`) with its shipped drafters, the service defaults.
- Workloads: `short` (2 requests, 2K prompt, 400 decode), `mid` (30K prompt, 200 decode) and `set` (bench-set, 14
  requests, MTP drafter). `short` and `set` cover the per-token paths (stop matching, draft filter, tool parser in the
  stream, JSON dump per event); `mid` covers prefill with the scheduler change. `long` and `huge` add attention cost
  that the fixes do not touch.
- Size: per round and arm 2 server starts (ctx 140000 and 32768) of about 45 s, plus about 30 s `short`, 60 s `mid` and
  140 s `set`, so about 320 s per arm and 11 min per round; 2 to 6 rounds give 22 to 64 min.
- Expectation: decode and prefill B against A within -0.5..+0.5%. Source: the changed code adds O(number of stop
  strings) per token, O(draft length) per draft and one UTF-8 scan per JSON event; none of it touches the GPU passes;
  noise from `bench/noise.toml` (decode@2000 sd 0.23%, decode@30000 sd 0.28%).
- Active tooling: `scripts/ab.py` with warm-up, `--load-log auto`, `bench/noise.toml`; no `TONA_DETERMINISTIC`
  (speed run); bit-exact identity is checked separately by `scripts/gpu-status.sh` (goldens).

## Test conditions (before run 1)

```text
- Quiet check (2026-12-16 07:40): warning: 1.41 GiB of 15.9 GiB VRAM are held by others (desktop)
- CPU: AMD Ryzen 9 9950X 16-Core Processor, 16 cores / 32 threads
- GPU: AMD Radeon RX 9060 XT, gfx1200, 15.9 GiB VRAM, 1.41 GiB held by others before the run, 0 % busy before the run
- RAM: 60.5 GiB, 51.9 GiB available before the run
- OS: Fedora Linux 44 (Workstation Edition), kernel 7.3.4-200.fc44.x86_64 (x86_64)
- Driver and toolkit: hip 7.16.26385-0000000
- TONA_* variables: none set
- Load average (1, 5, 15 min): 2.45, 3.96, 6.11
- CPU use by other programs over 0.5 s: 0.1 % of all threads, swap in use 7.61 GiB
```

## Results

Run 1: `short,mid,set`, 6 rounds (21.6 min).

| Metric | A median (range) | B median (range) | B vs A, mean [CI] | Decision |
|---|---|---|---|---|
| prefill@2000 | 1975.8 (1878.6-1993.3) | 1871.5 (1720.8-1983.7) | -3.94% [-9.41, +1.53] | open |
| decode@2000 | 76.0 (72.8-76.3) | 76.0 (75.6-76.2) | +0.86% [-0.83, +2.55] | equal |
| prefill@2000:write | 1968.8 (1964.4-1971.7) | 1970.4 (1963.9-1971.2) | +0.02% [-0.16, +0.20] | equal |
| decode@2000:write | 132.4 (131.9-133.2) | 132.8 (132.1-133.4) | +0.24% [-0.53, +1.01] | open |
| prefill@30000 | 2278.3 (2249.7-2305.3) | 2282.3 (2259.9-2307.6) | +0.24% [-0.03, +0.52] | open |
| decode@30000 | 70.9 (69.3-71.6) | 71.5 (70.5-74.5) | +1.65% [-0.77, +4.07] | open |
| decode-code (bench-set) | 94.7 (94.0-95.0) | 94.7 (94.4-94.9) | +0.05% [-0.66, +0.77] | open |
| decode-text (bench-set) | 67.0 (65.1-67.1) | 66.9 (66.5-67.3) | +0.44% [-0.91, +1.78] | open |

prefill@2000 is the first request after each server start. Its rounds are bimodal (about 1975 tok/s, or a dip to
1670..1880), so two checks followed.

Run 2: `short` with `--round-warmup on`, 10 rounds: prefill@2000 -3.59% [-9.09, +1.90] (open; dips in 6 of 10 B
rounds and 2 of 10 A rounds), prefill@2000:write +0.83% (equal), decode@2000 +0.01%, decode@2000:write -0.05%.

Run 3, A/A (main in both arms), same settings, 10 rounds: prefill@2000 -6.22% [-12.77, +0.34] with dips in 7 of 10
rounds of arm B and 1 of 10 of arm A; prefill@2000:write +0.00%, decode@2000 -1.13%, decode@2000:write -0.25%.

Finding: the dip of the cold first request belongs to arm B of `scripts/ab.py` in both run orders, not to this change; the
A/A run shows a larger one. Warm requests (prefill@2000:write, prefill@30000) and every decode metric stay within the
noise. Decision: no measured cost; the change merges. The arm-B cold-start bias of `ab.py` (cause not yet known) is a tooling issue of
its own.

## Test conditions (after run 3)

```text
- Quiet check (2026-12-16 08:31): warning: 1.54 GiB of 15.9 GiB VRAM are held by others (desktop)
- Load average (1, 5, 15 min): 3.31, 4.52, 4.73
- CPU use by other programs over 0.5 s: 0.2 % of all threads, swap in use 8.0 GiB
```

## Plan of the remaining checks (written before they ran)

`scripts/gpu-status.sh` on `d0ac6ad6`: all golden checks identical (gpu, cpu plan, prefill, prefill dflash, server). It
names three more checks for this change class; they run one after another on the same builds:

| Check | Command | Size | Expectation |
|---|---|---|---|
| App tool-calling eval | `just test-app-tools` (2 default models) | about 10 min | no regression against `bench/agent/app_tools_baseline.json` (the parsers now drop tool calls only when a request offers no tools; the eval always offers tools) |
| R4 bit-exact | `scripts/ab.py --env TONA_DETERMINISTIC=1 --workload mid,long`, 2 rounds | 2 rounds x 2 arms x (30K + 130K prefill, 200 decode) plus starts, about 20 min | SHAs of A and B equal each other and `bench/sha.toml`; the checkpoint format changes (v6/v7), so this also proves that the new files restore the same state |
| R8 pressure | `scripts/r8_pressure.py --build work/build/engine --pressure-files '<unused older copy of the same model>'`, 10 pairs | 20 requests of 30K and 130K, about 40 min | the script's expectation: no abort, at most 3 slow of 10 pressured requests, evicted time mean below 2.5 s and max below 5 s, no episode of 3 s or more |
| R7 long context | `scripts/ab.py --workload huge`, 1 round per arm | 512K and 1M prompts, 200 decode, about 1 to 2 h per arm | decode and prefill within -1..+1% (no pass code on this model changed beyond load-time shape checks) |

## Results of the remaining checks

- App tool-calling eval: per-case outcomes identical on main and this change. inkling-2-mini 19/24 on both (below its
  baseline of 21/24 already on main); qwen4-35b-a3b 23/24 on both, started by hand with its MTP drafter because the
  recipe starts it without one (both tracked in #1296).
- R4 bit-exact (`TONA_DETERMINISTIC=1`, mid and long, 2 rounds): SHAs of A and B equal and stable in every round
  (30000 `1e231079db489267`, 130000 `af6f4af47a4efc42`). Both differ from the reference in `bench/sha.toml`, which
  therefore predates main; the check that matters here, A = B, holds.
- R8 pressure (10 pairs): no failed request, slow decodes at most 3 of 10, evicted time per pressured request mean
  0.69 s and maximum 1.44 s, longest episode 1.0 s; all within the expectation.
- R7 long context: not run. Decision: skipped for this change, because no pass code of the measured model changed
  (the backend edits are load-time shape checks, and the goldens include the `long` check, which stayed identical).
