# Bolt offloaded on a fast CPU with PCIe 4.0 x16: copy or compute the expert misses (RTX 4090, 2026-11-30)

Shared cloud VM (RTX 4090 24 GB, PCIe 4.0 x16, i7-14700KF 8P + 12E cores without AVX-512 (`-DTONA_PORTABLE_X86=ON`), 49 GiB
RAM, quiet, load 0.2). Build `67928d0c`. Raw data `work/results/rtx4090vm/2026-11-30-persistent/offload*.txt`
(ignored folder). The case the PCIe 4.0 x8 and EPYC hosts of `2026-11-29-cuda-5060ti-bolt-dflash.md` could not test.

## Plan

**Question.** `TONA_CUDA_CPU_KEEP` (misses per layer left on the CPU, the rest promoted by a PCIe copy; -1 never
promotes, 0 promotes all) defaults to 0 when the experts are pinned, from the 5060 Ti / EPYC measurement (copy 0.1 ms,
CPU compute 0.3 ms per expert). Is that the faster setting on this host? The startup choice from measured CPU time
against copy time that the ticket mentions is not in this tree (`nh_seq.cu` only has the static rule); the default is
what "auto" means here. The Qwen offload path (`offload.cu`) has no such setting and always computes misses on the CPU.

**Scope.** Bolt with `TONA_VRAM_GB=14` (about 85 % expert hits, 52 to 65 misses per token over all layers),
`tona-bolt-bench --prompt 512 --ctx 2048 --gen 64 --widths 1,4,8`; CPU_KEEP -1, 0, 2, 4 (3 rounds), then 0, 3, 4, 6, 8 (3
rounds, one process per run); `--check-widths 2,4,8` with keep 4, `TONA_DETERMINISTIC=1`. Expectation: with a CPU 2 to 3
times faster per core than the EPYC and a link twice as wide, compute and copy both get faster; the setting that wins
is open, tolerance 5 %.

## Result (ms per pass; three rounds in order; default = keep 0)

| keep | width 1 | width 4 | width 8 |
|---:|---|---|---|
| 0 (default) | 11.53, 11.53, 11.53 | 19.04, 19.01, 19.04 | 29.41, 29.35, 29.37 |
| 4 | 10.62, 10.69, 10.50 | 17.42, 17.15, 17.12 | 26.46, 26.31, 26.20 |
| 8 | 10.73, 10.73, 10.91 | 19.55, 16.47, 16.33 | 24.06, 24.30, 24.50 |
| -1 (all misses on the CPU) | 10.95, 10.86, (402) | (98), 16.54, (105) | (591), 24.83, 25.06 |
| 3 | (39), 10.67, 10.51 | (524), 17.77, 17.63 | (585), 27.72, 27.65 |
| 6 | 10.73, 10.74, 10.76 | (390), 16.62, (534) | (591), 25.27, (135) |

Numbers in brackets are outliers: single runs, mostly the first run after another setting, 40 to 590 ms per pass
(hundreds of milliseconds at 40 layers means a CPU thread stalled in every layer). Bits: `--check-widths 2,4,8` with keep
4: 0 differ (placement-invariant combine).

**Finding.** The default (keep 0, copy every miss) is the slowest stable setting on this host: keep 8 or -1 are
-7 % at width 1, -14 % at width 4 and -17 % at width 8 (10.7, 16.4, 24.3 ms against 11.53, 19.04, 29.4). The CPU computes a
miss faster than the PCIe 4.0 x16 copy here, the opposite of the 5060 Ti / EPYC finding. The static rule is therefore
wrong on this host. Settings that compute on the CPU show outliers (cause not isolated: a shared VM with CPU steal is
one candidate, a cold start of the CPU path another; nothing measured), the copy path never did (9 of 9 runs equal to
0.05 ms). A startup rule that measures the CPU expert time against the copy time must also look at that variance.

**Open for the maintainers.** Implement the measured startup choice (CPU time per expert and copy time per expert, both
timed in the first passes) with a fallback to the copy path when a pass exceeds, say, 3 times the median; Coder (55 GB)
and Ornith offloaded were not run (Ornith fits resident; its offload path has no keep setting).
