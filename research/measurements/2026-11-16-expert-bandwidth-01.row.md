date: 2026-11-16
question: Which expert quant type and pass width is furthest from the 315 GB/s limit in the verify pass, and why (#160)?
setup: `tona-hip-gen --batch-bench 400` widths 1, 2, 4, 8, 3 rounds, `TONA_MEGA_PROF` with per-layer steps and exact expert counts (default plan and `TONA_PLAN=cpu`), plus `tona-hip-wide-probe --abl` ablation of the row loop per type (2 runs)
result: experts read at 55 to 65 % of the ceiling (plan cpu, verify passes: gate_up 201 / 207 / 217 / 192 GB/s, down 197 / 191 / 192 / 171 at W = 1 / 2 / 4 / 8); worst Q2_0 down 97 GB/s at W = 8, largest gap IQ4_NL down 2.6 ms at W = 8; GPU-direct PCIe reads cost 0.5 / 1.0 / 2.1 ms (W = 1 / 4 / 8); probe: grid-type decode removes 35 to 43 % of the loads-only rate at nb = 1, x reads from LDS another 40 % at nb = 4; no code change
file: research/measurements/2026-11-16-expert-bandwidth.md
