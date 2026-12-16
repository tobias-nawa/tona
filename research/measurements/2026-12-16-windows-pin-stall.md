# Windows HIP: pinned host experts stall the decode (#1309)

## Plan

- **Question**: Why does decode on Windows HIP (Radeon PRO V710, `gfx1101`) run at 1 to 6 tok/s on `7f620127` when it ran at 21 to 37 tok/s on 2026-12-02 ([2026-12-02-win-rdna3-v710.md](2026-12-02-win-rdna3-v710.md))? Does turning off the pinned host experts on Windows bring it back?
- **Scope**: bisect `ee45c282..7f620127` (first-parent commits touching `engine/backends/hip`, `engine/cpu`, `engine/core`), one `tona-hip-bench` run per step; then `7f620127` with and without the fix, three setups each.
- **Workload**: `tona-hip-bench` on `Ornith-1.5-35B-Q4_K_M.gguf` (21.7 GB MoE model, 12.7 GiB VRAM), 511-token prompt, 2 warm prefill rounds, 128-token decode, 2 or 3 repeats, `--ctx 2048`, `TONA_DETERMINISTIC=1`, CPU experts on (default). About 3 minutes per run.
- **Expectation**: good commits decode at 15 tok/s or more on repeat 0; bad commits below 7 tok/s. The fix decodes within 10% of `eea06154` (last good commit) with the same generated ids hash.
- **Active tooling**: `TONA_DETERMINISTIC=1`, ROCm 7.2.1 core SDK (`amdclang++`), Windows driver `32.0.31019.6049`; single-arch `gfx1101` Release build of `tona-hip-bench`.

### Test conditions

- CPU: AMD EPYC 9V64 32-Core Processor, 6 cores / 12 threads
- GPU: AMD Radeon PRO V710 MxGPU, 12.7 GiB VRAM
- RAM: 64.0 GiB, 59.8 GiB available before the run
- OS: Windows 11, kernel 10.0.26200 (AMD64)
- Driver and toolkit: ROCm 7.2.1 core SDK, driver 32.0.31019.6049
- TONA_* variables: `TONA_DETERMINISTIC=1`, plus the variable named per row
- Load average (1, 5, 15 min): 0.0, 0.0, 0.0
- CPU use by other programs over 0.5 s: 4.4 % of all threads
- Quiet check: single-user VM with no other workload; one benchmark or build at a time. `tools/quiet_check.py` was not run per bisect step.

## Results

### Bisect (decode tok/s, repeat 0 / 1 / 2)

| Commit | Decode | Verdict |
|---|---|---|
| `ee45c282` | 21.2 / 36.9 / 37.2 | good |
| `d2115fe5` | - / - / 35.0 | good |
| `eea06154` | 17.9 / 36.0 / 36.0 | good |
| `fec8e4cc` | 1.22 / 1.30 / 1.26 | bad (first bad) |
| `78824eee` | 1.19 / 1.33 / 1.30 | bad |
| `b0650b3b` | 1.32 / 1.48 / 1.53 | bad |

Commits `4b36a37f..f42beac6` crash at start on `gfx1101` (`k_gemm_q4k<64>` missing, fixed by `b0650b3b`); those steps ran with the kernel part of `b0650b3b` applied.

Cause: `fec8e4cc` replaced the `/proc/meminfo` read in `Mega::pin_budget()` with `total_ram_bytes()` and `default_pin_budget_bytes()`. On Windows `/proc/meminfo` does not exist, so before `fec8e4cc` the budget came out negative and nothing was pinned. Since then the experts are pinned in host RAM (`hipHostMalloc` or `hipHostRegister`). The installed service sets `TONA_RAM_GB`, which pins through `pin_budget_from_limit()` too.

### Fix on `7f620127` (prefill and decode tok/s)

| Build | Setting | Prefill (3 rounds) | Decode repeat 0 / 1 | Generated ids hash |
|---|---|---|---|---|
| `7f620127` | `TONA_RAM_GB=40` (as installed) | 260 / 264 / 264 | 1.35 / 1.55 | `d3b0861e3c1d17c4` |
| `7f620127` + fix | none | 49 / 49 / 49 | 17.09 / 37.01 | `d3b0861e3c1d17c4` |
| `7f620127` + fix | `TONA_RAM_GB=40` | 49 / 49 / 49 | 19.13 / 36.93 | `d3b0861e3c1d17c4` |
| `7f620127` + fix | `TONA_PIN_GB=8` (explicit pin) | 74 / 75 / 74 | 1.13 / 3.11 | `d3b0861e3c1d17c4` |
| `7f620127` (multi-arch) | `TONA_PIN_GB=0` | - | 17.2 / 37.0 | - |

- The fix restores the decode of `eea06154` (17.9 / 36.0) and its prefill (50 tok/s); tokens are identical.
- Pinned experts make prefill 5.4 times faster (264 against 49 tok/s), but decode drops 25 to 30 times. Even 8 GB of pinned experts are enough to stall decode, and with only 0.5 experts per token read over PCIe decode stays at 1.5 tok/s, so PCIe bandwidth is not the limit. Earlier runs on `7f620127` with pins: `TONA_MEGA_YIELD_MS=10` gave 5.7 / 37.8 tok/s and `=2` gave 15.8 / 32.9 tok/s, so the GPU kernel waiting on the CPU experts only progresses when it yields.
- Decision: pin no experts on Windows by default (`pin_experts_by_default()` in `engine/backends/hip/platform/gtt.cpp`); `TONA_PIN_GB` still pins on request. Next step: find why CPU experts and pinned host memory stall the handshake on the Windows driver, and keep the pinned prefill without the decode stall.
