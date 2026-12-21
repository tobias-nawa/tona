# Inkling 2 Mini on a tight 16 GB card: all experts in VRAM against a usable context (#1630)

## Question and decision

On a 16 GB card with other programs holding graphics memory, `plan_vram` kept every routed expert in VRAM and gave
Inkling 2 Mini a context of 3930 tokens, too small for the first request of a coding agent (7195 tokens). The fix plans
the expert offload whenever it yields a larger context than the all-in-VRAM layout. What does that cost in speed?

Decision rule: take the fix if decode and prefill stay within -45..+2% (the expectation below); a context that cannot
hold one agent request is a correctness failure, not a speed trade.

## Scope, size, and expectation

- A: `origin/main` (`fc82924f`). B: `fix/rc8-batch` (`fbabf3da`). Both built from the same build directory with
  default options; `scripts/ab.py` copies of `tona-server`.
- Model: Inkling 2 Mini IQ3_S (`Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf`), no drafter (`--drafter none`), `--ctx 140000`
  (the `short` workload's start), `TONA_VRAM_GB=13` in both arms: the cap stands in for the graphics memory that other
  programs hold on the reporting machine, so that A falls back to a small context and B offloads.
- Workload: `short` (2000-token prompt, 400 decode tokens, plain and write), which fits both arms' context.
- Expectation: decode and prefill -45..+2%. Source: `vram_plan.h` keeps the looped core layers (75% of the expert
  traffic) in VRAM and moves only outer-layer experts to host RAM.
- Active tooling: `scripts/ab.py` with warm-up and `bench/noise.toml`; output identity from the generated-text SHA.

## Result

| Arm | Planned context | Experts in VRAM per layer | Host RAM for experts |
|---|---|---|---|
| A | about 7300 (KV 0.24 GB; the load line printed the requested 140000) | 128 of 128 | 0 GB |
| B | 74461 | 95 of 128 | 2.2 GB |

| Metric | A | B | B against A |
|---|---|---|---|
| Prefill tok/s after 2000 tokens | 1655.6 | 1576.0 | -4.81% [-5.20, -4.42] |
| Decode tok/s after 2000 tokens | 59.4 | 53.6 | -9.88% [-10.87, -8.89] |
| Prefill tok/s after 2000 tokens (write) | 1736.7 | 1647.5 | -5.14% [-5.84, -4.44] |
| Decode tok/s after 2000 tokens (write) | 61.2 | 54.8 | -10.57% [-13.17, -7.96] |

All four inside the expectation; generated text identical in both arms. `ab.py` decided after round 1 from the known
noise. Without the cap (the card nearly empty), both arms keep all experts in VRAM at 130040 positions and differ by
noise (decode -2.02% and +4.02%, same output).

End to end on the same card with the release settings (`--ctx 262144`, DSpark drafter, no cap): B planned 92901
positions with 122 expert slots per layer; Claude Code and pi each fixed a failing test in a small project, with no
request refused. `just test-app-tools inkling-2-mini` passed 27 of 29 at `--ctx 65536`, including the 13.6k-token
agent-sized case.

Decision: take the fix. A tenth of the decode speed buys a context that holds a coding agent's requests.

## Test conditions


- CPU: AMD Ryzen 9 9950X 16-Core Processor, 16 cores / 32 threads
- GPU: AMD 1002:13c0, gfx1036, 2.0 GiB VRAM, 0.02 GiB held by others before the run, 0 % busy before the run, integrated
- GPU: AMD Radeon RX 9060 XT, gfx1200, 15.9 GiB VRAM, 1.22 GiB held by others before the run, 1 % busy before the run
- RAM: 60.5 GiB, 49.8 GiB available before the run
- OS: Fedora Linux 44 (Workstation Edition), kernel 7.3.4-200.fc44.x86_64 (x86_64)
- Driver and toolkit: rocm 10.1.0
- TONA_* variables: `TONA_GPU_ARCH=gfx1200` `TONA_HIPCXX=~/Projects/inference-engine/work/rocm-10.1/lib/python3.14/site-packages/_rocm_sdk_devel/lib/llvm/bin/amdclang++` `TONA_HIPFLAGS=-x hip --offload-arch=gfx1200 -isystem ~/Projects/inference-engine/work/rocm-10.1/lib/python3.14/site-packages/_rocm_sdk_devel/include` `TONA_HIPLDFLAGS=-L~/Projects/inference-engine/work/rocm-10.1/lib/python3.14/site-packages/_rocm_sdk_devel/lib -lamdhip64 -Wl,-rpath,~/Projects/inference-engine/work/rocm-10.1/lib/python3.14/site-packages/_rocm_sdk_devel/lib`
- cgroup limits of this shell: none set
- Load average (1, 5, 15 min): 2.67, 3.17, 3.9
- CPU use by other programs over 0.5 s: 0.1 % of all threads, swap in use 8.0 GiB
- sandbox: no
- Quiet check (2026-12-21 22:46:40): warning
  - warning: 1.22 GiB of 15.9 GiB VRAM are held by others
