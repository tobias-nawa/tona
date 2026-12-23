# 4-bit and mixed KV cache probe: plan

Status: plan, nothing measured yet. The switch is built for HIP (Inkling 2 Mini and Ministral 3) and the CPU oracle of Inkling.

## Question

Is a 4-bit KV cache (or a mix of 16, 8 and 4 bit per layer and per K or V) good enough that a packed format is worth its kernels
on three backends? The probe rounds to 15 levels (-7..7, groups of 32, f32 scale = max|x| / 7) but still stores int8 rows, so the read
kernels stay unchanged and only quality is measured, never size or speed (`engine/models/kv_probe.h`, off unless `TONA_KV8_PROBE`
is set).

## Switch

| Variable | Meaning |
|---|---|
| `TONA_KV8_PROBE` | `k8v8` (default, as shipped), `k8v4`, `k4v4` |
| `TONA_KV8_PROBE_UNITS` | exactly these (layer, K or V) take 4 bit, e.g. `3K,5-9V,12KV`; the arm is ignored |
| `TONA_KV8_PROBE_LAYERS` | the arm applies to these layers only |
| `TONA_KV8_PROBE_RANGES` | file of `first last` position ranges: the arm applies to rows written there (origin arm, sinks) |
| `TONA_KV8_PROBE_ROT` | `32`: Hadamard rotation over each group of 32 before rounding (H x, round, H again, stored as int8) |

Units are fixed per layer and per K or V, as a real cache with fixed rows could have them. There is no per-token choice: what a
later question needs is unknown when the row is written. Layer numbers for Inkling count the 8 global visits; Ministral uses the layer
index (groups of 5 in the stage scripts).

## Results needed

1. Table: damage (mean delta -log p with a 95% interval, code and prose, 12,288 context) of each unit alone at 4 bit against all-8-bit.
2. Additivity: the sum of single damages against three combined assignments (25% and 50% least damaging units, all K units).
3. Formula: greedy by damage per byte saved against the exact solution over 2^n assignments; context at a fixed cache memory
   against damage; the hard limit (summed damage with its interval below 0.01 nats, the bound of the K3 check).
4. Needles at 80K and 160K (Inkling) and about 40K and 75K (Ministral); origin arm with the 4-bit and 8-bit needles reported apart.
5. K7: long generated answers (G1 items) with the int8 cache against F16 on the same binary, before any 4-bit arm.

Decision: a mixed assignment replaces K8V4 only if it gives at least 10% more context at the same damage; otherwise K8V4 and no
formula. A packed format is discussed only if the probe passes; a failure gets a drop record with the numbers.

## Limits

- A 16-bit unit cannot be simulated in an int8 row. The damage of 16 to 8 bit is known only for all units together (K3: -0.0009
  [-0.0051, +0.0035] on Inkling), so the table offers 8 and 4 bit.
- The rotation arm stores the rounded values as int8 again (one more 8-bit rounding) and keeps the read kernels unchanged; it models a
  rotated cache up to that rounding. Blocks of 64 need a cross-wave transform and are not built.
- Neither model has a QK norm (Ministral 3 has no q or k norm tensor; Inkling clips the L2 norm of Q and K and RMS-normalizes V),
  so the concern about rotation and QK norm does not apply directly.

## Size arithmetic (bytes per position, one f32 scale per 32 values kept)

Per head and vector (K or V, head size 128): 16 bit 256, 8 bit 144, 4 bit 80.

| | Inkling (8 global visits, 8 KV heads) | Ministral 3 (40 layers, 8 KV heads) |
|---|---|---|
| all 8 bit | 18,432 | 92,160 |
| K8V4 | 14,336 | 71,680 |
| K4V4 | 10,240 | 51,200 |

With the 4,096 bytes of the drafter per position, Inkling goes from 22,528 to 18,432 (K8V4) or 14,336 (K4V4): 165K, 202K and 259K
positions on the 16 GB card at today's budget. Ministral: 80K, 103K and 144K.

## Prior art

Keys are more sensitive than values (KVTuner, arXiv 2502.04420; Kitty, arXiv 2511.18643); plain INT4 fails on several models without a
rotation of the keys (SAW-INT4, arXiv 2604.19157); NVFP4 KV (E2M1 values, one E4M3 scale per 16 values, one f32 scale per tensor) is
specified by NVIDIA with under 1% loss on LiveCodeBench, MMLU-Pro and RULER 64K at half the bytes of FP8
(developer.nvidia.com blog on NVFP4 KV cache, 2026). The Bienenelfe (Kolibri 1.1) NVFP4 path differs: the model definition itself
rounds K and V of the selected keys to NVFP4 inside its sparse attention (llama.cpp op `ROUND_NVFP4`, our oracle `nvfp4_round`),
so it is part of the model and the weights were adapted to it, and the rounding is applied to a small selected set; our probe
rounds a cache the model never saw rounded, with a uniform 15-level grid and one f32 scale per 32 values instead of a non-uniform
E2M1 grid with one E4M3 scale per 16.
