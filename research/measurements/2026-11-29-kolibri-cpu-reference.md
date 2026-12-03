# Kolibri 1.1: CPU reference against Transformers (#50)

Correctness checks of the CPU reference `engine/cpu/ref_kolibri1*.cpp`; no speed or throughput claim is made here.

### Test conditions

- CPU: AMD Ryzen 9 9950X 16-Core Processor, 16 cores / 32 threads
- GPU: not used (all runs are CPU-only jobs of `scripts/gpu_queue.py --kind cpu`)
- RAM: 60.5 GiB, 25.7 GiB available before the run
- OS: Fedora Linux 44 (Workstation Edition), kernel 7.3.4-200.fc44.x86_64 (x86_64)
- TONA_* variables: none set (`OMP_NUM_THREADS` 8 for the mini model, 16 for the real file)
- Load average (1, 5, 15 min) before: 4.81, 11.07, 16.32
- Quiet check before (2026-11-29 15:16): do not measure (other programs use 10.2 % of all CPU threads, the GPU is held by others, the system swaps). Accepted for these runs: they check numbers, not time, and the queue serialises CPU jobs.
- Base commit: `8a261bb5` plus the rope fix and the test changes of this commit
- Reference library: Transformers from the upstream merge commit `e75335fb29c266b36b22bf32f250bfca1f2165f3`
  (`5.24.0.dev0`), torch 2.15.0 (CPU), tokenizers 0.23.3, numpy 2.5.5, gguf 0.19.0, Python 3.14, in an ignored venv

## Plan

- **Scope:**
  1. Mini model (random weights, real structure, head dimension 128): `engine/tests/kolibri_vs_hf.py`, one seed,
     contexts of 100, 200 and 600 tokens. Window 33, `index_topk` 16, pool of 16 blocks of 16 keys: 100 keys need no
     selection (all keys, NVFP4 K/V), 200 select the top keys, 600 also select a pool.
  2. Real weights, layer by layer: `engine/tests/kolibri_layers_vs_hf.py` on the Q4_K_M file. One layer of
     Transformers built from gguf-py dequantized tensors (independent of Tona's dequantization) is fed the hidden
     states the reference produced and compared with the reference's output of that layer. 25 tokens (German and
     English). Layers 0, 1 (dense), 2, 3 (MoE, window, RoPE), 4 (indexed, owns K/V), 9, 14, 49 (indexed, read K/V of 4).
  3. Whole model on the Q4_K_M file: `tona-ref-dump` over the same 25 tokens, read for plausibility (finite, sensible
     next tokens).
- **Expectation:**
  - 1: median difference of the logits at float noise (below 1e-5 of the logit range), top-1 agreement at least 0.99.
    Rounding to NVFP4 is discontinuous, so single positions can differ by more where float noise moves a K or V value
    across a rounding boundary or swaps a key at the top-k border; the 95th percentile must stay below 2 % of the range.
  - 2: relative difference to the largest activation below 1e-3 (float32 arithmetic), no layer-specific outliers.
  - 3: finite logits, German and English continuations that make sense.
- **Active tooling:** none beyond the tools named (no diagnostics, no profiler, no test switches).

## Results

### 1. Mini model

| Context | Selection branch | Median diff | p95 diff | Max diff | Positions above 1e-4 | Top-1 agreement |
|---|---|---:|---:|---:|---:|---:|
| 100 | all keys | 4.0e-07 | 1.3e-04 | 2.2e-04 | 10 | 1.000 |
| 200 | top-k | 4.8e-07 | 9.0e-07 | 1.5e-06 | 0 | 1.000 |
| 600 | top-k and pool | 1.1e-06 | 3.0e-03 | 8.8e-02 | 148 | 0.997 |

Logit range 0.6 to 0.8. As expected: median at float noise in all branches, larger differences only at isolated
positions.

### Where the isolated differences come from (n = 600, an earlier run of the same model with head dimension 32)

Traced for the first position that differs (351, layer 9): the selected keys of all earlier positions and of layer 4
are equal. At position 317 one K value of layer 4 is 0.2578119 in float64 Transformers and 0.2578168 in the reference
(5e-6 apart, float32 noise accumulated over a few layers); it lies on a NVFP4 rounding boundary and rounds to a
different E2M1 value. That key is then wrong for every later query that selects it, which moves a top-k border and
changes the attention. Transformers in float32 against float64 shows the same effect on a smaller scale (1 selection
difference against 24, logit difference up to 3e-3), so this is a property of the rounding, not of the reference.

### 2. Real weights, layer by layer (Q4_K_M, 25 tokens)

| Layer | Kind | Max abs diff | Largest activation | Relative |
|---:|---|---:|---:|---:|
| 0 | window, dense | 2.9e-06 | 12.0 | 2.4e-07 |
| 1 | window, dense | 3.8e-06 | 18.2 | 2.1e-07 |
| 2 | window, MoE | 1.1e-05 | 78.9 | 1.4e-07 |
| 3 | window, MoE | 3.1e-05 | 350.2 | 8.7e-08 |
| 4 | indexed, owns K/V, pool source | 1.5e-05 | 103.3 | 1.5e-07 |
| 9 | indexed, reads K/V of 4 | 2.9e-06 | 874.3 | 3.3e-09 |
| 14 | indexed, reads K/V of 4, pool source | 1.9e-05 | 550.9 | 3.5e-08 |
| 49 | indexed, reads K/V of 4 | 2.4e-04 | 636.0 | 3.8e-07 |

All layers within 4e-07 relative. The 25 tokens stay under the 2,184 keys of the selection budget, so the
selection and the pool are covered by the mini model only.

**Finding on the way:** the first run showed layers 0 and 2 at 1.4e-3 and 6.8e-3 relative while the indexed layers
(no RoPE) matched at 1e-7. Cause: the shared `ref::rope` reads a YaRN table of 32 pairs (the Coder's 64 rotated
dimensions), so with 128 rotated dimensions the last 32 pairs read past the table. The mini model had head dimension 32
and did not show it. The Kolibri reference now has its own double precision NeoX RoPE, the mini model uses head
dimension 128, and the shared code is untouched.

### 3. Whole Q4_K_M file through the reference

25 tokens in 40 s of wall time (16 threads, 1.6 s per token, peak resident memory 8.1 GB, the expert tensors are read
from the page cache). Logits finite. Greedy next tokens for a German sentence about the capital of Germany followed by an English question: the model
completes "capital of" with "Germany" and "is" with "Berlin" (in German), the river with its name, and "the sky is"
with "blue"; every position is a plausible continuation.

## Reading against the plan

All three expectations held. The reference matches Transformers to float noise where no rounding boundary is crossed,
and the real Q4_K_M weights give 4e-07 relative or better on every layer tested. Open: the pool and selection branches
with real weights need a context above 2,184 tokens (Transformers cannot hold the whole model; the mini model covers the
logic), and the end-to-end comparison with llama.cpp waits for its Kolibri-1.1 support (PR 32891 still open).

Quiet check after (2026-11-29 15:41): do not measure (other programs use 20.1 % of all CPU threads, load average 9.7). No
timing is claimed from these runs.
