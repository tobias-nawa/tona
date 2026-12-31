# Mac: Qwen4 64K prefill cancelled by macOS, command-buffer cuts and retry by chunk

Apple M1 Max, 32 GB, Qwen4-35B-A3B Q4_K_M, Metal backend, prefill chunk 2048, f32 K/V cache
(`TONA_METAL_KV_FP16=0`), `TONA_METAL_CB_LOG=1`. Issue #1638 (same branch as the FP16 cache:
[2026-12-22-mac-metal-fp16-kv-default.md](2026-12-22-mac-metal-fp16-kv-default.md)).

Test conditions: no `tools/hw_report.py` and no `tools/quiet_check.py` were recorded for the runs below; they are
diagnostic runs, not speed numbers. The GPU seconds of the experts per chunk serve as the control value: they do not
depend on the context, 1.43 to 1.47 s per 2048-token chunk in the fast state (Results 3). Every run below states it.

## Cause

A 64K prompt failed with `kIOGPUCommandBufferCallbackErrorImpactingInteractivity`: macOS cancelled a prefill command
buffer. Apple documents no threshold. Reports tie the cancel to display load and to long command buffers:
ml-explore/mlx#3267 (fails with the display on, not with it off; many small buffers did not remove it), and
dahai80/fusion-mlx#1922 ("per command buffer and probabilistic"). raullenchai/Rapid-MLX#6248 hit it in a Qwen4 QSA
prefill and moved to adaptive chunks (small chunks 27% slower). The Metal backend rule is 0.5 s per command buffer
(`engine/backends/metal/AGENTS.md`).

At chunk 2048 every kind of prefill buffer came near or over that limit, not one alone:

| Run | Chunks done | Longest buffer per chunk | Longest by kind (ms) | Experts per chunk (control) |
|---|---|---|---|---|
| main, 64K | 21 (about 43K tokens, about 10 min), then cancelled | 650 to 1,260 ms | not split by kind | 2.9 to 3.6 s |
| first fix (indexer sliced), 64K | 5, then cancelled: an attention buffer of 160 tokens at 11,472 | 687 to 785 ms | not split | 4.1 to 5.0 s |
| first fix, 12K, per kind | 6 (complete) | 668 to 803 ms | layer starts 486 to 760, indexer 133 to 328, attention 415 to 803, experts 413 to 458 | 4.4 to 4.5 s |

All three ran with the experts at 2 to 3.5 times their fast-state time, so their buffer times are larger than in the
fast state by about that factor (Results 3).

## What the first fix missed

The first fix sliced only the indexer's score and select, on the assumption that the indexer was the long buffer.
The per-kind log showed the indexer as the shortest kind; the mixer (layer starts), the attention and the experts each
reached 0.4 to 0.8 s. The comment in `qsa_select` that named the indexer was corrected.

## Fix (commits on the branch)

- Cuts: the long parts of a prefill layer start a command buffer of their own at existing part boundaries (DeltaNet
  projections and scan, attention and its output projection, router, gate and up, down, indexer select). Buffers of
  one queue run in commit order, so no result changes: mini Coder, Ornith and Bolt `tona-check` logs and the MTP dump
  identical to main.
- Retry by chunk: before each chunk the recurrent state is copied into the slot's backup buffers (free during
  prefill, no extra memory). A cancelled buffer shrinks the sizer of its kind, the state goes back to the chunk start,
  and the chunk runs again, up to 6 tries with pauses of 0.1 to 1.6 s; then the server's request retry, then an error
  that names the buffer.
- Test switch `TONA_METAL_TEST_CANCEL=KIND:CHUNK:COUNT`. On the mini Coder server (11,164-token prompt, 6 chunks,
  `TONA_DETERMINISTIC=1`): every kind in the first, a middle and the last chunk once, and 3 times in a row: same answer
  as without a cancel. 6 in a row: the chunk gives up, the request retry succeeds with the same answer. 12 in a row:
  HTTP 500 with the buffer, its position and "6 times in a row".
- A stop of the client ends the prefill at the next layer (`Backend::set_prefill_abort`), not after the prompt.

## Results

### 1. 64K with the cuts, display idle

`tona-bench -p 65536 -d 1 -r 1 --ctx 66048`: a warm-up and one round, two full 64K prefills, 64 chunks. No command
buffer was cancelled.

The control value changed within the run: 1.43 to 1.47 s in warm-up chunks 0 to 4 and round chunks 24 to 31, 4 to 6 s
from warm-up chunk 5 to round chunk 23 (a slow phase of about 30 minutes, cause not established). The round took
889 s (73.75 tok/s), most of it inside the slow phase; it is not a speed number.

### 2. Longest buffer by kind in the fast state (round chunks 24 to 31, 48K to 62K)

| Kind | Longest (ms) |
|---|---|
| layer starts | 77 |
| indexer | 30 to 43 |
| attention | 321 to 459 |
| experts | 25 to 39 |

Attention stays under 0.5 s but above the sizer's 0.25 s target by 1.3 to 1.8 times.

### 3. Where a chunk's time goes, fast state

GPU seconds per 2048-token chunk:

| Part | 0 to 8K | 48K | 62K |
|---|---|---|---|
| layer starts (DeltaNet mixer, projections, router) | 2.59 | 2.58 | 2.58 |
| indexer score and select | 0.05 to 0.30 | 0.30 | 0.37 |
| attention (QSA, 10 layers) | 0.15 to 3.19 | 6.02 | 6.77 |
| experts | 1.44 | 1.43 | 1.43 |

Estimate for 64K in the fast state: about 300 s (32 chunks of 2.6 + 1.4 + 0.3 s plus about 160 s of attention); to be
measured.

Attention, `attend_t`: a threadgroup takes 8 tokens and one query head and computes the union of the 8 tokens'
selected windows (8 cells each) for every token, masking unselected cells. In a 64K selection dump (64 tokens, 10 QSA
layers) one token selects 428 to 478 windows; the union of 8 consecutive tokens is 1,123 to 1,433, 2.5 to 3.0 times
as many. The bitmap scan per threadgroup grows with the position (pos / 128 words, two barriers each) and is repeated by
all 16 query heads. At 62K the kernel does 101 GFLOP/s of useful work (68.7 GFLOP per chunk and layer in 0.677 s);
K and V read once per KV head and token would take 43 ms per chunk and layer at 400 GB/s, so it runs about 15 times
above the memory bound. Next step: a kernel over each token's own cells (`attend_g`, `TONA_METAL_QSA_GATHER`).

Layer starts, unchecked estimate: about 2.4 GFLOP per token in the projections of the 40 layers, 1.0 to 1.2 s per
chunk at 4 to 5 TFLOPS; measured 2.58 s.

### 4. attend_g and the 64K prompt in the server (FP16 K/V, MTP Q8_0)

68,301 prompt tokens, 1 output token, one request per server, attend_t (`TONA_METAL_QSA_GATHER=0`) and attend_g
interleaved on one binary, `TONA_METAL_CB_LOG=2`. AC power, battery 38 to 51%, no thermal warning; experts 0.71 to
1.59 s per chunk in every run (no slow phase). Quiet check before: load 4.35 (warning); after: other programs 13.9% of
the CPU threads, load 10.19 (warning).

| Run | First token (s) | Attention GPU s | GPU idle in chunks (s) | Longest buffer (ms) | Cancelled |
|---|---|---|---|---|---|
| attend_t, 1 | 343.2 | 135.1 | 33.1 | 276 | 0 |
| attend_g, 1 | 203.5 | 33.7 | 16.9 | 105 | 0 |
| attend_t, 2 | 327.5 | 134.0 | 29.9 | 276 | 0 |
| attend_g, 2 | 244.1 | 33.6 | 31.3 | 106 | 0 |

The GPU work of the two attend_g runs is the same (179.5 against 179.7 s); the second waited 24 s more before the
chunks' first command buffers and 14 s more between buffers. The same prompt with an animated window of our own:
382.5 s, no cancelled buffer, in a slow phase (experts over 1.6 s in 33 of 34 chunks).

### 5. Where the layer starts go (TONA_METAL_PROFILE=1, 4K prefill, GPU s per 2048-token chunk)

| Part | s | FLOP per token | TFLOPS |
|---|---|---|---|
| gated read, up projection (low rank 256 to 4 x 2048, 80 per token) | 0.73 | 336 M | 0.94 |
| DeltaNet projections (30 layers) | 0.88 | 2.02 G | 4.7 |
| QSA and indexer projections (10 layers) | 0.25 | 0.57 G | 4.7 |
| router | 0.22 | 42 M | 0.4 |
| gated read, down projection | 0.21 | 336 M | 3.4 |
| DeltaNet scan | 0.17 | | |
| gated read, inject, norm, mix | 0.15 | | |
| PLE | 0.06 | | |

3.3 GFLOP per token: 1.45 s per chunk at the 4.7 TFLOPS the projections reach, 49 s per 68K prompt against 86 s
measured.

### 6. The n-gram rows of the next chunk on a host thread (`TONA_METAL_PLE_AHEAD`)

The model with its n-gram table (160,003,584 rows of 72 bytes, 11.5 GB) is 32.9 GB on a 32 GB Mac: a chunk's 32,768
rows come from the SSD. Copying them when the chunk starts held its first command buffer back. The rows of chunk n+1
are now copied while the GPU computes chunk n, into a second staging buffer of 2.4 MB. 16K tona-bench (warm-up and
one round, 16 chunks), off and on interleaved, two rounds each, median per chunk:

| Memory | Prefetch | Before the first commit (ms) | Idle between buffers (ms) | Whole chunk (ms) | Prefill (tok/s) |
|---|---|---|---|---|---|
| as found | off | 2,785 / 2,560 | 1,014 / 1,102 | 8,900 / 8,557 | 229.7 / 231.0 |
| as found | on | 5 / 5 | 303 / 304 | 5,223 / 5,219 | 369.8 / 370.8 |
| 6 GB held by a test program | off | 2,890 / 2,353 | 1,091 / 900 | 9,038 / 8,193 | 225.9 / 238.4 |
| 6 GB held by a test program | on | 5 / 5 | 303 / 302 | 5,225 / 5,212 | 358.4 / 370.3 |

The first chunk of a prompt has no prefetch (max 2.6 to 4.0 s). Identical NLL of every token with and without
(`tona-width-nll --env TONA_METAL_PLE_AHEAD=0`, deterministic): 10,000 tokens in chunks of 2048, 1,500 tokens in one
chunk, 10,000 tokens in chunks of 512. Mini Coder, Ornith and Bolt logs and the MTP dump as before; cancel matrix and
second slot: same answers; an abort after 5 chunks of a 43K prompt: no chunk after it, the next request as fresh.

## Open

- 64K with the display animated, same prompt: cancels, chunk retries, seconds until the first token.
- 64K in the fast state with a quiet check before and after: the seconds a user waits.
- Seconds from a client stop until the server takes the next request, main against the branch.
- The MTP prefill after each chunk runs outside the chunk retry; its buffer time is not yet logged.
- The longest single dispatch inside a buffer; one run with `AGX_RELAX_CDM_CTXSTORE_TIMEOUT` (not for the product).
- The longest buffer per kind for the other Metal models at their longest context.
