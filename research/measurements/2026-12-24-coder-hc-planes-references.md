# Coder on HIP: new golden references after the two-plane hyper-connection products, 2026-12-24

Question: after the merges of rc.9 the golden checks of the Coder on HIP (gpu, cpu plan, prefill dflash, server) differ from
the references of 2026-12-07. Is that one cause, and is it a wanted change or a bug?

## Cause

The Coder's hyper-connection products take two int8 planes per activation since `d977a435` (a per-model choice since
`0054ea82`: the Coder keeps two planes, Qwen4 one). With `TONA_MEGA_HC_PLANES=1` or `TONA_MEGA_HC_BF16=1` every red
golden is byte-identical to the old reference again.

| Golden | Default (two planes) against the old reference | With `TONA_MEGA_HC_PLANES=1` |
|---|---|---|
| gpu (csv, rust, explain, 200 tokens, drafter) | 3 of 3 differ (first byte 185 to 504) | 3 of 3 identical |
| cpu plan | 3 of 3 differ | 3 of 3 identical |
| prefill dflash (13K prompt through the prefill kernels, 64 tokens) | differs in the last token only ("   \n" against "\n") | identical |
| server | 21 of 36 differ | 35 of 36 identical; `ssd-2` differs in its usage counters only (below) |
| prefill (exact path, no drafter) | identical | not needed |

Changed files of the cause: `engine/backends/hip/models/qwen4exp/{mega_op_hc.h, residual.cpp, layer.cpp, mtp.cpp,
program.cpp, program.h, buffers.cpp, hc_planes.h}`, `engine/backends/hip/kernels/ops/{mega_op_common.h, mega_op_norm.h}`,
`engine/backends/hip/probe/{hc_kernels.hip, probe_kernels.h}`, `engine/backends/hip/CMakeLists.txt`, test
`engine/backends/hip/tests/test_gpu_hc_planes.hip`.

## Conditions for recording

1. The wide verify pass is bit-identical to single steps with two planes: `tona-hip-gen --batch-check 1000` on a code
   text, TONA_DETERMINISTIC=1, passes of width 4: 1,000 of 1,000 positions equal, 1,336 comparisons, top-1 equal in
   1,336, worst relative deviation 0. The control with one plane gives the same.
2. Every red golden turns identical with one plane (table above). The one remaining server difference, `ssd-2`, is not
   text: `cache_read_input_tokens` 7,420 instead of 7,397 and `input_tokens` 63 instead of 86, same reply ("k_bcast").
   Cause: the first request is a prompt of 7,420 tokens with its checkpoint at 7,397; since `c28bf2ca` (save the
   conversations to the SSD when the server stops) the stop also writes the whole conversation, so the restart reuses all
   7,420 tokens, which are a true prefix of the new prompt of 7,483 tokens (63 computed). The 23 tokens lie behind the
   checkpoint, at the end of the last user turn and the generation prompt.
3. The text with the drafter and the text without it agree on the same prompt path: drafter on, prompt through the decode
   program in passes of 4 (`TONA_PROMPT_NB=4`, no `--prefill`), with one plane and with two planes: both byte-identical
   to the reference of the exact path (prefill without drafter). The old drafter reference of 2026-12-07 differed from
   the exact-path reference in the last token, because it ran the prompt through the prefill kernels (8 bit), which are
   close to the decode program but not bit-identical.
4. The golden without drafter (exact path, `prefill`) is identical as it is.

## Size of the change

Decode nll against bf16 on 3,300 code tokens (measured 2026-12-23, message of `0054ea82`): two planes +0.0002
[-0.0052, +0.0054], one plane +0.0071 [+0.0008, +0.0136]. The two-plane form is the closer one.

The last token of the prefill dflash golden, teacher forced on the golden text through the decode program (no drafter,
vocabulary 248,320), top-1 and top-2 token ids and the logit gap:

| Position | bf16 | one plane | two planes |
|---|---|---|---|
| 62 | 198 / 220, gap 3.235 | 198 / 220, gap 3.366 | 198 / 220, gap 3.437 |
| 63 (last) | 262 / 285, gap 4.418 | 262 / 285, gap 4.018 | 262 / 285, gap 4.443 |

All three variants agree on the top token there. The gap of the top two logits changes between variants by a median of
0.53 (bf16 against one plane), 0.44 (bf16 against two planes) and 0.47 (one against two planes) over the 62 positions
before, at most 6.4, 6.3 and 2.2. The flipped token of the real run depends on the state of the prefill kernels and the
speculative widths, which this teacher-forced run does not reproduce; condition 3 shows that the decode program gives
the exact-path text with either plane count.

## Recorded

New references, old files beside them with the head in the name (`*.before-69f6e51b`, the server directory as
`server.before-69f6e51b`): gpu `csv`, `rust`, `explain`; cpu plan the same three; `prefill-dflash/long.txt`; server 21
of 36 files. The exact-path reference `prefill/long.txt` is unchanged. One `golden.sh compare` and one
`golden-server.sh compare` against the new references on head `69f6e51b`: all identical. The bits gate of Inkling
(`TONA_THINK_RESERVE=0`, `TONA_KV_FORMAT=int4`, ctx 40,000) gives 910096aad280b059 at 4K and 57eef9f83b66f0fa at 16K.

## Test conditions

- CPU: AMD Ryzen 9 9950X, 16 cores / 32 threads; GPU: AMD Radeon RX 9060 XT, gfx1200, 15.9 GiB VRAM
- RAM: 60.5 GiB; OS: Fedora Linux 44, kernel 7.3.4 (x86_64); hip 7.1.52802
- Head `69f6e51b` plus the documentation commits above it; engine build `work/build/engine`
- Quiet check: do not measure (other jobs of this project were queued on the same card, the swap was in use). The
  results are byte comparisons in deterministic mode and do not depend on speed.
