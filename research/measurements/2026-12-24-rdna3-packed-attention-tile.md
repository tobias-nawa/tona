# RDNA 3 packed attention tile: where it differs from one token per tile, and why it stays unpacked

Question: why does the decode attention tile with several tokens in its 16 rows (packed) give other bits than one token
per tile on RDNA 3, and is a bit-equal packed tile faster?

Conditions: Radeon PRO V710 (gfx1101) on the Windows test machine, ROCm 10.1 cross build; RX 9070 XT class card (gfx1200)
on the Linux PC for the comparison. No other GPU job ran. Speed lines are one run each, no spread (decision test only).

## Where the difference starts

`test_gpu_wmma_rows` (400 trials): one WMMA step gives the same bits in every row of the tile on gfx1101 and gfx1200
(worst error 1.4e-8 against float64, 0 differing row pairs). The hardware sums rows alike.

`test_gpu_fattn_stages` runs the packed tile and one token per tile on the same input and compares stage by stage
(partial scores, probabilities, running max, running sum, rescale factor, accumulator after the rescale, accumulator
after P x V), HD 128 and 256, g 1 to 8, pad rows zero and filled, 4 start positions, 128 cases:

| Card | Cases that differ | First differing stage |
|---|---|---|
| gfx1200 | 0 of 128 | - |
| gfx1101 | 88 of 128 | accumulator after P x V, in all 88; one unit in the last place; pad rows do not matter |

Equal cases on gfx1101 are those whose cells all lie inside one 16-cell step of every token. In the differing cases the
last step of a token's cells holds cells of a later token (exactly zero weight, real V) where one token per tile stages
zeros. Cause inside the WMMA: not documented (the GPUOpen WMMA page and the RDNA 3 ISA guide give no summation order for
zero products; the ISA PDF could not be read here), observed only.

## Repair tried and result

Repair: in the last step of a token's cells, run P x V once more per token with the V columns past its cells zeroed and take
that token's rows from it. Result on gfx1101: stages 0 of 128, `test_gpu_fattn` decode passes packed 0 of 27 differ (17
before). Speed, `test_gpu_fattn --bench`, 4 tokens in one pass, packed with the repair against one token per tile, same
card, same minute:

| hd, positions | packed with repair (us) | one token per tile (us) |
|---|---|---|
| 256, 2K | 575 | 603 |
| 256, 32K | 2329 | 2329 |
| 256, 128K | 7493 | 7846 |
| 256, 256K | 14750 | 14754 |
| 128, 2K | 568 | 556 |
| 128, 32K | 1404 | 1715 |
| 128, 128K | 5300 | 4973 |
| 128, 256K | 9746 | 9748 |

No consistent gain: four equal, two within 5% either way, one 18% faster, one 7% slower. Decision: the repair code was
removed again and `fattn_tstep` keeps one token per tile on RDNA 3. The stage test stays as the guard and prints the known
RDNA 3 difference without failing there.

## Same class elsewhere (no code, no bit promise against width 1)

- Prefill tile kernels (`kernels/prefill_fattn.hip`) and wave kernels (`fattn_wave.h`; Ministral 3, Granite Docling,
  Kolibri prefill): rows of several tokens share a tile, so the same 1-unit effect is possible on RDNA 3. Their promise is
  parity between the tile and the wave kernel, not against width 1. Check that would settle it: the stage test with
  `fw::accumulate` and per-row valid counts. Separate finding: `test_gpu_fattn` "prefill bits wave = tiles" is NO in 8
  of 40 cases on gfx1101 (nh 32, one token per tile) with and without packing; cause unchecked.
- Inkling verify (`attend_verify_wmma.h`, 15 rows of 5 tokens x 3 heads): same possibility; its test compares with the CPU
  oracle by top-1 and KL, no bit promise against decode. Same check as above.
- Kolibri decode (`mega_op_attn_wmma.h`) runs on RDNA 4 only; `mega_op_attn.h` and `mega_op_dattn.h` run one block per
  token and head: not this class.
