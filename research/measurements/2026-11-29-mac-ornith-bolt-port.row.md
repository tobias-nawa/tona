date: 2026-11-29
question: Mac (M1 Max 32 GB, #7): do the Ornith and Bolt Metal commits rebuilt on main `14c49d81` keep the bit-identity of widths and prefill cuts, and why did Bolt's widths check fail at `5b0750e0`?
setup: `TONA_DETERMINISTIC=1` `tona-check` (mini and real Ornith and Bolt: widths 1 and 2 slots, prefill cuts, MTP dump), `ctest -L unit`; switch sweep on mini Bolt at `5b0750e0`; speed postponed (documentation only)
result: 0 rows not bit-identical in every run, oracle deviation 9.9e-6, MTP dump byte-identical, 92 of 92 unit tests; Bolt's failure comes from the multi-token attention of `5b0750e0` (`TONA_METAL_ATTN_MULTI=0` gives 0 of 275 rows), not in this state; speed postponed
file: research/measurements/2026-11-29-mac-ornith-bolt-port.md
