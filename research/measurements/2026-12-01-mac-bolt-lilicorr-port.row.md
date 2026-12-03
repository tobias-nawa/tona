date: 2026-12-01
question: Mac (M1 Max 32 GB, #36, PR C): does the Metal LiLiCorr drafter for Bolt keep its gain when it runs on main's drafter interface (`draft_lilicorr_result`, `dflash_pass`)?
setup: `test_dflash_metal` synthetic and real, widths and prefill on real Bolt, server base against `--dflash` at 4K and 16K, 4 rounds of 256 tokens, plus a `TONA_DETERMINISTIC=1` pair
result: decode 4K 20.91 to 25.00 tok/s (+19.6 %), 16K 18.31 to 22.32 (+21.9 %), tokens per pass 2.84 and 3.04, prefill unchanged; deterministic hashes equal; 4K production hash differs (half MMA in width 4 to 8)
file: research/measurements/2026-12-01-mac-bolt-lilicorr-port.md
