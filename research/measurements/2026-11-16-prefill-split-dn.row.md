date: 2026-11-16
question: How much faster is the prefill when `k_dn_conv_l2` runs in pieces of at most 2048 rows (below the 1 ms of the MES gang quantum), and what does the same cut do to `k_dn_wave` (#159)?
setup: `ab.py` mid + long, A the build before, B the split, `TONA_DETERMINISTIC=1`, 1 round each; first run with `k_dn_wave` in 768-token pieces too: 30K +0.46 %, 130K -0.57 % (its state is read and written again per piece), dropped; `hw_report` and `quiet_check` before and after each run (desktop held 2.5 GiB VRAM, load about 1)
result: **prefill** 30K 1,918.9 -> 1,922.2 tok/s (**+0.17 % [+0.05, +0.29]**), 130K 1,799.4 -> 1,806.8 tok/s (**+0.41 % [+0.36, +0.47]**); **decode** equal within noise; SHAs equal to bench/sha.toml, goldens identical, `isa-diff`: only `k_dn_conv_l2` differs
file: research/measurements/2026-11-16-prefill-split-dn.md
