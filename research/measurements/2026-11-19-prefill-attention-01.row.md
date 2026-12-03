date: 2026-11-19
question: How fast can the prefill attention of Ornith and Bolt get at long context (one 16-row tile per wave, S^T = K Q^T in registers, bit-identical to the tile kernels) (#175)?
setup: `scripts/ab.py` 4 rounds AB/BA, build `1479756` in both arms (A = `TONA_FATTN_PF_OLD=1`), Ornith `server` 2K/16K/64K prompts at ctx 70000; Bolt `prose` 2K/16K and `longdoc` 64K; Coder `server` 2K/16K/64K as guard; queue exclusive
result: **prefill** Ornith +2.1 % at 2K, +34.2 % at 16K (3019 to 4051 tok/s), +118 % at 64K (1297 to 2829 tok/s); Bolt +2.8 %, +26.2 % (1457 to 1839 tok/s), +95 % at 64K (884 to 1727 tok/s); Coder prefill unchanged (QSA path, equal SHAs); **decode** unchanged (Ornith -0.3 / -0.3 / +1.1 % after 2K / 16K / 64K, Bolt -0.1 / 0.0 / -0.3 %, Coder within 0.2 % from round 2); kernel 11 to 45 % of WMMA peak (3.9x hd 256, 6.9x hd 128 at 16K); output SHAs equal
file: research/measurements/2026-11-19-prefill-attention.md
