date: 2026-11-14
question: Mac (M1 Max, #108): n-gram rows of the next pass read ahead while the current one runs (`TONA_PLE_PREFETCH=2`: the MTP head's tokens as it drafts them, the next prefill chunk)
setup: bit identity `tona-check`, widths, prefill cut, MTP golden; server `scripts/ab.py --workload set,server --targets 8000:100 --ctx 32768`, DM-T + MTP-164, A level 1, B level 2, both `TONA_PLE_STATS=1`, 4 fixed rounds, `--load-log on`; ok before, ok after
result: bit-identical, MTP 241 of 256 as before; copy per decode pass 1.05 to 1.21 → 0.24 to 0.31 ms; **decode@8000 +1.23 % [+0.23, +2.23]**, code +0.92 % [−0.21, +2.04], text +0.47 %, both open; prefill@8000 −0.29 % [−2.38, +1.79], open: the next chunk's read-ahead shows no measured effect
file: [2026-11-14-mac-ple-prefetch.md](2026-11-14-mac-ple-prefetch.md#stage-2-the-next-passs-rows-while-the-current-one-runs-tona_ple_prefetch2), [server](2026-11-14-mac-ple-prefetch2-server-ab.md)
