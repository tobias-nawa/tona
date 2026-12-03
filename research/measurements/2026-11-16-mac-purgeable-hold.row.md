date: 2026-11-16
question: Mac (M1 Max, #108): DM-T, purgeable arena; how many passes a block stays non-volatile after its use (`TONA_METAL_ARENA_HOLD_Q`, quantile of the reuse gaps)
setup: tona-server, 200-token requests back to back for 150 s per q (0.5, 0.9, 0.99, 1.0), the last 10000 stops; nothing closed
result: q 0.99: hold 5 passes, **0 blocks purged, decode 34.3 tok/s**; q 0.9: 6327 purged, 13.2 tok/s; q 0.5: 9.0 tok/s; answers identical; default 0.99
file: research/measurements/2026-11-16-mac-purgeable-hold.md
