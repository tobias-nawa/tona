date: 2026-11-20
question: Does split-K of the Coder's hyper-connection down matvec (gr.down) across 2/4/8 waves shorten the decode pass (#175)?
setup: `tona-hip-gen --mega --batch-bench 300`, widths 1 and 4, 3 interleaved rounds, `TONA_MEGA_PROF` step times, `TONA_HC_SPLITK (not merged)` off/2/4/8; `--batch-check` for width independence
result: Slower at every S: pass +1.0 to +1.8 % (width 1) and +2.9 to +4.3 % (width 4), gr.down 18.9 to 21.1-22.6 us per step (width 1); the grid has 512 waves, 320 rows already fill one round, so a split adds imbalance and a barrier. Bitwise width-independent. Speed and quality blocks not run (stopped at the first failure); default stays off.
file: research/measurements/2026-11-20-coder-hc-splitk.md
