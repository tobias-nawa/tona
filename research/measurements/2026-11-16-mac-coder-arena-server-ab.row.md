date: 2026-11-16
question: Mac (M1 Max, #108): the Coder with the expert arena (auto budget, profile) + MTP-256 against DM-T + MTP-164
setup: `scripts/ab.py --workload set,server --targets 8000:100 --ctx 32768`, 2 rounds AB BA (1 repeated: system backup); load log on, nothing closed
result: B vs A: **decode-code -43.0 %** [-46.4, -39.7] (38.7 → 22.0 tok/s), decode-text -48.2 %, decode@8000 -32.1 %, prefill@8000 -15.9 %; within the plan
file: research/measurements/2026-11-16-mac-coder-arena-server-ab.md
