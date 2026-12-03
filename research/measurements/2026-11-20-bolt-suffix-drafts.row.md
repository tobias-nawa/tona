date: 2026-11-20
question: Why does Bolt decode at 1.00 tokens per pass on code, and do drafts from the history help once enabled (#175)?
setup: `scripts/ab.py` A = main, B = branch, Bolt 24 GB, no drafter, `server` 2000:200,16000:200,64000:100 (4 rounds), `prose` (4 rounds), `short` (3 rounds); identity with `TONA_DETERMINISTIC=1`
result: Cause: `Generator::draft` returned before the history draft for a model without a drafter. Fixed: SHAs equal to main (deterministic), **decode** code summary 2K/16K 0.0 / -0.1 %, 64K -1.1 % (one rejected draft), write-a-test +4.4 % (1.06 tokens per pass), prose +0.4 / +1.4 %; **prefill** unchanged (-0.2 to +1.0 %)
file: research/measurements/2026-11-20-bolt-suffix-drafts.md
