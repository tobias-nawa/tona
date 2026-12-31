# CUDA: pinned experts in pieces, RAM governor under a balloon

Plan, written before the run; results are filled in after it. Design: [expert-tiers.md](../../docs/architecture/expert-tiers.md)
section 5b. Machine: 12 GB card, 64 GB RAM, one server on a free port.

## Questions and decisions

1. **Start in pieces.** With RAM limited (`TONA_RAM_GB`) so that about 80 % of the experts fit (the start rule needs 70 %) and a
   profile, does pinning the most used layers beat the old start (nothing pinned)? Decision: keep the partial start if decode
   is higher outside the spread and no pass aborts; otherwise drop it with a record and return to all or none.
2. **Give back and take back under a balloon.** Does the server survive another program taking RAM in steps, does it give
   layers back in time, and does the speed come back after the balloon is gone? Decision: the governor stays on by default if
   no program is killed, the answers stay identical, and the speed after the balloon is within the spread of the speed before.
3. **Floor.** The governor releases only while free RAM is below half of its reserve and aims at three quarters of it, so a
   release never frees more than the others need. The page cache of the given-back layers counts as available RAM, so reading
   them does not push the governor on. Whether reading a given-back layer from disk is slower than the pressure it relieves is
   the question; the speed during the balloon answers it. Decision: no extra floor if the speed during the balloon stays above
   the old start's (nothing pinned); otherwise stop giving back at the layer count where it does.

## Runs

Arms for question 1 (`scripts/ab.py`, decode, 5 to 7 runs, ABBA): `TONA_RAM_GB` set; head before this change against after.
Question 2 (one run of about 40 minutes): server with defaults and a profile; `tools/mem_balloon_driver.py LOG --port N`
for 3 minutes alone, then with `tools/mem_balloon.py LOG --targets 10,20 --rates 0.1,1 --min-free-gb 3` for 2 cycles per rate,
then 5 minutes alone again. The balloon ends by itself below 3 GB available or at 2 GB of swap growth.

| What | Expected | Tolerance / reading |
|---|---|---|
| Start with 80 % fitting | decode +20 to +60 % over nothing pinned | below the spread: drop record |
| Balloon of 10 GB at 0.1 GB/s | first give-back within 0.5 s of free RAM below half the reserve; 1 to 4 layers | none: finding |
| Balloon of 20 GB | most layers given back; no program killed | a killed program is a finding |
| Answers | all `answer` hashes in the driver log equal the first | any `DIFFERENT` is a finding |
| Speed during | between the old start's and the pinned start's | below the old start's: floor needed |
| Speed after | within the spread of before, after 30 s of calm plus one layer per tick | not back after 10 minutes: finding |
| `cudaFreeHost` per layer | not known (the CUDA documentation gives no figure) | logged per event; above 100 ms: split the free |

Active tooling: the balloon and its driver, `TONA_VRAM_LOG`; no profiler, no `TONA_DETERMINISTIC` (it leaves the tier alone).
