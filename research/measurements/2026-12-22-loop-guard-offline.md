# Loop detector on replies that do not loop: false alarms with the real vocabulary (#1640)

Date: 2026-12-22

## Plan (written before the run)

- **Decision served:** whether `TONA_LOOP_GUARD=log` may become the default and `act` may go to a GPU test for rc.9.
- **Scope:** the 247 recorded polyglot attempts (whole-file replies, all finished with `stop`, none looped) and the 37
  edit and write calls of an agent client, tokenized with the Qwen4 vocabulary. Every reply is legitimate, so every
  alarm is a false alarm. No recorded reply of ours loops: detection is tested on scripted streams
  (`engine/server/tests/test_loop_guard.cpp`) and needs the GPU stage G1 for real loops.
- **Expectation with tolerance:** periodic rule (a unit of up to 256 tokens, 4 repeats in a row, 96 tokens or more) 0
  alarms in 284 replies, so the rate is below 3/284 = 1.1% at 95%. Gram rule (32 tokens three times in 512; the plan's
  rule) 3 to 18 alarms in 247 with proxy tokens; real tokens should fall in that range.
- **Pass:** periodic rule under 2% false alarms (needs 150 replies, there are 284) and the hold-back of act mode delays
  fewer than 2% of the tokens. **Drop:** the periodic rule alarms on legitimate code.
- **Active tooling:** none besides the run (CPU only, `tona-loop-scan`, one thread, `nice`); counts are exact.

## Result

| Reply set | Replies | Periodic rule (4 repeats, 96 tokens) | Same at 3 repeats, 64 tokens | Gram rule | Replies with held tokens | Tokens held at some point | Longest hold |
|---|---:|---:|---:|---:|---:|---:|---:|
| Attempts (whole files) | 247 | 0 | 0 | 5 (2.0%) | 90 | 2,595 of 253,879 (1.0%) | 95 tokens |
| Edit and write calls | 38 | 0 | 0 | 1 | 17 | 294 of 18,481 (1.6%) | 42 tokens |

The periodic rule does not alarm on any of nine settings from 3 to 6 repeats and 64 to 192 tokens. The gram rule alarms on
2% of the attempts, which is why it only counts and logs and does not end a reply.

Not covered: real loops (none recorded; the 10 limit hits of Coder IQ1_M and 9 of Inkling on the quality items were not
kept as text), thinking blocks of our models, and agent sessions of a 1- or 2-bit build.

Reproduce: `tona-loop-scan <model.gguf> <corpus>` (corpus format of `tools/agent_corpus.py`).

## Test conditions (after the run; CPU-only exact counters, so a busy machine does not change them)

- CPU: AMD Ryzen 9 9950X 16-Core Processor, 16 cores / 32 threads
- GPU: AMD Ryzen 9 9950X 16-Core Processor, gfx1036, 2.0 GiB VRAM, 0.02 GiB held by others before the run, 0 % busy before the run, integrated
- GPU: AMD Radeon RX 9060 XT, gfx1200, 15.9 GiB VRAM, 14.61 GiB held by others before the run, 95 % busy before the run
- RAM: 60.5 GiB, 38.5 GiB available before the run
- OS: Fedora Linux 44 (Workstation Edition), kernel 7.3.4-200.fc44.x86_64 (x86_64)
- Driver and toolkit: hip 7.16.26385-0000000
- TONA_* variables: none set
- cgroup limits of this shell: none set
- Load average (1, 5, 15 min): 11.97, 10.64, 15.28
- CPU use by other programs over 0.5 s: 29.1 % of all threads, swap in use 8.0 GiB
- sandbox: no
- Commit: `92142090` (clean tree; measured before the rebase on the code of this commit, the counters are the same)
- Quiet check (2026-12-22 10:00:16): do not measure
  - do not measure: other programs use 33.8 % of all CPU threads
  - warning: load average 11.97 is high (it lags a minute)
  - do not measure: the GPU is 98 % busy
  - do not measure: 14.61 GiB of 15.9 GiB VRAM are held by others
