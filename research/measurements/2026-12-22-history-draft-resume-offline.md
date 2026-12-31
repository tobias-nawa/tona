# History drafts that resume after an inserted or changed span: exact count of accepted tokens (#1640)

Date: 2026-12-22

## Plan (written before the run)

- **Decision served:** whether `TONA_SUFFIX_RESUME` (copy pointer in `SuffixIndex`) goes to GPU tests for rc.9.
- **Scope:** recorded model output, tokenized with the real Qwen4 vocabulary (not the proxy pieces of the earlier
  count). Set A: 247 attempts of 78 exercises (whole-file rewrites, the context holds the task and earlier attempts).
  Set B: 37 `edit` and `write` calls of a foreign model in an agent client, the context is the request history.
- **Method:** `tona-sfx-policy --resume` feeds the recorded tokens through the real `SuffixIndex` code. Acceptance of a
  history draft depends only on token equality, so the count is exact for these recordings and needs no GPU.
  The drafter is not modeled; non-history tokens run at 2.6 tokens per pass for the overall figure.
- **Expectation with tolerance:** +10% accepted tokens on edit calls (set B), +5% on set A (earlier proxy count: +29%
  and +5.1%). Accepted-token counts are deterministic, so there is no tolerance for noise; the proxy tokens differ
  from real tokens, so the expectation holds within about 10 points.
- **Pass:** at least +10% accepted history tokens on set B and a resumed pass that brings more tokens than a drafter
  pass (2.6). **Drop:** below +5% on both.
- **Active tooling:** none besides the run (CPU only, one thread, `nice`). The machine was not quiet; the numbers are
  counters and do not depend on it.

## Result (`TONA_SUFFIX_MIN` 8, key 4, up to 7 drafts)

| Set | Output tokens | History share before | History share with resume | Resumed passes (tokens per pass) | Tokens per pass overall, before / with resume |
|---|---:|---:|---:|---|---:|
| A, attempts | 253,879 | 54.4% | 56.9% (+4.6% relative) | 1,960 (4.56) | 3.93 / 3.99 |
| B, edit and write calls | 18,481 | 37.9% | 46.4% (+22% relative) | 384 (5.95) | 3.25 / 3.44 |

At most 3 drafts per pass, the figures are 54.4 to 56.9% and 37.9 to 46.4% as well (tokens per pass overall 3.12 to 3.14
and 2.85 to 2.91). At most 15: 4.49 to 4.59 and 3.48 to 3.76. Limiting a resumed draft to 4 tokens is worse (A 3.96,
B 3.38 tokens per pass overall). Resumed passes sit at 4.6 and 6.0 tokens per pass, above the 2.6 of the drafter.

Reading: set B passes the bar, set A is just under the 5% line of the expectation (+4.6%, above the drop line).
Not covered: our own models in an agent client (no recording exists), and the cost of a wrong resumed draft against the
drafter pass it replaces, which only the GPU run shows.

Reproduce: `tona-sfx-policy <model.gguf> <corpus> --test 1000 [--resume]` (corpus format of `tools/agent_corpus.py`).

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
