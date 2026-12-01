# M-RoPE as a compile-time property of the vision profile: Ornith decode and vision tokens, 2026-11-30 (#46)

Commit `ffa37048` (B) moves M-RoPE out of the shared kernels: `FattnCfg::mrope` (Ornith only) and a separate prefill kernel
`k_qsa_prep_mrope`. Kernel text of all text-only profiles is unchanged (`scripts/isa-diff.py`: equal resources, equal code up to
PC-relative literals). Ornith is a text model too, so its decode must not get slower (rule 1), and the vision output must not change.

## Plan

### Check 1: Ornith text decode, A against B

- Scope: `scripts/ab.py`, workload `server`, targets `2000:400,64000:200` (the two README decode rows), ctx 262144 (service default),
  Ornith 1.5 35B Q4_K_M, MTP head from the model file (`--drafter none`), default plan. A = build of `4e4d597e` (parent of the M-RoPE
  commits; the YaRN fix of main, #71, is a no-op with YaRN off), B = build of `ffa37048`. 2 to 4 rounds AB/BA, `--margin 0.5`; ab.py stops
  when decided. Exclusive queue job. Then a second, identity run with `TONA_DETERMINISTIC=1`, targets `2000:200,64000:100`, 2 rounds:
  the output SHA of every round must be equal in both arms.
- Expected duration: speed run 15 to 25 min (per start: load about 1 min, 64K prefill about 25 s, decode 6 s; two starts per round, plus
  one discarded warm-up start); identity run about 12 min.
- Expectation: decode B against A within -0.5 .. +0.5 % at both points (README rates 117 and 66 tok/s; known A/A spread 0.2 to 0.4 %,
  `2026-11-20-ornith-bolt-clean-state.md`); prefill within +-1 %. Source: B adds one read of a `MegaParams` field per attention prep op;
  resources of every kernel are equal. Identity: SHAs equal.
- Decision: inside the interval, B is kept as is. B slower than -0.5 %: make the read free for text-only requests (no read at delta 0, or
  a separate text-only Ornith instantiation) and measure again (drop/keep rules, principle 8).
- Active tooling: `TONA_DETERMINISTIC=1` in the identity run only; `TONA_DESKTOP_GUARD` as set by the queue; no profilers.

### Check 2: vision tokens unchanged

- Scope: `tona-server` Ornith + BF16 mmproj, ctx 32768, `TONA_DETERMINISTIC=1`, greedy, `max_tokens` 48, one server start per build,
  old head `8274b5ec` (built in its own worktree) against new head `ffa37048`. Five questions of `bench/vision/`: `ui-mobile-cart` (390x700,
  small), `chart-bar-months` (900x550), `web-landing-nav` (1920x1080, large), `hard-dense-page` (1700x760, dense text), `multi-three-ui`
  (three images in one prompt). Compared: answer text, prompt tokens, image tokens.
- Expected duration: about 5 min per server start including load; gpu queue job.
- Expectation: identical answers and token counts for all five. Source: the refactor changes no arithmetic of the M-RoPE path; the
  rotation per pair is the same function, only the kernel instantiation differs. Any difference is a finding (bit-identity check, no tolerance).
- Active tooling: `TONA_DETERMINISTIC=1`.

### Test conditions

`tools/hw_report.py` before the runs (commit `ffa37048`, clean tree):

```
- CPU: AMD Ryzen 9 9950X 16-Core Processor, 16 cores / 32 threads
- GPU: AMD Radeon RX 9060 XT, gfx1200, 15.9 GiB VRAM, 1.23 GiB held by others before the run, 0 % busy before the run
- RAM: 60.5 GiB, 53.5 GiB available before the run
- OS: Fedora Linux 44 (Workstation Edition), kernel 7.3.4-200.fc44.x86_64 (x86_64)
- Driver and toolkit: hip 7.16.26385-0000000
- TONA_* variables: none set
- Load average (1, 5, 15 min): 1.24, 2.55, 3.2
- CPU use by other programs over 0.5 s: 0.9 % of all threads, swap in use 5.72 GiB
```

`tools/quiet_check.py` is run by each job before and after (results below).

### Check 3: image prompt across the hot/cold KV border, checkpoint version 4 (added for the pull request)

Source of the checks: `tools/select_checks.py` asks for a long-context run and a pressure series because of `mega_rope.h`, `mega_seq.*`,
`prefill_kv_split.h` and `checkpoint_file.*`. The long-context run is not needed (Coder kernels identical by `isa-diff`, text requests carry
rope delta 0, the 64K Ornith runs above cover text). Two gaps remain that the change really touches, and the pressure series is replaced by checks of
what it changed (checkpoint version 4).

- **3a, image across the border** (`/var/tmp/claude/w59/chk.py bigimg split hot`, gpu queue job). Ornith Q4_K_M, `TONA_DETERMINISTIC=1`, greedy,
  `max_tokens` 48. One prompt: code corpus filler of (border - 240) tokens, then `chart-bar-months` (478 image tokens), then the question; the image
  rows straddle the border between the VRAM part and the pinned-RAM part of the KV cache (`launch_qsa_prep_cut` splits the prefill chunk there and
  moves the M-RoPE axes with it). Arm `split`: default setup, ctx 262144, hot head as logged by the server (expected 128,000 cells). Arm `hot`: the
  same prompt, ctx 140000 and `TONA_KV_VRAM_GB=3`, every cell in VRAM. Decision: answer text and usage equal and the answer correct (Sep): the split
  path with axes is sound; any difference is a finding in `prefill_kv_split.h`. Expected duration: 2 starts of about 40 s plus a 130K prefill of
  about 50 s each: 5 min. Expectation source: the cut moves `qfull`, `qn`, `g`, `tk`, `tv` and (new) the axes by the same token count; the unit test `gpu_qsa_mrope` checks the axes against a single launch, the cut itself has no image test yet.
- **3b, version 3 file** (`test_checkpoint_file`, unit test, no GPU): a file in the version 3 layout (head without `rope_delta`) is refused by
  `read_checkpoint` and `read_checkpoint_tokens` (the prompt is computed again); the delta of a version 4 file survives the round trip.
- **3c, stash and restore** (`chk.py stash coder|ornith`, gpu queue job): `TONA_SEQS=1`, `TONA_PREEMPT_QUANTUM_MS=300`, `TONA_DETERMINISTIC=1`,
  ctx 32768. Request A (Coder: code explanation, 240 tokens; Ornith: image of `chart-bar-months` with a description request, 240 tokens, so
  the rope delta is not 0) runs alone on one start, and on a second start together with a short request B that arrives 0.8 s later and forces the
  engine to park A (stash to RAM) and resume it. Decision: A's text and usage identical in both starts; `/status` `parked` above 0 proves that the
  preemption happened (otherwise the quantum is lowered and the run repeated). Expected duration: 2 starts per model, Coder load about 1 to 2 min:
  10 min in total.
- **3d, `just test-gpu`** on `7093f551`: ctest of the whole build with the models and the API test.

## Results

Builds: A = `4e4d597e` (build string `v0.1.0-34-g4e4d597ede`), B = `ffa37048` (the build string reads `8274b5ecd1-dirty`: it is the `git describe`
of the configure step, taken before the commit; the sources are those of `ffa37048`, `isa-diff.py` ran on this build). Port 8095, ctx 262144,
Ornith slots and desktop VRAM as in the ab.py logs (1.9 GiB held by others). `quiet_check.py` before and after every job warned about
1.9 GiB VRAM held by others, light swapping and, before the first job, a load average of 8 (builds of others); after the vision job it said
"do not measure" (load 32 from another job). Not a problem for the vision job (bit identity, no rate); the speed jobs were exclusive queue jobs.

### Check 1: Ornith text decode

First run (`speed`, 4 rounds, margin 0.5 %) left the decode CIs open (+-0.6 %), so a second run (`speed2`, `--min-rounds 6 --max-rounds 10`, same
setup) decided. Decode, B against A, 10 rounds AB/BA (one round was a discarded warm-up of A first):

| Metric | A median (range) | B median (range) | B vs A, mean [CI] | Verdict |
|---|---|---|---|---|
| decode@2000 | 118.0 (117.4-118.4) tok/s | 117.8 (115.0-118.1) tok/s | -0.30 % [-1.15, +0.55] (median -0.17 %) | equal after round 4; round 7 is one B start at 115.0 (-2.69 %), the other nine rounds lie between -0.39 and +0.44 % |
| decode@64000 | 66.0 (64.3-66.0) tok/s | 65.8 (65.7-66.0) tok/s | +0.15 % [-0.71, +1.00] | equal after round 6 (round 7 is the A start at 64.3) |
| prefill@2000 | 2770.4 tok/s | 2769.3 tok/s | -0.09 % [-0.56, +0.37] | inside +-1 % (round 1, the first start, -1.07 %: off plan) |
| prefill@64000 | 3166.6 tok/s | 3165.9 tok/s | -0.01 % [-0.33, +0.31] | equal after round 6 |

First run, 4 rounds: decode@2000 -0.27 %, decode@64000 -0.12 %, prefill@2000 -0.35 %, prefill@64000 +0.01 % (all inside the expectation, CIs open).
Tokens per pass equal in all rounds (2.47 at 2K, 2.06 at 64K), expert cache counts equal, output SHA equal and stable in both arms
(`f2d05d9d03aec21a` at 2K, `0039a99719961ef8` at 64K).

Identity run (`TONA_DETERMINISTIC=1`, targets `2000:200,64000:100`, 2 rounds): SHA of A and B equal and stable at both sizes
(`89393618b6071c97` at 2K, `3056f70cd775a926` at 64K), expert cache counts equal.

Verdict: inside the plan (-0.5 .. +0.5 %), B is not slower. The read is not made free: no change needed. Not measured: other contexts (16K, 128K),
whose attention prep op is the same code.

### Check 2: vision tokens unchanged

`TONA_DETERMINISTIC=1`, one server start per head, `8274b5ec` (old) against `ffa37048` (new):

| Question | Images | Prompt tokens | Image tokens | Answer | Old = new |
|---|---|---|---|---|---|
| `ui-mobile-cart` | 1, 390x700 | 294 | 266 | $84.50 | identical |
| `chart-bar-months` | 1, 900x550 | 504 | 478 | Sep | identical |
| `web-landing-nav` | 1, 1920x1080 | 1260 | 1224 | 5 | identical |
| `hard-dense-page` | 1, 1700x760 | 1300 | 1274 | export | identical |
| `multi-three-ui` | 3 | 1097 | 1067 | Notifications | identical |

Answer texts (48 tokens, compared in full), prompt token counts and image token counts are equal for all five; all five answers are correct.
The old build is a worktree of `8274b5ec` built for this check. Decision: the refactor leaves the vision output unchanged.

### Check 3 results (head `7093f551` plus the unit test `fb18e2bb`)

The quiet check before and after the GPU jobs warned about VRAM held by others and light swapping (rates are not the question here).

| Check | Result |
|---|---|
| 3a, image across the border, arm `split` (ctx 262144, hot head 128,000 of 262,144 cells), arm `hot` (ctx 140000, 140,000 of 140,000 cells) | Prompt 128,247 tokens: 127,751 filler tokens, then the image (478 rows, cache cells about 127,760 to 128,240, so the border at 128,000 lies inside the image), then the question. Question 1 ("highest bar", 1 token): `Sep` in both arms, usage equal. Question 2 ("describe in two sentences", 48 tokens): text byte-identical in both arms (it names the title and the months and puts the peak of about 82k EUR in September, correct), usage equal (128,245 prompt, 48 completion tokens). Prefill and 48 tokens took 56.9 s and 56.8 s |
| 3b, version 3 file | `test_checkpoint_file` passes with the new test: a hand-written version 3 file (head without `rope_delta`) is refused by `read_checkpoint` and `read_checkpoint_tokens`; a version 4 file keeps `rope_delta` -37 through the round trip |
| 3c, stash and restore, Ornith with an image (rope delta not 0) | A (image + description, 240 tokens) alone and A with B (a short text request that arrived 0.8 s later, `TONA_SEQS=1`, quantum 300 ms): text and usage of A identical; `/status` showed `parked` 1, so A was parked and resumed; B answered |
| 3c, stash and restore, Coder text | The same with a 240-token code explanation: A identical, `parked` 1 |
| 3d, `just test-gpu` on `7093f551` | ctest 122 of 122 passed, the API test of `_api-test` `all ok` |

Finding on the way: `just test-gpu` left its `tona-server` of the API test running (the trap of the recipe kills the `systemd-run` wrapper, not the
server in its scope); it held the GPU lock of the queue after the job had ended and was stopped by its PID.
