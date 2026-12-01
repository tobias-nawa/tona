# 2026-11-29: vision yardstick, llama.cpp b11876 (#46)

Question: what do image input, encoder time and image prefill cost today in llama.cpp for the three models Tona ships with a
vision tower, and does the answer quality hold on screenshots? The numbers are the floor Tona's own encoder must beat and
the quality reference for it. Decision they feed: [72-vision-proposal.md](../72-vision-proposal.md) (token cap D5, tower
residence D2, expected rates).

## Plan

Written before the full run; one smoke test on the Ornith server (one 1080p screenshot, one small image, to check that the
timing lines parse) came first and gave the values that shaped the expectation below (about 1.5 s encoder for the 1080p image).

**Scope.** Machine: a rented cloud host with one RTX 5060 Ti 16 GB (`CUDA_VISIBLE_DEVICES=0`, sm_120), 64-core EPYC, 503 GiB RAM.
llama.cpp `b11876-mix-ec42614` (`llama-server`, CUDA 13 build), `-c 16384 --jinja -lv 4`, default fit (experts partly on the CPU,
nobody set `--n-cpu-moe`), `--mmproj` with the published BF16 `mmproj`. Image set: `bench/vision/` (20 generated screenshots,
one question each, checkable answer). Per run: 4 rounds over the 20 images, round 0 is the warm-up and dropped, rounds 1 to 3
are measured (60 requests per run), temperature 0, 48 output tokens, thinking off (`enable_thinking: false`), `cache_prompt`
false so every request encodes its image. Runs: (1) Ornith 1.5 35B Q4_K_M, (2) Coder IQ1_M (58 GB, two shards), (3) Bolt 74B,
(4) Ornith with `--image-min-tokens 1024`, (5) Ornith with `--image-max-tokens 1024`. Duration: about 3 to 10 minutes per run
plus model load; the cold load of the Coder is the unknown.

**What is measured.** Per request: `usage.prompt_tokens` with and without the image (image token count); encoder time =
timestamp of "decoding image batch" minus timestamp of "encoding mtmd batch" in the server log (includes the CPU-side
preprocessing that happens before the batch is encoded: we cannot separate it); image prefill = the server's
"image decoded in N ms" (the language model's pass over the image tokens); total `prompt_ms` and decode rate from the
server's `timings`. Correct = the accepted string appears in the answer. Prefill and decode are named: these are **prefill**
times for the image tokens (batch of all image tokens, one pass), decode rates are for the 2 to 4 answer tokens and not
meaningful.

**Expectation.**
- Quality: Ornith 18 to 20 of 20 right per round (the questions are short readable facts; tolerance of 2 for the small Rust code
  and the 1080p page). Coder IQ1_M: lower than Ornith, 14 to 20 (ISTA says vision was kept, the quant is 1.x bit); Bolt 16 to 20.
  Source: judgment from the cards, no earlier measurement.
- Image tokens: `(H/32) x (W/32)` after resize to multiples of 32 within the bounds (min 8,192 px, max 4,194,304 px): 1100x260
  px gives about 280 tokens, 1920x1080 about 2040 (smoke test: 2040 and 2042).
- Encoder time: grows faster than linearly with tokens (attention is quadratic in patches); smoke test 1366 to 1490 ms at 2040
  tokens. The ideal at the card's peak would be far lower (flop count in the proposal), so a large gap to the ideal is expected.
  Tolerance: a factor 1.3 between rounds.
- Image prefill: depends on the CPU-offloaded experts; expect a floor of a few hundred ms per image regardless of size.
- Spread between rounds: under 5 %.

**Active tooling.** `llama-server -lv 4` (debug log level, prints the timestamps used), no profilers, no `TONA_*` variables
(the engine is not involved), no flash-attention or mmproj-offload flags changed (defaults: mmproj on GPU).
Test conditions per run: `tools/hw_report.py` and `tools/quiet_check.py` before, `--compare` after.
**Known flaw:** the "after" quiet check ran while the server was still up, so it reports the server's own VRAM and load as
disturbance; the "before" check (taken with an idle machine) is the one that counts. The host is a shared cloud machine: other
tenants are not visible from inside.

## Test conditions

- CPU: AMD EPYC 7742 64-Core Processor, 64 cores / 128 threads
- GPU: NVIDIA GeForce RTX 5060 Ti, 15.9 GiB VRAM, 0.0 GiB held by others before the run
- GPU: NVIDIA GeForce RTX 5060 Ti, 15.9 GiB VRAM, 0.0 GiB held by others before the run
- RAM: 503.5 GiB, 372.3 GiB available before the run
- OS: Ubuntu 24.04.5 LTS, kernel 6.8.0-138-generic (x86_64)
- Driver and toolkit: cuda 13.2, nvcc 13.2, NVIDIA driver 595.104.02
- TONA_* variables: none set
- cgroup limits of this shell: MemoryMax=241.7G, MemorySwapMax=0.0G
- Load average (1, 5, 15 min): 1.02, 0.94, 0.99
- CPU use by other programs over 0.5 s: 0.0 % of all threads, swap in use 0.0 GiB
- sandbox: yes (/.dockerenv exists)
- Commit: `unknown` (unknown tree)
- Model: `Ornith-1.5-35B-Q4_K_M.gguf`, 20.2 GiB (unknown model, run with --hash)
- Second GPU of the host unused. The model line above is the Ornith run; the others ran on the files named in the plan.
- Raw runs: `2026-11-29-vision-yardstick-<run>.jsonl` next to this file (`ornith`, `coder`, `bolt`, `ornith-min1024`,
  `ornith-max1024`; round 0 is the warm-up). The build is the prebuilt llama.cpp `b11876`, not ours; no Tona commit is involved.
- `quiet_check.py` before each run: `ok` for Ornith, Bolt, `ornith-min1024`, `ornith-max1024`; **`warning` for the Coder run**
  (load average 35 at the start: the tail of the previous run's server shutdown and page-cache work on this host, one minute
  lagging average; CPU use of others 0 %). The Coder numbers are therefore marked: they are as tight as the others (spread
  under 2 %), but they were not taken on a verified quiet start. The "after" checks are not usable (flaw named in the plan).

## Results

What is "encoder" and "image prefill": see the plan. All times are per image, mean over 3 rounds with (min-max); the
answer decode rate is not reported, answers are 2 to 4 tokens. Image prefill is a **prefill** of the image tokens in the
language model with the experts that do not fit in VRAM on the CPU (default fit: Ornith 41 of 42 layers on the GPU, Coder 49/49
layers reported on the GPU with experts partly on the CPU, Bolt 89/89): it is not what Tona's engine does on its reference.

### Per run

| run | correct per round (of 20) | image tokens, whole set | encoder ms, whole set (mean, min-max over 3 rounds) | image prefill ms, whole set | mean encoder ms per image | mean image prefill ms per image |
|---|---|---|---|---|---|---|
| ornith | [20, 20, 20] | 8825 | 2885 (2870-2897) | 13586 (13532-13675) | 144 | 679 |
| coder | [20, 20, 20] | 8825 | 2954 (2929-2995) | 30459 (30384-30527) | 148 | 1523 |
| bolt | [19, 19, 19] | 8945 | 2494 (2488-2504) | 18965 (18960-18975) | 125 | 948 |
| ornith-min1024 | [20, 20, 20] | 22245 | 9649 (9634-9659) | 32542 (32484-32579) | 482 | 1627 |
| ornith-max1024 | [20, 20, 20] | 7793 | 1910 (1909-1912) | 12252 (12234-12275) | 96 | 613 |

### Per image (default bounds, three models)

| image | tokens (Ornith, Coder) | Ornith encoder ms | Ornith image prefill ms | Coder encoder ms | Coder image prefill ms | Bolt tokens | Bolt encoder ms | Bolt image prefill ms |
|---|---|---|---|---|---|---|---|---|
| ui-login-error | 450 | 109 (108-111) | 624 (620-631) | 112 (108-115) | 1412 (1406-1422) | 450 | 106 (106-106) | 892 (891-895) |
| ui-settings-toggles | 290 | 56 (56-56) | 549 (549-550) | 56 (56-56) | 1267 (1259-1279) | 290 | 59 (59-59) | 739 (738-740) |
| ui-table-orders | 327 | 68 (68-68) | 558 (556-562) | 76 (68-90) | 1260 (1259-1262) | 327 | 68 (68-68) | 791 (785-800) |
| ui-delete-dialog | 402 | 91 (90-91) | 615 (614-615) | 91 (91-91) | 1406 (1404-1407) | 402 | 89 (89-89) | 873 (868-880) |
| ui-dashboard-cards | 308 | 63 (63-63) | 563 (563-564) | 67 (63-76) | 1264 (1252-1272) | 308 | 64 (64-64) | 783 (778-790) |
| ui-mobile-cart | 266 | 52 (52-52) | 560 (558-562) | 52 (52-52) | 1218 (1215-1224) | 266 | 53 (53-54) | 738 (736-739) |
| code-python-retries | 422 | 100 (100-100) | 606 (604-610) | 110 (100-130) | 1378 (1372-1388) | 422 | 93 (93-93) | 879 (875-883) |
| code-js-off-by-one | 252 | 48 (48-48) | 546 (542-554) | 48 (48-48) | 1199 (1187-1215) | 277 | 55 (55-55) | 745 (737-750) |
| code-css-colors | 354 | 75 (74-75) | 578 (574-584) | 76 (75-77) | 1307 (1298-1316) | 354 | 76 (75-76) | 804 (796-808) |
| code-rust-function | 342 | 73 (73-73) | 571 (567-577) | 73 (73-73) | 1248 (1246-1250) | 342 | 73 (73-73) | 789 (783-794) |
| term-pytest-summary | 274 | 53 (53-53) | 542 (537-550) | 58 (53-69) | 1219 (1212-1231) | 274 | 54 (54-55) | 709 (708-710) |
| term-rustc-error | 312 | 63 (63-63) | 559 (555-566) | 63 (63-63) | 1257 (1253-1264) | 312 | 65 (64-65) | 761 (761-762) |
| term-git-log | 227 | 44 (44-44) | 511 (507-519) | 53 (43-71) | 1136 (1129-1150) | 272 | 54 (54-54) | 756 (752-761) |
| term-docker-ps | 240 | 45 (45-45) | 508 (505-515) | 51 (45-63) | 1087 (1077-1101) | 290 | 60 (59-60) | 727 (723-734) |
| chart-bar-months | 478 | 122 (120-123) | 613 (613-614) | 126 (123-130) | 1397 (1390-1406) | 478 | 110 (110-110) | 887 (883-894) |
| chart-line-series | 478 | 124 (123-126) | 623 (619-631) | 123 (123-124) | 1438 (1433-1447) | 478 | 113 (112-113) | 913 (908-920) |
| chart-pie-languages | 478 | 121 (120-123) | 617 (611-629) | 120 (120-120) | 1400 (1399-1402) | 478 | 110 (110-110) | 883 (881-886) |
| chart-barh-engines | 478 | 120 (120-120) | 616 (612-623) | 120 (120-120) | 1401 (1400-1403) | 478 | 110 (109-110) | 906 (904-908) |
| web-pricing | 405 | 94 (94-94) | 606 (602-613) | 94 (94-94) | 1366 (1360-1376) | 405 | 89 (89-89) | 849 (848-850) |
| web-landing-nav | 2042 | 1366 (1356-1372) | 2621 (2619-2624) | 1384 (1370-1409) | 5798 (5791-5811) | 2042 | 994 (990-1004) | 3543 (3538-3550) |

Image tokens include 2 special tokens (vision start and end). Bolt uses its own bounds (min 262,144 px, max 3,407,872 px,
patch 16) and so upsizes small images: 272 tokens for the 800 x 290 git log where the Qwen towers give 227.

## Findings

1. **Quality.** Ornith and the Coder IQ1_M answered all 20 questions right in all 3 rounds (60 of 60 each); Bolt 19 of 20 in
   every round (`term-rustc-error`: answers "20" for the line number that is 27 in the picture, the same wrong answer three
   times). Inside the plan's tolerance, above its Coder expectation (14 to 20): the 1.x-bit pruned Coder keeps the vision
   pathway as ISTA states. **The set is too easy to separate models or settings**: every image is legible at native size, so
   it can only show a failure, not a small difference. A harder set (small text, 4K screens, UI element grounding) is needed
   before the CPU reference and our encoder are compared; the 20 images remain the smoke gate.
2. **Image tokens** follow `(H/32) x (W/32)` plus 2: 227 (800 x 290 px) to 2042 (1920 x 1080). The set has 8,825 tokens
   (mean 441 per image) for the Qwen towers.
3. **Encoder time** (includes CPU preprocessing, see plan): 44 to 124 ms for 227 to 478 tokens, **1366 ms (1356-1372) for the
   1080p page (2042 tokens, about 8,170 patches)** (Coder 1384, Bolt 994 with its own tower). It grows faster than linearly.
   Effective rate by the flop model of the proposal (Qwen tower, `0.82 GFLOP x P + 4 x P^2 x 1152 x 27`): 19 TFLOPS for the
   small images, 11 TFLOPS for the 1080p page, on a GPU whose BF16 peak is several times that. The encoder is not the main
   cost: it is 17.5 % of encoder plus image prefill for Ornith (2885 of 16,471 ms per set), 8.9 % for the Coder.
4. **Image prefill** (language model over the image tokens) dominates: a linear fit over the 20 images gives
   Ornith 162 ms + 1.17 ms per token (853 tokens/s marginal), Coder 379 ms + 2.59 ms per token (386 tokens/s), Bolt
   236 ms + 1.59 ms per token (628 tokens/s). These marginal prefill rates are far below what Tona measures on its
   reference with its own MoE prefill (offer rows: Ornith 2.6 to 4.1 K tokens/s, Coder about 1.85 K, Bolt 1.4 to 1.6 K;
   different GPU, so not a like-for-like ratio). A screenshot of 440 tokens costs 0.68 s (Ornith) to 1.5 s (Coder) in llama.cpp.
5. **Token bounds are the biggest lever and they cost no quality here.** `--image-max-tokens 1024`: all 20 right in all
   rounds, set tokens 7,793 (the 1080p page drops from 2042 to 1010 tokens), its encoder time from 1366 to 398 ms and its
   image prefill from 2621 to 1307 ms; the other 19 images are unchanged. `--image-min-tokens 1024` (the setting llama.cpp
   recommends for Qwen-VL grounding): all 20 right, but 22,245 tokens for the set (2.5 times), encoder 9,649 ms (3.3 times) and
   image prefill 32,542 ms (2.4 times): small images are upscaled to 1024 tokens for no gain on this set. Whether
   the minimum matters for grounding tasks (clicking coordinates) is not tested here.
6. **Plan check.** Quality inside expectation (Ornith 20 of 18-20, Coder 20 of 14-20, Bolt 19 of 16-20); token counts as
   predicted; encoder 1366 ms at 2042 tokens (expected 1.3 to 1.5 s from the smoke test): as expected; spread between rounds
   under 2 % everywhere (expectation under 5 %). Image prefill floor of a few hundred ms: confirmed (fit intercepts 162 to 379 ms).
   Nothing outside the expectation except the weak separation power of the set (finding 1).
7. **Caveats.** One GPU model, one shared host; llama.cpp's experts on the CPU make "image prefill" a property of this
   setup. Numbers are inputs to the proposal's rate estimates and to the Phase B baseline; they do not go into
   BENCHMARKS.md as Tona rates (no Tona run). The encoder times include preprocessing on the CPU; a split needs a build with
   `mtmd` timing output or our own CPU reference.

## Planned runs (not done)

- Inkling 2 Mini (IQ3_S 11.43 GB + mmproj 0.64 GB): needs llama.cpp b12611 or newer; the VM has b11876. Run after a newer
  build exists on the VM (build of llama.cpp is a decision for the coordinator, no dependency change in the repository).
- Harder set (finding 1) and the grounding check with `--image-min-tokens`.
- The same set against Tona's CPU reference and HIP encoder (Phase B).

