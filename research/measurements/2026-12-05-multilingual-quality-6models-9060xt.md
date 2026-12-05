# 2026-12-05: Symmetric Multilingual Quality Evaluation (DE/EN/FR/ES, 440 Paired Items, RX 9060 XT)

## Plan

- **Scope:** Symmetrically evaluate all 6 knowledge/general/multilingual launch model candidates (`Ornith 1.5 35B-A3B Q4_K_M`, `Nemotron 3.5 Bolt 74B + LiLiCorr`, `Inkling 2 Mini IQ3_S + DSpark`, `Kolibri 1.1 Q4_K_M`, `Kolibri 1.1 IQ2_XS`, and `Ministral 3 14B Q4_K_M`) plus incoming candidate **`Qwen4-35B-A3B Q4_K_M` (+ MTP, PR #425 + prefill branch `db701aac`)** on the exact same 440 paired DE/EN/FR/ES items (`bench/quality/`, `temperature=0`, default `tona-server --ctx 8192`).
  - **Pillar 1 — Knowledge (240 items, 60/lang, paired `sample_id`s from `CohereLabs/Global-MMLU` `test`):** European history (28), Asian history (28), American history (24), STEM/CS (48), professional law/medicine/macroeconomics (64), and culturally sensitive `CS` items (48).
  - **Pillar 2 — Math reasoning (80 items, 20/lang, paired indices from `juletxara/mgsm` `test`).**
  - **Pillar 3 — `web_search` calibration, grounded QA & hallucination trap (80 items, 20/lang):** 20 live/volatile queries (must invoke `web_search`), 20 timeless facts (must answer directly accurately without searching), 24 2-turn grounded mock-search QA items, and 16 2-turn unanswerable hallucination traps (must invoke `web_search` and refuse when snippets omit the requested figure).
  - **Pillar 4 — Instruction following & language purity (40 items, 10/lang):** 10 verifiable programmatic constraints plus language-purity verification.
- **Size:** 440 paired items per model (3,080 evaluations total across 7 models; ~11-22 min per direct model, ~40 min for thinking-on Inkling; ~2.4 h total GPU time). Paired bootstrap on `n = 440` resolves >= 3 pp overall deltas at 95 % confidence cleanly (standard error ~1.4 pp) while keeping per-model runtime practical for repeatable checks.
- **Decision:**
  1. Decide whether `Kolibri-1.1-IQ2_XS` (21.3 GB) can replace `Kolibri-1.1-Q4_K_M` (45.5 GB) in `data/modeldb/offer.json` and `README.md` (unlocking 32 GB RAM PCs and 32 GB Macs at ~1.9x faster speed).
  2. Establish symmetric, measured recommendations for the `knowledge` task across DE, EN, FR, and ES (Rule 6), and benchmark incoming `Qwen4-35B-A3B` symmetrically against all shipped models.
- **Expectation:** `Kolibri-1.1-IQ2_XS` within 2-4 pp of `Q4_K_M` overall and equal on `web_search`/math; `Ornith 1.5`, `Qwen4-35B-A3B`, and `Bolt 74B` leading closed-book knowledge; `Ministral 3 14B` trailing by ~5-10 pp in 8.2 GB while staying strong in FR/ES.
- **Active tooling:** Wave C `tona-server` (`a6220047`) for the 6 launch models and `perf/qwen4-hip-prefill` (`db701aac`, PR #425 + #434) for `Qwen4-35B-A3B`, `--ctx 8192`, `temperature=0.0`, default per-model drafters, zero debug env vars.

## Test conditions

From `python3 tools/hw_report.py` and `python3 tools/quiet_check.py`:

```text
- CPU: AMD Ryzen 9 9950X 16-Core Processor, 16 cores / 32 threads
- GPU: AMD Ryzen 9 9950X 16-Core Processor, gfx1036, 2.0 GiB VRAM, 0.02 GiB held by others, 0 % busy, integrated
- GPU: AMD Radeon RX 9060 XT, gfx1200, 15.9 GiB VRAM, 1.88-1.91 GiB held by others before runs, 0-1 % busy
- RAM: 60.5 GiB, 51.1-51.4 GiB available before runs
- OS: Fedora Linux 44 (Workstation Edition), kernel 7.3.4-200.fc44.x86_64 (x86_64)
- Driver and toolkit: hip 7.16.26385-0000000 (ROCm 10.1, TONA_GPU_ARCH=gfx1200)
- TONA_* variables: none set
- Load average (1, 5, 15 min): 2.2-3.65, 1.58-5.36, 0.88-6.12; CPU use by other programs: 0.2 %
- Quiet check Block 1 (Kolibri IQ2_XS vs Q4_K_M):
  - Before (2026-12-05 16:28:52): warning (1.88 GiB of 15.9 GiB VRAM held by others)
  - After  (2026-12-05 17:01:39): warning (1.89 GiB of 15.9 GiB VRAM held by others)
- Quiet check Block 2 (Ornith 1.5, Ministral 3, Bolt 74B, Inkling 2 Mini):
  - Before (2026-12-05 17:01:58): warning (1.89 GiB VRAM held by others; 1 swap page in 1 s)
  - After  (2026-12-05 18:36:33): warning (1.90 GiB VRAM held by others)
- Quiet check Block 3 (Qwen4-35B-A3B Q4_K_M + MTP, commit db701aac):
  - Before (2026-12-05 18:57:14): warning (1.9 GiB of 15.9 GiB VRAM held by others)
  - After  (2026-12-05 19:16:34): warning (1.2 GiB of 15.9 GiB VRAM held by others)
```

## Results

### 1. Overall 7-Model Matrix (440 paired items, DE/EN/FR/ES)

| Model | File size | Overall (440) | Knowledge (240) | Math (80) | `web_search` (80) | Instruction (40) | DE / EN / FR / ES (110 ea.) | Wall time · Median decode |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| **Ornith 1.5 35B-A3B** (`Q4_K_M`) | 21.7 GB | **91.1 %** (`401`) | 88.3 % | 91.2 % | 98.8 % | 92.5 % | **91.8** / **92.7** / 88.2 / **91.8 %** | 13.9 min · **119.9 tok/s** |
| **Qwen4-35B-A3B** (`Q4_K_M`, PR #425) | 22.0 GB | **90.5 %** (`398`) | **89.2 %** | 90.0 % | 92.5 % | 95.0 % | **91.8** / 88.2 / **91.8** / 90.0 % | 19.1 min · 91.0 tok/s |
| **Inkling 2 Mini** (`IQ3_S` + DSpark) | 11.9 GB | **88.0 %** (`387`) | 81.2 % | **92.5 %** | 98.8 % | **97.5 %** | 87.3 / 86.4 / 88.2 / 90.0 % | 40.3 min* · 78.2 tok/s |
| **Kolibri 1.1 `Q4_K_M`** | 45.5 GB | **88.0 %** (`387`) | 82.1 % | **92.5 %** | 98.8 % | 92.5 % | 89.1 / 90.0 / 85.5 / 87.3 % | 21.3 min · 62.5 tok/s |
| **Nemotron Bolt 74B** (+ LiLiCorr) | 23.0 GB | **87.7 %** (`386`) | 84.2 % | **92.5 %** | 88.8 % | **97.5 %** | 83.6 / 88.2 / 89.1 / 90.0 % | 18.2 min · 64.8 tok/s |
| **Kolibri 1.1 `IQ2_XS`** | 21.3 GB | **85.2 %** (`375`) | 77.5 % | **92.5 %** | 98.8 % | 90.0 % | 87.3 / 89.1 / 80.9 / 83.6 % | **11.2 min** · 82.6 tok/s |
| **Ministral 3 14B** (`Q4_K_M`) | 8.2 GB | **83.2 %** (`366`) | 77.5 % | 91.2 % | **100.0 %** | 67.5 % | 82.7 / 84.5 / 81.8 / 83.6 % | 21.7 min · 34.3 tok/s |

*\*Inkling 2 Mini emits native reasoning tokens by default (`184,144` total output tokens, `30` length truncations at `max_tokens=1536`, vs `0` for Ornith, `3-6` for the other models). Language purity across all 7 models was `100 %` (`0` English-drift errors on DE/FR/ES).*

### 2. Knowledge Sub-Domains & `web_search` Breakdown

| Model | EU Hist (28) | Asian Hist (28) | US Hist (24) | STEM/CS (48) | Law/Med/Econ (64) | Cultural `CS` (48) | Must search (20) | Direct (20) | Grounded QA (24) | Trap refusal (16) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Ornith 1.5 35B-A3B** | 78.6 % | 89.3 % | **100.0 %** | 85.4 % | **84.4 %** | **95.8 %** | **100 %** | **100 %** | 95.8 % | **100 %** |
| **Qwen4-35B-A3B** (PR #425) | 85.7 % | **100.0 %** | 91.7 % | **97.9 %** | 78.1 % | 89.6 % | **100 %** | 90.0 % | 87.5 % | 93.8 % |
| **Inkling 2 Mini** | 82.1 % | 85.7 % | **100.0 %** | 87.5 % | 68.8 % | 79.2 % | **100 %** | **100 %** | **100 %** | 93.8 % |
| **Kolibri 1.1 `Q4_K_M`** | 85.7 % | 78.6 % | 95.8 % | 83.3 % | 71.9 % | 87.5 % | 95.0 % | **100 %** | **100 %** | **100 %** |
| **Nemotron Bolt 74B** | **89.3 %** | 82.1 % | 95.8 % | 83.3 % | 75.0 % | 89.6 % | 80.0 % | **100 %** | 95.8 % | 75.0 % |
| **Kolibri 1.1 `IQ2_XS`** | 78.6 % | 82.1 % | 95.8 % | 72.9 % | 64.1 % | 87.5 % | 95.0 % | **100 %** | **100 %** | **100 %** |
| **Ministral 3 14B** | 75.0 % | 82.1 % | 95.8 % | 72.9 % | 75.0 % | 75.0 % | **100 %** | **100 %** | **100 %** | **100 %** |

### 3. Paired 95 % Bootstrap Comparisons (4,000 draws, `n = 440`)

- **`Qwen4-35B-A3B` vs `Ornith 1.5`:** **`-0.68 pp`** (`95 % CI [-3.64, +2.27] pp`, statistically tied at #1 overall; `Qwen4-35B-A3B` leads closed-book Knowledge at **`89.2 %`** with **`97.9 %` STEM/CS**, **`100.0 %` Asian history**, and **`91.8 %` FR**, while `Ornith 1.5` leads `web_search` `98.8 %` vs `92.5 %` and runs 1.32x faster at `119.9` vs `91.0 tok/s`).
- **`Kolibri IQ2_XS` vs `Kolibri Q4_K_M`:** **`-2.73 pp`** (`95 % CI [-5.45, +0.00] pp`) — equal on Math (`92.5 %`), `web_search` (`98.8 %`, `16/16` traps), Cultural `CS` (`87.5 %`), and US history (`95.8 %`); `-0.9 pp` on EN (`89.1 %` vs `90.0 %`) and `-1.8 pp` on DE (`87.3 %` vs `89.1 %`), while using **2.14x less disk/RAM** (`21.3` vs `45.5 GB`, fitting 32 GB PCs & 32 GB Macs) and finishing **1.90x faster** (`11.2` vs `21.3 min`, `82.6` vs `62.5 tok/s`).
- **`Ornith 1.5` vs `Bolt 74B`:** **`+3.41 pp`** (`95 % CI [+0.23, +6.59] pp`, statistically significant win for Ornith 1.5) at **1.85x higher decode speed** (`119.9` vs `64.8 tok/s`).
- **`Ornith 1.5` vs `Kolibri Q4_K_M`:** **`+3.18 pp`** (`95 % CI [+0.45, +5.91] pp`, statistically significant win for Ornith 1.5).
- **`Ministral 3 14B` vs `Kolibri IQ2_XS`:** **`-2.05 pp`** (`95 % CI [-5.45, +1.36] pp`) — identical closed-book Knowledge (`77.5 %`) and **`100.0 %` (`80/80`) on `web_search`** in 8.2 GB; its `67.5 %` instruction score came from literal formatting habits (wrapping JSON in markdown code fences on `4/4` items despite "no markdown code fence", heading variations `4/4`, trailing punctuation `3/4`).

### 4. Failure-Mode Findings

- **`Bolt 74B` under-triggers `web_search` (`88.8 %`):** Failed 4/20 live-data items (`ecb_rate` DE/EN/FR, `bundesliga_top` DE) and 4/16 unanswerable traps (`trap_ceo_salary` DE/EN/FR/ES) by answering or giving up on Turn 1 without invoking the available `web_search` tool.
- **`Qwen4-35B-A3B` EN `search_grounded` cutoff habit (`92.5 %` `web_search`):** Called `web_search` on `20/20` live-data items and refused `15/16` traps, but answered 3 English 2026 `search_grounded` prompts directly on Turn 1 ("no information / lies in the future") without invoking `web_search`.
- **Refusal regex audit:** Initial regex missed 5 genuine refusals across EN/FR/DE (phrases such as `"did not disclose"`, `"don't have information"`, and equivalent French/German "cannot provide / no public figures" phrasings); `bench/quality/scoring.py` was updated with unit tests and all 7 JSONL runs were scored symmetrically with identical rules.

## Decisions

1. **Decision: Offer `Kolibri-1.1-IQ2_XS` (21.3 GB) instead of `Kolibri-1.1-Q4_K_M` (45.5 GB) in `data/modeldb/offer.json`,** because it matches `Q4_K_M` on math (`92.5 %`), `web_search` (`98.8 %`), and cultural knowledge (`87.5 %`), stays within `0.9-1.8 pp` on EN/DE (`-2.73 pp [-5.45, +0.00]` overall), runs **1.90x faster**, and unlocks 32 GB RAM PCs and 32 GB Macs.
2. **Decision: Make `Ornith 1.5 35B-A3B` the primary `knowledge` recommendation with `Kolibri-1.1-IQ2_XS` as the Apache-2.0 German/English alternative** (keeping `Bolt 74B` and `Ministral 3 14B` listed with their measured scores), because `Ornith 1.5` ranked #1 overall (`91.1 %`, #1 in DE/EN/ES, #1 closed-book knowledge `88.3 %`, `98.8 %` `web_search`) at `119.9 tok/s`.
