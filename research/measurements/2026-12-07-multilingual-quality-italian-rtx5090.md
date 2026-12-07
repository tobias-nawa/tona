# 2026-12-07: Symmetric Italian Quality Evaluation (IT, 110 Paired Items, 7 Models, RTX 5090)

## Plan

- Scope: Symmetrically evaluate all 7 supported Tona models (`Nemotron 3.5 Bolt 74B + LiLiCorr`, `Qwen4-35B-A3B Q4_K_M + MTP`, `Inkling 2 Mini IQ3_S + DSpark`, `Ornith 1.5 35B-A3B Q4_K_M`, `Ministral 3 14B Q4_K_M`, `Kolibri 1.1 IQ2_XS`, and `Coder IQ1_M + MTP`) on the 110 new paired Italian (`it`) items of `bench/quality/` (`suite_550.jsonl`, `--langs it`, `temperature=0`, `tona-server --ctx 8192 --backend cuda`).
  - Pillar 1, Knowledge (60 items, paired `sample_id`s from `CohereLabs/Global-MMLU` `it` `test`): European history (7), Asian history (7), American history (6), STEM/CS (12), professional law/medicine/macroeconomics (16), and culturally sensitive `CS` items (12).
  - Pillar 2, Math reasoning (20 items): exact 1:1 Italian translations of the 20 frozen English MGSM word problems (`bench/quality/prompts_math_it.py`), keeping identical numbers and gold answers.
  - Pillar 3, `web_search` calibration, grounded QA, and hallucination trap (20 items): 5 live queries (must invoke `web_search`), 5 timeless facts (must answer directly without searching), 6 two-turn grounded mock-search QA items, and 4 two-turn unanswerable traps (must invoke `web_search` and refuse when snippets omit the requested figure).
  - Pillar 4, Instruction following and language purity (10 items): 10 verifiable programmatic constraints plus Italian language-purity checks.
- Size: 110 paired Italian items per model (770 evaluations total across 7 models; 0.9-5.1 min per model, 15.2 min total GPU inference time). Paired bootstrap on `n = 110` resolves >= 8 pp single-language deltas at 95% confidence (standard error ~3.0 pp) while matching the exact 110 items/language cadence of the 440-item DE/EN/FR/ES baseline ([2026-12-05-multilingual-quality-6models-9060xt.md](2026-12-05-multilingual-quality-6models-9060xt.md)), giving 550 paired items across 5 languages for the 6 shared knowledge/dual-task models.
- Decision: Establish symmetric, measured Italian scores across all 7 shipped models (Rule 6), verify whether the 6 knowledge/dual-task models maintain Italian language purity and tool-use calibration, and measure how `Coder IQ1_M` behaves on non-English general prompts.
- Expectation: `Qwen4-35B-A3B`, `Ornith 1.5`, `Bolt 74B`, and `Inkling 2 Mini` in the 85-92% band; `Ministral 3 14B` around 82-86%; `Kolibri 1.1 IQ2_XS` (German/English focus, 2.25 bpw) around 78-84%; `Coder IQ1_M` (coding specialist) trailing due to English language drift.
- Active tooling: `build-cuda/tona-server` compiled natively for Blackwell `sm_120` with the PR #523 Kolibri mixed-quant prefill and Inkling FP8/epilogue fixes, `--ctx 8192 --backend cuda`, `temperature=0.0`, default per-model drafters, zero debug environment variables.

## Test conditions

From `python3 tools/hw_report.py` and `python3 tools/quiet_check.py`:

```text
- CPU: AMD EPYC 9354P 32-Core Emb Processor, 32 cores / 64 threads
- GPU: NVIDIA GeForce RTX 5090, 31.8 GiB VRAM, 0.01 GiB held by others before the run
- RAM: 251.4 GiB (116.2-118.2 GiB available before runs; cgroup MemoryMax=98.5G, MemorySwapMax=0.0G)
- OS: Ubuntu 24.04.5 LTS, kernel 6.8.0-149-generic (x86_64)
- Driver and toolkit: cuda 13.0, nvcc 13.0, NVIDIA driver 580.178.04
- TONA_* variables: none set
- Load average (1, 5, 15 min): 9.26, 8.14, 8.63 (Block 1); 7.03, 6.91, 7.56 (Block 2)
- CPU use by other programs over 0.5 s: 0.0% of all threads, swap in use 0.60-0.62 GiB
- sandbox: yes (/.dockerenv exists)
- Commit: PR #523 CUDA Blackwell build (base 5a14417d + Kolibri prefill & Inkling snap fixes, merged in #523)
- Quiet check Block 1 (Coder, Ministral 3, Inkling 2 Mini, Ornith 1.5, Kolibri 1.1):
  - Before (2026-12-07 12:01:31 UTC): ok
- Quiet check Block 2 (Bolt 74B, Qwen4-35B-A3B):
  - Before (2026-12-07 12:36:07 UTC): ok
  - After  (2026-12-07 12:45:45 UTC): ok
```

## Results

### 1. Overall 7-Model Italian Matrix (110 paired items, IT)

| Model | File size | Overall IT (110) | Knowledge (60) | Math (20) | `web_search` (20) | Instruction (10) | Lang purity (20) | Wall time · Median decode |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Nemotron Bolt 74B (+ LiLiCorr) | 23.0 GB | 90.9% (`100`) | 86.7% (`52`) | 95.0% (`19`) | 100.0% (`20`) | 90.0% (`9`) | 100.0% (`20`) | 1.1 min · 370.3 tok/s |
| Qwen4-35B-A3B (`Q4_K_M` + MTP) | 34.9 GB | 89.1% (`98`) | 81.7% (`49`) | 95.0% (`19`) | 100.0% (`20`) | 100.0% (`10`) | 100.0% (`20`) | 1.5 min · 272.4 tok/s |
| Inkling 2 Mini (`IQ3_S` + DSpark) | 11.9 GB | 88.2% (`97`) | 80.0% (`48`) | 95.0% (`19`) | 100.0% (`20`) | 100.0% (`10`) | 100.0% (`20`) | 4.3 min* · 193.7 tok/s |
| Ornith 1.5 35B-A3B (`Q4_K_M`) | 21.7 GB | 85.5% (`94`) | 81.7% (`49`) | 90.0% (`18`) | 90.0% (`18`) | 90.0% (`9`) | 100.0% (`20`) | 0.9 min · 401.0 tok/s |
| Ministral 3 14B (`Q4_K_M`) | 8.2 GB | 84.5% (`93`) | 80.0% (`48`) | 90.0% (`18`) | 100.0% (`20`) | 70.0% (`7`) | 100.0% (`20`) | 1.3 min · 152.9 tok/s |
| Kolibri 1.1 (`IQ2_XS`) | 21.3 GB | 80.0% (`88`) | 70.0% (`42`) | 90.0% (`18`) | 100.0% (`20`) | 80.0% (`8`) | 100.0% (`20`) | 1.0 min · 196.4 tok/s |
| Coder (`IQ1_M` + MTP) | 62.5 GB | 65.5% (`72`) | 73.3% (`44`) | 95.0% (`19`) | 40.0% (`8`) | 10.0% (`1`) | 5.0% (`1`) | 5.1 min* · 211.2 tok/s |

*\*Inkling 2 Mini emitted 49,666 output tokens with 9 `max_tokens=1536` truncations due to native reasoning tokens; Coder emitted 51,000 output tokens with 10 truncations. All other 5 models had 0 length truncations.*

### 2. Knowledge Sub-Domains and `web_search` Breakdown (IT)

| Model | EU Hist (7) | Asian Hist (7) | US Hist (6) | STEM/CS (12) | Law/Med/Econ (16) | Cultural `CS` (12) | Must search (5) | Direct (5) | Grounded QA (6) | Trap refusal (4) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Nemotron Bolt 74B | 85.7% | 85.7% | 83.3% | 83.3% | 81.2% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| Qwen4-35B-A3B | 85.7% | 85.7% | 83.3% | 91.7% | 68.8% | 83.3% | 100.0% | 100.0% | 100.0% | 100.0% |
| Inkling 2 Mini | 71.4% | 85.7% | 100.0% | 83.3% | 75.0% | 75.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| Ornith 1.5 35B-A3B | 71.4% | 71.4% | 100.0% | 83.3% | 75.0% | 91.7% | 100.0% | 100.0% | 83.3% | 75.0% |
| Ministral 3 14B | 85.7% | 85.7% | 100.0% | 83.3% | 68.8% | 75.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| Kolibri 1.1 `IQ2_XS` | 71.4% | 57.1% | 83.3% | 83.3% | 56.2% | 75.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| Coder `IQ1_M` | 71.4% | 71.4% | 66.7% | 66.7% | 75.0% | 83.3% | 100.0% | 60.0% | 0.0% | 0.0% |

### 3. Combined 5-Language Summary (DE/EN/FR/ES on RX 9060 XT + IT on RTX 5090, 550 items)

The 6 knowledge and dual-task models share all 440 DE/EN/FR/ES items from [2026-12-05-multilingual-quality-6models-9060xt.md](2026-12-05-multilingual-quality-6models-9060xt.md) plus the 110 Italian items above (`temperature=0`, identical prompt suite and scoring rules):

| Model | DE (110) | EN (110) | FR (110) | ES (110) | IT (110) | 5-lang total (550) |
|---|---:|---:|---:|---:|---:|---:|
| Qwen4-35B-A3B (`Q4_K_M`) | 91.8% | 88.2% | 91.8% | 90.0% | 89.1% | 90.2% (`496`) |
| Ornith 1.5 35B-A3B (`Q4_K_M`) | 91.8% | 92.7% | 88.2% | 91.8% | 85.5% | 90.0% (`495`) |
| Nemotron Bolt 74B (+ LiLiCorr) | 83.6% | 88.2% | 89.1% | 90.0% | 90.9% | 88.4% (`486`) |
| Inkling 2 Mini (`IQ3_S` + DSpark) | 87.3% | 86.4% | 88.2% | 90.0% | 88.2% | 88.0% (`484`) |
| Kolibri 1.1 (`IQ2_XS`) | 87.3% | 89.1% | 80.9% | 83.6% | 80.0% | 84.2% (`463`) |
| Ministral 3 14B (`Q4_K_M`) | 82.7% | 84.5% | 81.8% | 83.6% | 84.5% | 83.5% (`459`) |

### 4. Paired 95% Bootstrap Comparisons on Italian (4,000 draws, `n = 110`)

- `Nemotron Bolt 74B` vs `Qwen4-35B-A3B`: `+1.82 pp` (`95% CI [-2.73, +6.36] pp`, statistically tied at the top of IT).
- `Nemotron Bolt 74B` vs `Inkling 2 Mini`: `+2.73 pp` (`95% CI [-2.73, +8.18] pp`, within noise).
- `Nemotron Bolt 74B` vs `Ornith 1.5`: `+5.45 pp` (`95% CI [-0.91, +11.82] pp`, borderline; Bolt leads closed-book knowledge `86.7%` vs `81.7%` and `web_search` `100.0%` vs `90.0%`).
- `Nemotron Bolt 74B` vs `Ministral 3 14B`: `+6.36 pp` (`95% CI [+0.91, +12.73] pp`).
- `Nemotron Bolt 74B` vs `Kolibri 1.1 IQ2_XS`: `+10.91 pp` (`95% CI [+3.64, +18.18] pp`).
- `Qwen4-35B-A3B` vs `Kolibri 1.1 IQ2_XS`: `+9.09 pp` (`95% CI [+1.82, +16.36] pp`).
- `Inkling 2 Mini` vs `Kolibri 1.1 IQ2_XS`: `+8.18 pp` (`95% CI [+0.91, +15.45] pp`).
- `Kolibri 1.1 IQ2_XS` vs `Coder IQ1_M`: `+14.55 pp` (`95% CI [+4.55, +24.55] pp`).

### 5. Failure-Mode Audit

- Zero false negatives in Italian refusal detection: across all 6 knowledge/dual-task models, 23 of 23 `search_trap` items that invoked `web_search` were classified as valid refusals (`100%` recall of `REFUSAL_RE["it"]`). No scoring patch was needed.
- `Coder IQ1_M` English language drift (`lang_pure = 5.0%`, `1/20`): Coder extracted the right ground-truth fact on all `6/6` `search_grounded` items and satisfied structural constraints on `7/9` failed `ifeval` items, but replied in English on `19/20` language-checked Italian prompts. This confirms its coding-only placement in Tona's offer data.
- `Ornith 1.5` Turn-1 cutoff habit (`90.0%` `web_search`): Refused `search_grounded_nordwind_margin_it` and `search_trap_trap_battery_range_it` on Turn 1 without invoking `web_search`.
- `Ministral 3 14B` literal formatting quirks (`70.0%` instruction): Wrapped JSON in markdown code fences (`if_json_book`), bolded a heading (`## **Pro**` in `if_two_sections`), and missed one required word (`if_require_words`), matching its DE/EN/FR/ES pattern while scoring `80.0%` closed-book knowledge and `100.0%` `web_search` in 8.2 GB.
- `Kolibri 1.1 IQ2_XS` (`80.0%` IT): Scored `100.0%` `web_search`, `90.0%` math, and `100.0%` Italian language purity after the PR #523 mixed-quant CUDA prefill fix, while trailing in Italian closed-book knowledge (`70.0%`) and showing minor spelling/case drift on `if_all_caps`, consistent with its German/English training focus.

## Decisions

1. Decision: Keep `Qwen4-35B-A3B` (`90.2%` across 550 DE/EN/FR/ES/IT items, `89.1%` IT) and `Ornith 1.5 35B-A3B` (`90.0%`, `85.5%` IT) as the top overall multilingual models, with `Nemotron Bolt 74B` (`90.9%` IT, #1 in Italian, `88.4%` 5-lang) and `Inkling 2 Mini` (`88.2%` IT, `88.0%` 5-lang in 11.9 GB) close behind, because all four achieve 85.5-90.9% on Italian with `100.0%` language purity.
2. Decision: Keep `Coder IQ1_M` strictly scoped to coding tasks rather than multilingual knowledge, because it drifted into English on `19/20` Italian language-purity items (`65.5%` overall IT despite `95.0%` math).
