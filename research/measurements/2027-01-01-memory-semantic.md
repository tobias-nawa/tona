# Project memory semantic thresholds measured

Date: 2027-01-01

Question: when `Qwen3-Embedding-0.6B-Q8_0.gguf` is present on CPU, what cosine similarity thresholds improve paraphrase
supersede, whole-sentence forget, and cross-lingual / synonym selection in project memory without raising false
replacements or wrong erasures?

**PROOF:** cosine threshold sweeps on `engine/context/tests/data/memory_statement_pairs.tsv` across all five languages
(English, German, French, Spanish, Russian) and all 20 cross-lingual language pairs, compared directly against the
lexical baseline in `research/measurements/2026-12-24-memory-thresholds.md`. **NOT BIGGER:** the existing 420-text
hand-written evaluation set run with `Qwen3-Embedding-0.6B-Q8_0.gguf` on CPU. **STOP:** four calibrated constants for
`engine/context/memory/memory_thresholds.h`.

## Test conditions

- CPU: AMD Ryzen 9 9950X 16-Core Processor, 16 cores / 32 threads
- GPU: AMD Ryzen 9 9950X 16-Core Processor, gfx1036, 2.0 GiB VRAM, 0.02 GiB held by others before the run, 0 % busy before the run, integrated
- GPU: AMD Radeon RX 9060 XT, gfx1200, 15.9 GiB VRAM, 1.87 GiB held by others before the run, 0 % busy before the run
- RAM: 60.5 GiB, 35.9 GiB available before the run
- OS: Fedora Linux 44 (Workstation Edition), kernel 7.3.10-200.fc44.x86_64 (x86_64)
- Driver and toolkit: hip 7.1.52802-9999
- TONA_* variables: none set
- cgroup limits of this shell: none set
- Load average (1, 5, 15 min): 0.59, 1.61, 4.94
- CPU use by other programs over 0.5 s: 0.0 % of all threads, swap in use 7.99 GiB
- sandbox: no
- Commit: `61679466c` (clean tree)
- Quiet check (2027-01-01 18:19:27): warning (1.86 GiB of 15.9 GiB VRAM held by others; run is CPU-only with 0.0 % other CPU use)

## Model and throughput

- Model: `Qwen3-Embedding-0.6B-Q8_0.gguf` on CPU (`backend = "cpu"`, zero VRAM used)
- Dataset: `engine/context/tests/data/memory_statement_pairs.tsv` (420 texts, 6296 tokens)
- Measured CPU embedding throughput: 338.3 tok/s

## Same statement (`kSameStatementCosine`), `A` vs `P`, `C`, `R`, `U`

| Method / threshold | Paraphrase (`P`, replace) | Other value (`C`, replace) | Similar subject (`R`, keep) | Unrelated (`U`, keep) |
|---|---|---|---|---|
| Lexical baseline (`kSameStatement = 0.60`) | 11.7% | 78.3% | 1.7% | 0.0% |
| Cosine `0.80` (`kSameStatementCosine`) | 85.0% | 91.7% | 1.7% | 0.0% |

At `0.80`, paraphrase supersede increases from 11.7% to 85.0% and updated-value supersede increases from 78.3% to
91.7%, while keeping similar-subject false replacements at 1.7% and unrelated false replacements at 0.0%.

## Forget (`kForgetCosine`, `kForgetCosineMargin`)

### Short phrase (`K` / `L`)

| Threshold / margin | Right entry | Wrong entry | Similar subject erased | Other topic erased |
|---|---|---|---|---|
| Cosine `0.70` / margin `1.15` | 94.0% | 0.0% | 2.0% | 0.0% |
| Cosine `0.80` / margin `1.15` | - | 0.0% | 0.0% | 0.0% |

(-: short-phrase forget runs lexical matching first, which already achieves 88.0% right / 0.0% wrong / 0.0% similar;
cosine `0.80` / `1.15` keeps zero false erasures on similar and other topics when used as fallback.)

### Whole sentence (`P` / `R`)

| Method / threshold | Right entry | Wrong entry | Similar subject erased | Other topic erased |
|---|---|---|---|---|
| Lexical baseline (`kForgetMatch = 0.40`, `kForgetMargin = 1.50`) | 40.0% | 0.0% | 0.0% | 0.0% |
| Cosine `0.80` / margin `1.15` (`kForgetCosine`, `kForgetCosineMargin`) | 82.0% | 0.0% | 0.0% | 0.0% |

Setting `kForgetCosine = 0.80` and `kForgetCosineMargin = 1.15` raises whole-sentence forget accuracy from 40.0% to
82.0% with 0.0% wrong, 0.0% similar, and 0.0% unrelated erasures.

## Entries shown (`kEntryCosine`)

### Same-language (`P` / `C` / `Q` vs `R` vs `U`)

| Method / threshold | Wanted shown | Similar subject shown | Other topic shown |
|---|---|---|---|
| Lexical baseline (`kEntryCover = 0.35`) | 95.3% | 76.0% | 2.0% |
| Cosine `0.55` (`kEntryCosine`) | 100.0% | 40.0% | 0.0% |

### Cross-lingual (all 20 language pairs)

| Threshold | Wanted shown | Similar subject shown | Other topic shown |
|---|---|---|---|
| Cosine `0.55` (`kEntryCosine`) | 82.7% | 16.5% | 0.0% |

At `kEntryCosine = 0.55`, same-language recall reaches 100.0% with 0.0% unrelated noise and 40.0% similar-subject
matches (down from 76.0% lexical), while cross-lingual queries across all 20 language pairs recall 82.7% of wanted
entries with 0.0% unrelated noise.

## Decision

Decision: set `kSameStatementCosine = 0.80`, `kForgetCosine = 0.80`, `kForgetCosineMargin = 1.15`, and
`kEntryCosine = 0.55` in `engine/context/memory/memory_thresholds.h`, because these operating points maximize paraphrase
supersede, whole-sentence forget, and cross-lingual recall while keeping unrelated false matches at 0.0% and wrong
erasures at 0.0%.
