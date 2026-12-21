# OCR model comparison on CPU for `tona ocr` (2026-12-20)

Decision served: which open document-OCR model Tona offers for reading scanned documents (#1550).

## Plan (written before the run)

- Scope: 40 synthetic German and English pages with exact ground truth (plain text, tables with merged headers, invoices,
  two columns, degraded scans, dates, numbers and umlauts), five models, one scorer, CPU only, BF16 or the framework
  default, each in a container without network access. Stage 1 ran 10 pages, stage 2 30 more.
- Expectation: all models below 3% strict character error rate on clean text; the three largest within the page-to-page
  spread of each other.
- Tooling: reference software of each model; no profiler. The machine was shared during the runs (load average 13 to 22),
  so the per-page times are information only and no speed claim is made.


Per-page tables of both stages are not kept in the repository. 40 synthetic pages with exact ground
truth, German and English, 5 models, CPU only (BF16 or the framework default), each in a rootless podman container without network.

## Ranking (40 pages, all categories, mean CER in percent; lower is better)

CER is strict (NFC, markup stripped, whitespace collapsed). Because several differences are formatting, three more columns are shown.

| Rank | Model | Strict CER, 40 pages | Text pages a,d,e,f (lenient) | Worst page | Omissions / missing blocks | Cost per page on this CPU |
|---|---|---|---|---|---|---|
| 1 | MinerU2.5-Pro-2605 (1.2B) | 1.0 (lenient 0.6) | 0.11 | 12.1 (LaTeX degree signs) | none | 29 s |
| 2 | Granite Docling V2 2B | 2.0 | 0.24 | 12.0 (table header repeated in export) | none | 46 s |
| 3 | PaddleOCR-VL-1.8 | 2.9 as shipped; 0.7 with header blocks kept | 0.12 | 16.8 as shipped; 3.8 kept | invoice sender/recipient dropped by default export | 154 s |
| 4 | GLM-OCR | 3.1 (lenient 2.3) | 0.28 | 19.4 (LaTeX degree signs) | invoice sender/recipient missing; thousands separators lost on English tables | 16 s |
| 5 | Granite Docling V2 500M | 4.2 | 3.03 | 38.1 (paragraph dropped) | whole paragraph dropped on 2 of 26 text pages | 11 s |

(All columns pool Stage 1 and Stage 2, 40 pages; the text-page column is the 26 pages of categories a, d, e, f. Per-category and per-page tables are in the
stage files. Times are information only: shared CPU, load average 13 to 22.)

The first three are within the page-to-page spread of each other. Paired per-page differences (Stage 2, 30 pages, 1.96 standard
errors): Granite 2B minus MinerU +0.87 +- 1.45 points, Granite 2B minus PaddleOCR-VL (as shipped) -0.67 +- 2.28, MinerU minus
PaddleOCR-VL (as shipped) -1.54 +- 2.07. None of these gaps is larger than its spread. Only two gaps are clear: Granite 500M is worse than
all of them (paragraph omissions), and GLM-OCR is worse than MinerU (-2.12 +- 1.37).

## Winner per category (30 plus 10 pages)

| Category | Result |
|---|---|
| a plain text | MinerU 0.0, PaddleOCR-VL 0.1, Granite 2B 0.3, GLM 0.3, 500M 14.6 (omissions) |
| b tables, merged header | body cells: all five 100 percent on German tables, GLM loses thousands separators on English ones (recall 85 percent). Strict CER: PaddleOCR-VL, MinerU 2.8; Granite 10.7 only from the Markdown export repeating a merged header (raw DocLang is correct) |
| c invoices | tie: Granite 2B, MinerU 0.0; Granite 500M 1.2; PaddleOCR-VL 0.1 with header blocks kept (12.6 as shipped); GLM 9.0. Field accuracy 100 percent for every model |
| d two columns | MinerU 0.2, PaddleOCR-VL 0.4, others 0.7 to 0.8 |
| e degraded scan | all 0.0 to 0.2 (no separation; the scans were too mild) |
| f dates, numbers, umlauts | Granite 2B, PaddleOCR-VL 0.0; Granite 500M 0.1; MinerU and GLM 3.5 to 5.0 strict only because they write units as LaTeX (0.1 to 0.2 lenient) |

## Hypotheses of the plan

1. All models below 3 percent on clean text: true except Granite 500M (omissions).
2. PaddleOCR-VL best on German CER by more than 1 point: not supported. German text pages (a,d,e,f; Stage 2, n=10): MinerU 0.02, Granite 2B 0.03,
   PaddleOCR-VL 0.07, GLM 0.62, Granite 500M 3.92 (pooled with Stage 1, n=14: 0.01, 0.08, 0.35, 0.68, 2.86). The top three are indistinguishable.
3. Granite 2B best on tables and forms: tied, not best (body cells and fields are 100 percent for four models).
4. Scans 2 to 6 percent CER: wrong, all at or below 0.6 percent.
5. MinerU worst on German: wrong, it is the best on German text.
6. 500M within 2 points of 2B on clean pages: wrong on the mean (omissions); true on 24 of 26 text pages.

## Licence verdict (text read from each rights holder; the Hugging Face repos carry no separate LICENSE file for the weights)

| Model | Verdict | Basis |
|---|---|---|
| Granite Docling V2 500M and 2B | Apache-2.0, clear | model card header and "License" section ("Released under the Apache 2.0 license"); docling-core is MIT |
| PaddleOCR-VL-1.8 and PP-DocLayoutV4 | Apache-2.0 | card metadata, PaddleOCR repo LICENSE (Apache-2.0), layout model card tag apache-2.0. The 1.8 card still contains an HTML comment "TODO: confirm license string"; weights and layout model both need a LICENSE file read before shipping |
| GLM-OCR | MIT for the model; layout model PP-DocLayoutV3 Apache-2.0 | card "released under the MIT License"; SDK Apache-2.0 |
| MinerU2.5-Pro-2605 | Apache-2.0 on the card and in `mineru-vl-utils`; open question | the MinerU project repo (`LICENSE.md`) is Apache-2.0 plus extra terms: a separate licence above 100 million MAU or 20 million USD monthly revenue, and an attribution duty for online services. Whether these terms cover the weights is not stated on the model card; not clarified (no outreach) |

## Size (weights on disk in BF16; 8-bit and 4-bit are arithmetic from the BF16 size, not measured)

| Model | BF16 | about 8-bit | about 4-bit | Components |
|---|---|---|---|---|
| Granite 500M | 1.1 GB | 0.6 GB | 0.3 GB | one model |
| Granite 2B | 5.0 GB | 2.7 GB | 1.4 GB | one model |
| PaddleOCR-VL-1.8 | 1.8 GB + 0.13 GB layout | 0.9 + 0.13 | 0.5 + 0.13 | recognizer plus PP-DocLayoutV4 (Paddle inference format) |
| GLM-OCR | 2.5 GB + 0.13 GB layout | 1.3 + 0.13 | 0.7 + 0.13 | model plus PP-DocLayoutV3 |
| MinerU2.5-Pro-2605 | 2.2 GB | 1.1 GB | 0.6 GB | one model used twice (layout, then blocks) |

Quantization quality loss was not tested for any model.

## Decision

Offer MinerU 2.5 Pro as the document reader. It had the lowest strict error rate, dropped no content, read every invoice
exactly and was the best on German text, within the spread of the next two models. Granite Docling V2 500M is not
offered (whole paragraphs dropped on 2 of 26 text pages). The page set is synthetic and clean, so photographs,
handwriting and long documents are open.

## Not done

No GPU runs, no speed claim, no 4-bit or 8-bit quality run, no formulas, handwriting, photographs or multi-page PDFs. The
GLM-OCR run used a transformers shim because its SDK expects a vLLM, SGLang or Ollama server. The table score is
body-cell recall and bag-of-cells F1, not TEDS.
