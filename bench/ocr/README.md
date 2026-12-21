# ocr: page-reading evaluation of `POST /v1/ocr`

Posts every page of the 40-page set of `research/measurements/2026-12-20-ocr-model-comparison.md` to a `tona-server`,
stores the answers, and scores them with the normalization of that run.

## What it measures

| Score | Definition |
|---|---|
| CER | Levenshtein distance of the page text to the ground truth over the ground-truth length; NFC, markup stripped, whitespace collapsed (`score.py`, unchanged from the run) |
| Lenient CER | the same after simple LaTeX math to plain text, bracket, spacing and dash equalization |
| Word F1 | bag-of-words F1, order ignored |
| Tables, fields | body-cell recall and header text on the table pages (b), exact and lenient field accuracy on the invoices (c) |
| Block types | F1 of the longest common subsequence of the answer's block types with the reference blocks, and its recall (`recorded.json`) |

Overall CER is reported as the mean of the pages (the figure of the comparison) and over all characters. A page that the
server refuses or answers without `markdown` and `blocks` is listed as failed and the run exits with 1. No timings are
recorded: the harness checks answers, not speed (use `scripts/ab.py` for that).

## Files

| File | Content |
|---|---|
| `run.py` | command line: mock, running server, or a server of its own |
| `serve.py` | starts `tona-server` on a free port (never 8662, 8667, 8668, 8080) with a scratch models folder that hard-links the chosen text file (`--quant`, default Q8_0, or `--text-file`) and projector under the names the engine expects; stops only that process |
| `score.py` | scorer of the comparison run; the edit distance uses `rapidfuzz` when installed and plain Python otherwise |
| `make_pages.py` | renders the page images from the ground truth; compares each with its sha256 |
| `report.py` | block-type agreement, summary, Markdown |
| `../quality/ocr/pages.json` | ground truth of the 40 pages, size and sha256 of each image, sources |
| `../quality/ocr/recorded.json` | the answers of the reference run (mineru-vl-utils on transformers) in the shape of the route: markdown and blocks |
| | The data lives in `bench/quality/` because the texts are German (English gate) and the no-break spaces are written as `<nbsp>` (hidden-character gate); `run.py` restores them |
| `test_ocr.py` | tests with a stub of the route that replays `recorded.json` |

## The page set

`make_pages.py` renders the 40 pages from the ground truth in `bench/quality/ocr/pages.json` with headless Chromium
(Chrome for Testing 159.0.8154.6, Liberation Sans and Serif): A4 at 144 dpi, category e at 150 to 200 dpi, then rotated
by 1 to 2 degrees, blurred, noised and shaded with a seed taken from the page id (numpy and Pillow). It needs no download.
`run.py` takes the pages from its output folder (`work/ocr-eval/pages`) and checks each file against the sha256 in
`pages.json`; the 40 hashes of the original set reproduce with that build. Another Chromium or font build renders
different pixels: `make_pages.py` then names the pages whose hash differs, and `run.py` refuses them.

```sh
python3 bench/ocr/make_pages.py --chromium PATH/chrome-headless-shell   # writes work/ocr-eval/pages
```

Categories: a plain text, b table with merged header, c invoice, d two columns with headings, e degraded scan, f dates,
numbers and special characters; German and English, 20 pages per language.

| Source | Pages | Licence |
|---|---|---|
| Project Gutenberg #11, #98, #1342, #2407, #2408, #5323, #22367 (Carroll, Dickens, Austen, Goethe, Fontane, Kafka) | categories a, d, e | public domain |
| de.wikipedia.org and en.wikipedia.org articles at the revisions listed in `sources` of each page | category f | CC BY-SA 4.0, authors in the history of each revision; the texts are kept with the page that uses them |
| Tables and invoices | categories b, c | invented by the generator of the set (no real companies, addresses or IBANs) |

The page set was first made from the Gutenberg files and a Wikipedia download of 2026-12-20 by a seeded script (seed
20261220); the texts it chose are the ground truth here, so a rebuild does not repeat the download or the choice.

## Reference numbers

`--mock` reproduces the reference run: 0.99% mean CER over the 40 pages (the 1.0% of the card), 100% block-type
agreement by construction. A model run is compared with those numbers; Q8_0 and F16 of the text model run with the same
command, only `--text-file` changes.
