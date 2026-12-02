# 74: Document parser in a sandbox (#112), 2026-11-30

Scope: research only, no code in the repository. Parsers for PDF, DOCX, XLSX/ODS/CSV and PPTX, and the sandbox
mechanisms of Linux, macOS and Windows, for a separate parser process that `tona-app` starts per file (#103 keeps PDF
and office files only as originals; #105 needs spreadsheets; #60 needs page-wise text). Every package and link below
was looked up on 2026-11-30; the status is in [Sources](#sources-and-status). Text from web pages was read as data.
Own measurements are marked "measured"; everything else is from the sources named.

## Summary

| Question | Answer |
|---|---|
| PDF text with page numbers | PDFium gives it, fast and correct on my set. Best fit: PDFium in WebAssembly through go-pdfium (MIT) on wazero (Apache-2.0): no cgo, memory-safe host, one build for all three systems. Measured: 85 ms for 300 pages, but 1.5 s start and 318 MB RSS |
| PDF tables | No permissive tool does it without layout models. pdfplumber (MIT) works on ruled tables but takes 3.1 s and 546 MB for 300 pages. PDFium exposes character boxes, so a table pass can be written later; v1 gives text only |
| DOCX, PPTX | Plain OOXML (zip + XML). python-docx and python-pptx (MIT) are the reference; the same can be done with `archive/zip` and `encoding/xml` in a few hundred lines per format. Not measured as code yet |
| XLSX, ODS, CSV | calamine (MIT, Rust) reads xlsx, ods, xls and xlsb in 3 ms; excelize (BSD-3, Go) reads xlsx; CSV is the standard library |
| Excluded | MuPDF, PyMuPDF, pymupdf4llm (AGPL-3.0), poppler (GPL, only as a reference), marker weights and MinerU (use-limiting terms), borb (AGPL), pandoc (GPL, not tried) |
| Sandbox | The parser applies its own restrictions before it reads the input: Landlock, seccomp and rlimits (Linux), a deny-all profile through `sandbox_init` (macOS), a job object with an AppContainer or restricted token (Windows). Three implementations; only the Linux ones were tried here |
| Hostile input (measured) | A 2 MB zip that inflates to 2 GB used 2 GB in one parser and hung two others for 40 to 60 s. Limits are needed in every case |

## Test set (own, small)

All files were made for this note; truth is known. Nothing was taken from a third party. Not kept in the repository
(a one-time harness); the contents are described so that it can be rebuilt.

| File | Content |
|---|---|
| `report.pdf` (reportlab) | 3 pages: heading and prose, a ruled 4 x 3 table, a long paragraph; footer "Page N" |
| `report_docx_lo.pdf` | The DOCX below converted to PDF by LibreOffice: heading, bullets, table, non-ASCII letters and a euro amount |
| `twocol.pdf` | One page, two columns; checks the reading order (column 1 before column 2) |
| `long300.pdf` | 300 pages, about 260,000 characters; checks speed and memory |
| `report.docx` (python-docx) | Title, bold run, two bullets, a 4 x 3 table, non-ASCII words and a euro amount |
| `sales.xlsx`, `sales.ods` | Two sheets, numbers, a date, a merged cell, formulas with cached values (made by LibreOffice) |
| `contacts.csv` | UTF-8 with BOM, a comma and a quote inside fields, a newline inside a field |
| `deck.pptx` (python-pptx) | 3 slides: title, bullets with a speaker note, a 3 x 3 table |
| Hostile | `bomb.docx` (2 MB, 2 GB inflated), `laughs.docx` (entity expansion), `deep.docx` (100,000 nested elements), `loop.pdf` (page tree loop, `/Count` 999999999, 10^8-point page), `wide.xlsx` (cell in row 1,048,576) |

Score: "phrases" is how many known phrases appear in the output after whitespace is collapsed; "table rows" is how many
known rows come out with all cells on one line (or, for a newline inside a cell, all cells present); "page markers" is
how many pages the tool reports separately. A synthetic set is easy: ruled tables, one font, no scans. It separates
broken tools from working ones, it does not rank the working ones on real documents.

Test conditions: `tona-app` was not involved, no GPU. The machine was not quiet (`quiet_check.py` said "do not measure":
12.9 % of the CPU in use by other programs, load average 9.6, swapping). Times and memory are orders of magnitude, run
once per cell, one process per run; no speed claim follows.

```text
CPU: AMD Ryzen 9 9950X 16-Core Processor, 16 cores / 32 threads; RAM 60.5 GiB (17.7 GiB available before the run)
OS: Fedora Linux 44, kernel 7.3.4 (x86_64); no TONA_* variables; Python 3.14; Go 1.27 (pinned by the repository)
Commit: 3bbd2a90 (clean tree)
```

## Results: PDF (measured)

| Tool | Licence | Table (ruled) | Reading order, 2 columns | Pages | 300 pages | Peak RSS (3 pages / 300 pages) | Verdict |
|---|---|---|---|---|---|---|---|
| PDFium through pypdfium2 | BSD-3-Clause or Apache-2.0 (+ PDFium's) | text only; rows kept line by line, 4/4 | ok | 3/3, 300/300 | 59 ms | 23 / 24 MB | text engine of choice |
| PDFium in wazero through go-pdfium | MIT (+ PDFium, wazero) | as above (same engine) | ok (1 page) | 3, 1, 300 | 80 to 90 ms, start 1.5 s | 318 MB | proposed |
| pypdf | BSD-3-Clause | 4/4 | ok | 300/300 | 221 ms | 38 / 43 MB | good, pure Python, no layout analysis |
| pdfminer.six | MIT | 0/4 (no table support) | ok | 300/300 | 946 ms | 34 / 36 MB | slower, no tables |
| pdfplumber (on pdfminer.six) | MIT | 4/4 (finds ruled tables) | wrong (line-based) | 300/300 | 3,128 ms | 41 / 546 MB | only for tables |
| poppler `pdftotext -layout` | GPL-2.0 | 4/4 | wrong with `-layout`, ok without | 300/300 | 33 ms | 17 MB | reference only (GPL) |
| PyMuPDF | AGPL-3.0 or commercial | 4/4 | ok | 300/300 | text 42 ms, with `find_tables` 24 s | 285 / 370 MB | excluded (AGPL) |
| markitdown (pdfminer.six inside) | MIT | 4/4 | ok | 0 (no page markers) | 3.96 s | 161 / 165 MB | no page numbers |

## Results: Office formats and CSV (measured)

| Format | Tool | Phrases | Table rows | ms | RSS MB | Note |
|---|---|---|---|---|---|---|
| DOCX | python-docx (MIT) | 9/9 | 4/4 | 33 | 33 | paragraphs and tables separately; no text of headers, footers or footnotes unless asked |
| DOCX | mammoth (BSD-2-Clause) | 7/9 | 0/4 | 93 | 41 | Markdown output escapes `-` and `.` and puts every cell on its own line |
| DOCX | markitdown (MIT) | 9/9 | 4/4 | 466 | 179 | pulls `magika` and `onnxruntime` |
| DOCX | LibreOffice headless to text | 9/9 | 4/4 | 1,364 | 13 | complete office suite as a parser; no |
| XLSX | python-calamine (MIT) | 6/6 | 3/3 | 3 | 14 | cached formula values, both sheets, merged cell |
| XLSX | openpyxl (MIT) | 6/6 | 3/3 | 79 | 46 | xlsx only; last release 2024-06-28 |
| ODS | python-calamine | 6/6 | 3/3 | 1 | 14 | |
| ODS | openpyxl, markitdown | 0/6 | 0/3 | - | - | not supported |
| CSV | Python `csv` | 4/4 | 3/3 | 0 | 12 | BOM, quotes, newline in a field all correct |
| PPTX | python-pptx (MIT) | 8/8 | table present | 48 | 40 | slide order, notes and table cells; last release 2024-08-07 |
| PPTX | markitdown | 8/8 | table present | 336 | 161 | |

(The PPTX "table rows" column of the scoring harness does not apply; the table cells are in the output.)

## Results: hostile files (measured, 3 GiB address space, 40 s CPU, 60 s wall)

| File | Tool | Result | Seconds | Peak RSS MB |
|---|---|---|---|---|
| `bomb.docx` (2 MB to 2 GB) | python-docx | `MemoryError` at the limit | 0.5 | 2,076 |
| | mammoth | killed (signal 9) | 40.3 | - |
| | markitdown | no answer after 60 s | 60.1 | - |
| `laughs.docx` (entities) | python-docx (lxml) | refused: "Maximum entity amplification factor exceeded" | 0.2 | 29 |
| | mammoth | refused: "limit on input amplification factor" | 0.4 | 29 |
| `deep.docx` (100,000 levels) | python-docx | refused: "Excessive depth in document: 256" | 0.3 | 31 |
| | mammoth | `RecursionError` | 1.0 | 75 |
| `wide.xlsx` (row 1,048,576) | openpyxl | ok, 1 M characters of mostly empty rows | 4.0 | 312 |
| | python-calamine | ok, same | 0.6 | 135 |
| `loop.pdf` (page tree loop) | pypdf | refused: "startxref not found" | 0.4 | 38 |
| | pdfminer.six, pdfplumber, pypdfium2 | ok, 14 to 15 characters | 0.2 to 0.3 | 22 to 36 |
| | PyMuPDF | refused: "Invalid number of pages" | 0.5 | 53 |
| | poppler | refused | 0.1 | 14 |

markitdown failed on three further rows only because `onnxruntime` could not map memory under the address-space
limit; that says something about its dependency weight, not about the file. Result: current XML parsers refuse entity
and depth attacks, but a zip bomb and a huge sheet are only stopped by a limit set from outside. The parser must
therefore never run without a memory limit, a CPU limit and a wall-clock kill, whatever library it uses.

## Candidates not measured here

| Tool | Licence | State (checked 2026-11-30) | Why not measured |
|---|---|---|---|
| Docling | MIT (code) | 2.154.0, 2026-11-26; layout and table models | needs model weights and ML runtime; models' licences not read |
| marker | code Apache-2.0, weights modified OpenRAIL-M, limited to research, personal use and startups under 5 M USD | 2.2.1, 2026-11-27 | weights terms do not fit shipping to everyone |
| MinerU | Apache-2.0 plus extra terms: a separate licence above 100 M monthly users or 20 M USD monthly revenue, attribution for online services | pushed 2026-11-30 | extra terms; ML models |
| Unstructured | Apache-2.0 | 0.27.38, 2026-11-24 | large Python stack |
| Apache Tika | Apache-2.0 | active (pushed 2026-11-30) | needs a Java runtime |
| pdfcpu | Apache-2.0 | v0.16.4 | Go; extracts content streams, not reading text |
| ledongthuc/pdf | BSD-3-Clause | pushed 2026-11-25, no release tags | Go; plain text only |
| lopdf, pdf-extract | MIT; pdf-extract has no licence field on GitHub | active | Rust; text quality unknown |
| pdfium-render | Apache-2.0 or MIT (README; GitHub shows no SPDX id) | 0.9.6, 2026-11-21 | Rust binding for the PDFium shared library |
| calamine (Rust) | MIT | 0.39.0, 2026-11-29 | measured through python-calamine |
| excelize (Go) | BSD-3-Clause | v2.11.1, 2026-11-02 | xlsx only; to be tried when code is written |
| docx-rs | MIT | pushed 2026-11-15 | writer first, reader coverage unknown |
| OCRmyPDF | MPL-2.0 | 17.14.2, 2026-11-16 | OCR is out of scope for #112 |

Scanned PDFs have no text layer: every tool above returns nothing for them. #112 does not cover OCR; the detail view
should say "no text layer" and not "empty".

## Sandbox mechanisms

| System | Mechanism | What it gives | State and limits |
|---|---|---|---|
| Linux | Landlock | A process restricts its own file access (and, from ABI 4, TCP bind and connect; later ABIs add UDP, abstract UNIX sockets and signals); no root; needs `no_new_privs` | In the kernel since 5.13, must be enabled as a security module. This machine: kernel 7.3.4, `landlock` in the module list, ABI 11 (measured with the version call). Older kernels give older ABIs; the distributions' versions were not checked |
| Linux | seccomp-bpf | A syscall allow-list for the process and its children; denies `socket`, `connect`, `execve`, `open` of new files after start | Works on every kernel since 3.17 for filters; the filter is written per architecture (amd64, arm64). The JIT of wazero needs `mmap` and `mprotect` with execute, so the strictest list is not possible with the compiler backend |
| Linux | rlimits | `RLIMIT_AS`, `RLIMIT_CPU`, `RLIMIT_NOFILE`, `RLIMIT_FSIZE=0`, `RLIMIT_NPROC` | Used in the hostile run above (address space and CPU): it stopped the bomb |
| Linux | User, mount and network namespaces (bubblewrap 0.12.0, nsjail, minijail) | A private file system view and no network without a policy in the child | bubblewrap is installed here and worked unprivileged: inside it `/etc/passwd` and `/home` were absent and a connection failed with "Network is unreachable" (measured). Distributions may disable unprivileged user namespaces; bubblewrap is LGPL-2.1 (a separate program) |
| Linux | gVisor, containers | A user-space kernel | Too heavy for a desktop helper |
| macOS | `sandbox_init` with a deny-default profile (SBPL), as Chromium does | Process restricts itself: no network, no file access except an inherited descriptor | `sandbox-exec` is documented as deprecated and `sandbox_init*` is not in a public header (Chromium's design note says so); it is still what browsers use. The supported route is App Sandbox through entitlements on a signed helper. Not tried here |
| macOS | rlimits, `posix_spawn` attributes | Memory and CPU limits | `RLIMIT_AS` is weak on macOS; a watchdog kill from the parent is needed. Not tried here |
| Windows | Job object | Limits process memory and CPU time, a single process, kill on close, UI limits | Documented by Microsoft; in Go through `golang.org/x/sys/windows`, which has `JOBOBJECT_EXTENDED_LIMIT_INFORMATION` and the memory limit flag |
| Windows | AppContainer or a restricted token with low integrity | No file system, registry or network access except what is granted | Chromium's Windows design combines a restricted token, an integrity level, a job object and an alternate desktop. AppContainer needs `CreateAppContainerProfile` and a security-capabilities attribute at process creation; `x/sys/windows` has the mitigation-policy attribute, I did not find the capabilities structure in its types file. Not tried here |
| Windows | Process mitigation policies (no child processes, no dynamic code, no Win32k) | Reduce what an exploit can do | "No dynamic code" conflicts with a JIT |
| All | WebAssembly runtime (wazero v1.12.0, wasmtime; RLBox for C/C++ libraries) | The parser runs in linear memory with no system calls except those the host hands out; memory page cap and a cancel by context | One mechanism for all systems. Firefox uses it for some libraries (RLBox, MIT). A runtime bug or a host function bug is outside it, so it complements the OS layer and does not replace it |

## Proposal

One small program, `tona-parse`, in its own Go module (so its dependencies do not enter the `go.mod` of `tona-app`,
which uses only the standard library), built next to `tona-app` by the same recipe.

| Part | Decision |
|---|---|
| Interface | `tona-app` detects the kind from the first bytes (not the extension), starts `tona-parse --kind <pdf, docx, xlsx, ods, csv, pptx>` with the file on standard input, reads one JSON document from standard output (at most 16 MiB), discards standard error. No file name, path or environment goes in. Output: pages with text and page numbers, tables as rows of cells, warnings, a `truncated` flag. `tona-app` validates the JSON strictly and treats every string as data (never as an instruction; the rule of #102) |
| Order of start | `tona-parse` applies its own restrictions first (rlimits, then Landlock and seccomp on Linux, the profile on macOS, the job object and token on Windows), then reads standard input. Nothing is left open but standard input and output |
| Limits | Input 50 MiB (the Sources cap), address space 1 GiB (go-pdfium needs 318 MB at rest), CPU 60 s, wall clock 90 s then kill, no child process, no network, no file system. Zip: at most 10,000 entries, 256 MiB uncompressed per entry, ratio at most 100 to 1. XML: depth 256, no DTD. Sheets: at most 1,000,000 cells |
| PDF | go-pdfium WebAssembly backend (PDFium in wazero). Text per page with page markers; table detection later from character boxes and ruling lines (`GetPageTextStructured` returns rectangles) |
| XLSX, ODS, CSV | excelize or standard-library XML for xlsx, standard-library XML for ods, `encoding/csv`; python-calamine as the reference for tests, not shipped |
| DOCX, PPTX | `archive/zip` plus `encoding/xml`: paragraphs, tables, notes; python-docx and python-pptx as the reference in tests, not shipped |
| First step (as in #112) | PDF and XLSX/CSV, with a fuzz target on the entry (`scripts/fuzz.sh`), the hostile files of this note as tests, and tests that the sandboxed process cannot open another file, connect to the network or start a process (Linux in CI, the other systems on their runners) |
| Licences to list | go-pdfium MIT, wazero Apache-2.0, PDFium BSD-style with its third-party licences (FreeType, libjpeg-turbo, lcms2, zlib, OpenJPEG, abseil: the exact list must be read from the PDFium tree before release), excelize BSD-3-Clause if used; no AGPL or GPL component |

Rejected: a Python helper (pypdfium2, pdfplumber, python-docx, python-pptx, python-calamine: all permissive and the
best table quality for PDF, but it needs a Python runtime in the release, lxml and Pillow, starts in 50 to 500 ms and
is hard to confine with a syscall list); a Rust helper (small and memory-safe, but a second toolchain in CI, and
`pdfium-render` still needs the native PDFium library next to it); LibreOffice or Tika as the parser (hundreds of MB,
a very large attack surface); anything AGPL or GPL in the shipped program.

## Drawbacks

| Drawback | Weight | Answer |
|---|---|---|
| PDF tables are not solved by the proposal | high for #105 and spreadsheets in PDFs | v1 gives text with line structure only (my ruled-table case keeps its rows). A table pass from character boxes needs a real-document set first; pdfplumber stays as the fallback comparison, not as the shipped parser |
| go-pdfium's WebAssembly module comes from a personal fork (`jerbob92/pdfium-binaries`, branch `wasm-standalone`) | high (supply chain) | Pin the module version and hash; in the code phase rebuild the module from the PDFium sources with the patch list the project publishes, or fall back to the native PDFium from `bblanchon/pdfium-binaries` (MIT build scripts, 3 MB per system) in a cgo helper |
| Start cost and memory | medium | 1.5 s start and 318 MB measured (not on a quiet machine). A compile cache on disk or a helper kept alive during an upload batch would cut the start; not measured |
| wazero compiles only for amd64 and arm64 (the project says other architectures use the slow interpreter) | low | Both are the supported targets of Tona today |
| JIT needs executable memory | medium | Blocks the strictest seccomp list on Linux and "no dynamic code" on Windows. The interpreter backend avoids it at a large speed cost (not measured). Landlock, rlimits and the wasm boundary still hold |
| Three sandbox implementations | high effort | Only Linux was tried here. macOS depends on a deprecated, undocumented interface (browsers use it; a change by Apple would break it) and Windows on AppContainer code that Go does not wrap. Both need a runner each in CI. Until they exist the helper must still run with limits and the weaker mechanisms, and the detail view must not claim more |
| Landlock depends on the kernel | medium | Fall back to seccomp and rlimits when the ABI is missing; say so in `tona-app`'s log |
| Hand-written DOCX, PPTX and ODS readers lose features | medium | Start with what the test set shows (paragraphs, tables, notes, cached cell values); compare against python-docx, python-pptx and calamine on the same files; headers, footers and footnotes are open |
| A synthetic test set | medium | All results above hold for ruled tables, one font and no scans. Before the table decision, 20 to 30 real, licence-clean documents (papers, forms, invoices, a scan) are needed |
| The sandbox does not stop prompt injection | high | A hostile PDF can still carry text that talks to the model. Source text stays data (#102), the chat asks before it deletes much, and a canvas or notes change is one click to undo |
| Scans have no text | medium | Say "no text layer"; OCR is a separate issue and would also run in this sandbox |
| Timings from a busy machine | low | Repeat on a quiet one before any figure goes into BENCHMARKS.md |

## Open questions for the maintainer

1. May `tona-parse` live in its own Go module with `go-pdfium` and `wazero` (new dependencies, listed in
   `docs/contribute/licenses.md` and pinned), while `tona-app` stays standard-library only?
2. Is a 1.5 s start per file acceptable, or should the helper stay alive during a batch (a longer-lived process, more
   to confine)?
3. PDF tables in v1 or later? The answer decides whether a layout model (Docling or marker, both with licence and size
   questions) enters the plan.

## Sources and status

Checked on 2026-11-30. "ok" is an HTTP 200 or a successful API answer; the page text was read only where a fact above
quotes it.

| Source | Status |
|---|---|
| PyPI JSON: pypdfium2 5.15.2, pypdf 7.2.0, pdfminer.six 20260107, pdfplumber 0.11.11, pymupdf 2.2, pymupdf4llm 2.2, docling 2.154.0, marker-pdf 2.2.1, unstructured 0.27.38, python-docx 1.2.0, mammoth 1.13.0, python-calamine 0.10.0, openpyxl 3.1.5, python-pptx 1.0.2, markitdown 0.1.9, odfpy 1.4.1, xlrd 2.0.2, kreuzberg 4.10.4, magika 1.0.3, onnxruntime 1.32.0, pikepdf 10.18.3, borb 3.0.9, ocrmypdf 17.14.2 | ok (versions, upload dates, licence fields, wheel sizes read) |
| PyPI `pdfium2` | not found (no such package; the name was checked, it is `pypdfium2`) |
| GitHub: pypdfium2-team/pypdfium2, bblanchon/pdfium-binaries, ajrcarey/pdfium-render, ArtifexSoftware/mupdf, pdfcpu/pdfcpu, ledongthuc/pdf, qax-os/excelize, tafia/calamine, apache/tika, docling-project/docling, datalab-to/marker, opendatalab/MinerU, Unstructured-IO/unstructured, microsoft/markitdown, mwilliamson/python-mammoth, python-openxml/python-docx, scanny/python-pptx, J-F-Liu/lopdf, jrmuizel/pdf-extract, bokuweb/docx-rs, mozilla/pdf.js, tetratelabs/wazero (now wazero/wazero), bytecodealliance/wasmtime, paulocoutinhox/pdfium-lib, klippa-app/go-pdfium, landlock-lsm/go-landlock, elastic/go-seccomp-bpf, seccomp/libseccomp-golang, google/nsjail, containers/bubblewrap, google/minijail, google/gvisor, PLSysSec/rlbox, pdfminer/pdfminer.six, jsvine/pdfplumber, py-pdf/pypdf, pymupdf/PyMuPDF, ocrmypdf/OCRmyPDF | ok (licence, last push, stars, archived flag) |
| GitHub `PDFium-wasm/pdfium` | not found |
| GitHub `kreuzberg-dev/kreuzberg` | answers as `xberg-io/xberg` (renamed, MIT); not evaluated |
| crates.io: calamine 0.39.0, pdfium-render 0.9.6 | ok |
| go-pdfium README and `NATIVE_VS_WEBASSEMBLY.md` (raw GitHub) | ok; the 2.0 to 3.3 times figure and "WASM about 2.08 times native over 5,000 documents" are the project's own numbers for rendering on an Apple M5 and were not reproduced; the go-pdfium text measurements above are mine |
| pypdfium2 README (licensing section), MinerU `LICENSE.md`, marker README (licence lines), pdfium-render README, bubblewrap `COPYING`, poppler `COPYING` and README | ok |
| https://docs.kernel.org/userspace-api/landlock.html | ok (the page documents ABI versions up to 12; the kernel version of each ABI is not on the page except "first introduced in Linux 5.13") |
| https://man7.org/linux/man-pages/man2/seccomp.2.html, https://man7.org/linux/man-pages/man7/user_namespaces.7.html | ok |
| https://www.kernel.org/doc/html/latest/userspace-api/seccomp_filter.html | ok (status only) |
| https://chromium.googlesource.com/chromium/src/+/main/docs/design/sandbox.md | ok (Windows: restricted token, integrity level, job object, alternate desktop) |
| https://chromium.googlesource.com/chromium/src/+/main/sandbox/mac/seatbelt_sandbox_design.md | ok (SBPL; `sandbox_init*` not in a public header) |
| https://chromium.googlesource.com/chromium/src/+/main/docs/linux/sandboxing.md | not found (404) |
| https://keith.github.io/xcode-man-pages/sandbox-exec.1.html | ok ("The sandbox-exec command is DEPRECATED"; a mirror of Apple's man page) |
| https://developer.apple.com/documentation/security/app_sandbox, https://developer.apple.com/documentation/xcode/configuring-the-macos-app-sandbox | ok (status only) |
| https://learn.microsoft.com/en-us/windows/win32/secauthz/appcontainer-isolation, .../procthread/job-objects, .../secauthz/restricted-tokens, .../api/userenv/nf-userenv-createappcontainerprofile | ok (job object text read; others status only) |
| https://learn.microsoft.com/en-us/windows/win32/api/winnt/ns-winnt-job_object_extended_limit_information, .../procthread/process-mitigation-policies | not found (404); the structure is named in `golang.org/x/sys/windows` instead |
| `golang.org/x/sys/windows` (raw GitHub, `types_windows.go`, `syscall_windows.go`) | ok; `JOBOBJECT_EXTENDED_LIMIT_INFORMATION`, `JOB_OBJECT_LIMIT_PROCESS_MEMORY` and `PROC_THREAD_ATTRIBUTE_MITIGATION_POLICY` found; no `SECURITY_CAPABILITIES` found |
| https://rlbox.dev, https://wazero.io, https://github.com/paulocoutinhox/pdfium-lib, https://pdfium.googlesource.com/pdfium/+/refs/heads/main/LICENSE | ok (status only; the PDFium licence file was not read) |
| https://hacks.mozilla.org/2020/02/securing-firefox-with-webassembly/ | blocked (403); the claim that Firefox sandboxes libraries with WebAssembly rests on the RLBox site and is not quoted from this page |
| Local: Landlock version call, `bwrap` 0.12.0, hostile and scoring runs | measured on this machine on 2026-11-30 |
