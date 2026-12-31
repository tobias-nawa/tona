# tona-parse

Reads one document from standard input and writes its text as one JSON document to standard output. `tona-app` starts
one process per file (`app/internal/parseclient`). It is its own Go module so `tona-app` stays cgo-free without linking PDFium.

```sh
just parse                                                                  # work/build/parse/tona-parse and libpdfium.so
work/build/parse/tona-parse --kind pdf < file.pdf                           # pdf, xlsx, ods, csv, docx, pptx, odt, odp, rtf or epub
work/build/parse/tona-parse --kind pdf-render --page 1 --max-dim 800 < f.pdf
```

| Kind | Reader | Output |
|---|---|---|
| `pdf` | PDFium (native, cgo; `toolchain/pdfium.toml`) | `page_count` and `pages`: text and word boxes per page; scanned pages without extractable text set `needs_ocr` and carry a capped PNG/JPEG page rendering |
| `pdf-render` | PDFium (native, cgo; `toolchain/pdfium.toml`) | one rendered page (`page`, `page_count`, `width`, `height`, `image_mime`, `image_base64`) capped at 2 MiB and 1600 px longest edge |
| `xlsx` | own, standard library (`internal/sheet`) | `sheets`: rows of cell text; stored formula results; dates as ISO text |
| `ods` | own, standard library (`internal/sheet`) | same |
| `csv` | `encoding/csv` (`internal/sheet`) | same, one sheet; delimiter from the first line |
| `docx` | own, standard library (`internal/office`) | `page_count` and `pages`: paragraphs, tables, headers, and footers |
| `pptx` | own, standard library (`internal/office`) | `page_count` and `pages`: slide text and speaker notes per slide |
| `odt` | own, standard library (`internal/office`) | `page_count` and `pages`: document body paragraphs and tables |
| `odp` | own, standard library (`internal/office`) | `page_count` and `pages`: presentation slide text |
| `epub` | own, standard library (`internal/office`) | `page_count` and `pages`: spine chapter text in reading order |
| `rtf` | own, standard library (`internal/office`) | `page_count` and `pages`: decoded plain text with control words stripped |

Limits per file: input 50 MiB, output text 12 MiB, scanned page images 2 MiB per page and 6 MiB total, 1,000,000 cells, zip with at most 10,000 entries, XML nesting 256,
an inflation above 200 to 1 refused. A limit that is hit ends the read; the result keeps what was read and says
`truncated`. Every string in the output is untrusted data.

## Sandbox

- **Linux (`sandbox_linux.c`):** Done in a C constructor before the Go runtime starts a second thread: `no_new_privs`,
  descriptors above 2 closed, resource limits (data 2 GiB, CPU 50 s, no file writes, no core dumps), Landlock (no file
  system, no TCP or UDP bind or connect), and seccomp (an allow-list; opening files fails with `EPERM`, sockets, exec,
  ptrace and the like kill the process; threads yes, processes no; no executable mappings).
- **macOS (`sandbox_darwin.go`):** POSIX `setrlimit` caps (CPU 50/55 s, file writes 0, core dumps 0, open descriptors
  64), Go `debug.SetMemoryLimit` (2 GiB ceiling; XNU rejects `RLIMIT_DATA`/`RLIMIT_AS` on arm64), and cleared
  environment variables, paired with strict stdio-only CLI confinement.
- **Windows (`sandbox_windows.go`):** Win32 Job Object capping committed memory (2 GiB), user CPU time (55 s), and
  active processes (1, preventing child spawns) with kill-on-close, die-on-unhandled-exception, UI restrictions, error
  dialog suppression, and cleared environment variables.

The process stops itself after 60 s and refuses to read on a platform without an active sandbox.

## Tests

`just test` runs `internal/sheet`, `internal/office`, and `internal/pdf` (unit tests and the hostile cases of research/74), and `integration/`,
which builds the program with the `probe` tag and checks that a document cannot read another file, write, reach the network,
start a process, map executable memory, use more memory than allowed or run past its time. `scripts/fuzz.sh 60 parse` fuzzes
the readers.
