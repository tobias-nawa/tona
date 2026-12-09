# tona-parse

Reads one document from standard input and writes its text as one JSON document to standard output. `tona-app` starts
one process per file (`app/internal/parseclient`). It is its own Go module so `tona-app` stays cgo-free without linking PDFium.

```sh
just parse                                                                  # work/build/parse/tona-parse and libpdfium.so
work/build/parse/tona-parse --kind pdf < file.pdf                           # pdf, xlsx, ods or csv
work/build/parse/tona-parse --kind pdf-render --page 1 --max-dim 800 < f.pdf
```

| Kind | Reader | Output |
|---|---|---|
| `pdf` | PDFium (native, cgo; `toolchain/pdfium.toml`) | `page_count` and `pages`: text and word boxes per page; scanned pages without extractable text set `needs_ocr` and carry a capped PNG/JPEG page rendering |
| `pdf-render` | PDFium (native, cgo; `toolchain/pdfium.toml`) | one rendered page (`page`, `page_count`, `width`, `height`, `image_mime`, `image_base64`) capped at 2 MiB and 1600 px longest edge |
| `xlsx` | own, standard library | `sheets`: rows of cell text; stored formula results; dates as ISO text |
| `ods` | own, standard library | same |
| `csv` | `encoding/csv` | same, one sheet; delimiter from the first line |

Limits per file: input 50 MiB, output text 12 MiB, scanned page images 2 MiB per page and 6 MiB total, 1,000,000 cells, zip with at most 10,000 entries, XML nesting 256,
an inflation above 200 to 1 refused. A limit that is hit ends the read; the result keeps what was read and says
`truncated`. Every string in the output is untrusted data.

## Sandbox (Linux)

Done in a C constructor before the Go runtime starts a second thread (`internal/sandbox`): no_new_privs, descriptors above 2
closed, resource limits (data 2 GiB, CPU 50 s, no file writes), Landlock (no file system, no TCP or UDP bind or connect),
seccomp (an allow-list; opening files fails with EPERM, sockets, exec, ptrace and the like kill the process; threads
yes, processes no; no executable mappings). The process stops itself after 60 s. `tona-parse` refuses to read on a system
without a sandbox (macOS and Windows have none yet; there the build has no PDF reader either).

## Tests

`just test` runs `internal/sheet` and `internal/pdf` (unit tests and the hostile cases of research/74), and `integration/`,
which builds the program with the `probe` tag and checks that a document cannot read another file, write, reach the network,
start a process, map executable memory, use more memory than allowed or run past its time. `scripts/fuzz.sh 60 parse` fuzzes
the readers.
