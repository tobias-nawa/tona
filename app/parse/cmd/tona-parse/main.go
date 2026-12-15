// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Command tona-parse reads one document from standard input and writes its text as one JSON document to standard
// output: `tona-parse --kind pdf|xlsx|ods|csv`. tona-app starts one process per file. Before it reads the first byte
// the process has given up the file system, the network, new processes and most system calls (package sandbox); a
// system without that sandbox refuses to read anything. The output is untrusted data to its reader.
package main

import (
	"bytes"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"runtime"
	"runtime/debug"
	"time"

	"github.com/tobias-nawa/tona/parse/internal/doc"
	"github.com/tobias-nawa/tona/parse/internal/office"
	"github.com/tobias-nawa/tona/parse/internal/pdf"
	"github.com/tobias-nawa/tona/parse/internal/sandbox"
	"github.com/tobias-nawa/tona/parse/internal/sheet"
)

const (
	exitFailed  = 1 // the file could not be read: the reason is on standard error
	exitUsage   = 2
	exitSandbox = 3
	exitTimeout = 4
)

var (
	version = "dev"
	commit  = "unknown"
)

func versionLine() string {
	return fmt.Sprintf("tona-parse %s (%s)\n", version, commit)
}

// wallLimit is the in-process stop; the parent kills a little later, and CPU time is limited by the sandbox. The
// test build shortens it.
var wallLimit = 60 * time.Second

// probe is set by the test build (probe.go) and runs after the sandbox is on.
var probe func(args []string) int

func main() {
	// Apply OS-level restrictions before reading flags or any untrusted bytes from stdin.
	sandbox.Apply()
	// Few threads: each costs stack and allocator space, and the work is one document in one stream
	runtime.GOMAXPROCS(4)
	// Collect before the DATA limit of the sandbox (2 GiB) is near
	debug.SetMemoryLimit(1 << 30)
	os.Exit(run(os.Args[1:], os.Stdin, os.Stdout, os.Stderr))
}

func run(args []string, in io.Reader, out, errOut io.Writer) int {
	fs := flag.NewFlagSet("tona-parse", flag.ContinueOnError)
	fs.SetOutput(errOut)
	kind := fs.String("kind", "", "pdf, pdf-render, xlsx, ods, csv, docx, pptx, odt, odp, rtf or epub")
	page := fs.Int("page", 1, "1-based page number for --kind pdf-render")
	maxDim := fs.Int("max-dim", doc.DefaultRenderDim, "maximum rendered edge in pixels for --kind pdf-render")
	showVersion := fs.Bool("version", false, "print version and exit")
	if err := fs.Parse(args); err != nil {
		return exitUsage
	}
	if *showVersion {
		_, _ = fmt.Fprint(out, versionLine())
		return 0
	}
	if !sandbox.Active() {
		fmt.Fprintln(errOut, "tona-parse: no sandbox on this system; refusing to read the file")
		return exitSandbox
	}
	start := time.Now()
	go watchdog(start.Add(wallLimit), errOut)
	if probe != nil && fs.NArg() > 0 {
		return probe(fs.Args())
	}
	data, err := io.ReadAll(io.LimitReader(in, doc.MaxInput+1))
	if err != nil || len(data) > doc.MaxInput {
		fmt.Fprintf(errOut, "tona-parse: input is unreadable or larger than %d MiB\n", doc.MaxInput>>20)
		return exitFailed
	}
	deadline := start.Add(wallLimit * 5 / 6)
	if *kind == "pdf-render" {
		return runRender(data, *page, *maxDim, deadline, out, errOut)
	}
	res, err := parse(*kind, data, deadline)
	if err != nil {
		fmt.Fprintf(errOut, "tona-parse: %v\n", err)
		if errors.Is(err, errKind) {
			return exitUsage
		}
		return exitFailed
	}
	res.Sandbox = sandbox.Status()
	return writeJSON(res, out, errOut)
}

func runRender(data []byte, page, maxDim int, deadline time.Time, out, errOut io.Writer) int {
	if page < 1 {
		fmt.Fprintln(errOut, "tona-parse: --page must be >= 1")
		return exitUsage
	}
	if maxDim < 0 {
		fmt.Fprintln(errOut, "tona-parse: --max-dim must be >= 0")
		return exitUsage
	}
	if !hasPDFHeader(data) {
		fmt.Fprintln(errOut, "tona-parse: not a PDF: no %PDF- header")
		return exitFailed
	}
	rendered, err := pdf.RenderPage(data, page, maxDim, deadline)
	if err != nil {
		fmt.Fprintf(errOut, "tona-parse: %v\n", err)
		return exitFailed
	}
	rendered.Sandbox = sandbox.Status()
	return writeJSON(rendered, out, errOut)
}

func writeJSON(v any, out, errOut io.Writer) int {
	enc := json.NewEncoder(out)
	enc.SetEscapeHTML(false)
	if err := enc.Encode(v); err != nil {
		fmt.Fprintf(errOut, "tona-parse: %v\n", err)
		return exitFailed
	}
	return 0
}

func hasPDFHeader(data []byte) bool {
	return bytes.Contains(data[:min(len(data), 1024)], []byte("%PDF-"))
}

var errKind = errors.New("--kind must be pdf, pdf-render, xlsx, ods, csv, docx, pptx, odt, odp, rtf or epub")

func parse(kind string, data []byte, deadline time.Time) (*doc.Result, error) {
	switch kind {
	case "pdf":
		if !hasPDFHeader(data) {
			return nil, errors.New("not a PDF: no %PDF- header")
		}
		return pdf.Parse(data, deadline)
	case "xlsx":
		return sheet.ParseXLSX(data)
	case "ods":
		return sheet.ParseODS(data)
	case "csv":
		return sheet.ParseCSV(data)
	case "docx":
		return office.ParseDOCX(data)
	case "pptx":
		return office.ParsePPTX(data)
	case "odt":
		return office.ParseODT(data)
	case "odp":
		return office.ParseODP(data)
	case "rtf":
		return office.ParseRTF(data)
	case "epub":
		return office.ParseEPUB(data)
	}
	return nil, errKind
}

// watchdog ends the process when a parser does not come back, for example inside PDFium.
func watchdog(at time.Time, errOut io.Writer) {
	time.Sleep(time.Until(at))
	fmt.Fprintln(errOut, "tona-parse: time limit reached")
	os.Exit(exitTimeout)
}
