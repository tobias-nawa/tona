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

// wallLimit is the in-process stop; the parent kills a little later, and CPU time is limited by the sandbox. The
// test build shortens it.
var wallLimit = 60 * time.Second

// probe is set by the test build (probe.go) and runs after the sandbox is on.
var probe func(args []string) int

func main() {
	// Few threads: each costs stack and allocator space, and the work is one document in one stream
	runtime.GOMAXPROCS(4)
	// Collect before the DATA limit of the sandbox (2 GiB) is near
	debug.SetMemoryLimit(1 << 30)
	os.Exit(run(os.Args[1:], os.Stdin, os.Stdout, os.Stderr))
}

func run(args []string, in io.Reader, out, errOut io.Writer) int {
	fs := flag.NewFlagSet("tona-parse", flag.ContinueOnError)
	fs.SetOutput(errOut)
	kind := fs.String("kind", "", "pdf, xlsx, ods, csv, docx, pptx, odt, odp, rtf or epub")
	if err := fs.Parse(args); err != nil {
		return exitUsage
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
	res, err := parse(*kind, data, start.Add(wallLimit*5/6))
	if err != nil {
		fmt.Fprintf(errOut, "tona-parse: %v\n", err)
		if errors.Is(err, errKind) {
			return exitUsage
		}
		return exitFailed
	}
	res.Sandbox = sandbox.Status()
	if err := json.NewEncoder(out).Encode(res); err != nil {
		fmt.Fprintf(errOut, "tona-parse: %v\n", err)
		return exitFailed
	}
	return 0
}

var errKind = errors.New("--kind must be pdf, xlsx, ods, csv, docx, pptx, odt, odp, rtf or epub")

func parse(kind string, data []byte, deadline time.Time) (*doc.Result, error) {
	switch kind {
	case "pdf":
		if !bytes.Contains(data[:min(len(data), 1024)], []byte("%PDF-")) {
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
