// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Package parseclient starts tona-parse, the sandboxed document reader (app/parse), once per file and returns what
// it read. The process gets the file on standard input and nothing else: no arguments but the kind, an empty
// environment. It is killed when it runs too long or writes too much, and its answer is checked before it is used.
package parseclient

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"sort"
	"strings"
	"time"
)

// Kind is a document type tona-parse reads.
type Kind string

// Supported document kinds for tona-parse.
const (
	PDF       Kind = "pdf"
	PDFRender Kind = "pdf-render"
	XLSX      Kind = "xlsx"
	ODS       Kind = "ods"
	CSV       Kind = "csv"
	DOCX      Kind = "docx"
	PPTX      Kind = "pptx"
	ODT       Kind = "odt"
	ODP       Kind = "odp"
	RTF       Kind = "rtf"
	EPUB      Kind = "epub"
)

const (
	// MaxInput is the largest file that is handed over (the Sources upload cap).
	MaxInput = 50 << 20
	// maxOutput is the most bytes of answer that are read; tona-parse stays below it by design.
	maxOutput = 16 << 20
	maxStderr = 4 << 10
	// DefaultWall is the longest a run may take. tona-parse stops itself at 60 s; this kill is the second line.
	DefaultWall = 75 * time.Second
	exitSandbox = 3
)

// ErrNoSandbox means tona-parse refused to read because it could not sandbox itself on this system.
var ErrNoSandbox = errors.New("document reader has no sandbox on this system")

// kindByExt is the one table of file extensions tona-parse reads; KindOf and Extensions both derive from it.
var kindByExt = map[string]Kind{
	".pdf": PDF, ".xlsx": XLSX, ".xlsm": XLSX, ".ods": ODS, ".csv": CSV, ".tsv": CSV,
	".docx": DOCX, ".pptx": PPTX, ".odt": ODT, ".odp": ODP, ".rtf": RTF, ".epub": EPUB,
}

// Extensions lists the lowercase extensions (with the dot) that KindOf maps to a kind, sorted.
func Extensions() []string {
	out := make([]string, 0, len(kindByExt))
	for ext := range kindByExt {
		out = append(out, ext)
	}
	sort.Strings(out)
	return out
}

// KindOf maps a file name to the kind tona-parse reads; ok is false for any other type.
func KindOf(name string) (kind Kind, ok bool) {
	i := strings.LastIndexByte(name, '.')
	if i < 0 {
		return "", false
	}
	kind, ok = kindByExt[strings.ToLower(name[i:])]
	return kind, ok
}

// Client runs tona-parse.
type Client struct {
	// Binary is the path of tona-parse. Its libraries sit next to it.
	Binary string
	// Wall is the longest a run may take; DefaultWall when zero.
	Wall time.Duration
}

// Parse reads one document. The error text of a failed run comes from the child and is data, not an instruction.
func (c *Client) Parse(ctx context.Context, kind Kind, data []byte) (*Result, error) {
	raw, err := c.runChild(ctx, data, maxOutput, "--kind", string(kind))
	if err != nil {
		return nil, err
	}
	return decode(kind, raw)
}

func (c *Client) runChild(ctx context.Context, data []byte, outLimit int, args ...string) ([]byte, error) {
	if len(data) > MaxInput {
		return nil, fmt.Errorf("file is larger than %d MiB", MaxInput>>20)
	}
	wall := c.Wall
	if wall == 0 {
		wall = DefaultWall
	}
	ctx, cancel := context.WithTimeout(ctx, wall)
	defer cancel()

	out := &capped{limit: outLimit, cancel: cancel}
	errOut := &capped{limit: maxStderr}
	err := runChildProcess(ctx, c.Binary, args, data, out, errOut)
	switch {
	case out.over:
		return nil, fmt.Errorf("document reader wrote more than %d MiB", outLimit>>20)
	case ctx.Err() != nil:
		return nil, fmt.Errorf("document reader ran out of time (%v)", wall)
	case err != nil:
		return nil, runError(err, errOut.String())
	}
	return out.Bytes(), nil
}

type exitCoder interface {
	ExitCode() int
}

func runError(err error, stderr string) error {
	var ec exitCoder
	if errors.As(err, &ec) && ec.ExitCode() == exitSandbox {
		return ErrNoSandbox
	}
	msg := strings.TrimSpace(stderr)
	if msg == "" {
		return fmt.Errorf("document reader failed: %w%s", err, silentExitHint(err))
	}
	return fmt.Errorf("document reader failed: %w: %s", err, msg)
}

// dllInitFailed is STATUS_DLL_INIT_FAILED: a library of the confined reader (pdfium.dll needs user32) cannot start
// where no desktop session exists, for example over ssh or in a service.
const dllInitFailed = 0xC0000142

// silentExitHint names the exit code of a reader that wrote nothing to stderr and, for the code above, what to do.
func silentExitHint(err error) string {
	var ec exitCoder
	if !errors.As(err, &ec) {
		return ""
	}
	if uint32(ec.ExitCode()) == dllInitFailed {
		return " (exit code 0xC0000142: reading PDF files on Windows needs a signed-in desktop session; run it there)"
	}
	return fmt.Sprintf(" (exit code %d)", ec.ExitCode())
}

func decode(kind Kind, raw []byte) (*Result, error) {
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.DisallowUnknownFields()
	var res Result
	if err := dec.Decode(&res); err != nil {
		return nil, fmt.Errorf("document reader answered with invalid JSON: %w", err)
	}
	if _, err := dec.Token(); !errors.Is(err, io.EOF) {
		return nil, errors.New("document reader wrote more than one JSON document")
	}
	if err := res.validate(kind); err != nil {
		return nil, fmt.Errorf("document reader answer rejected: %w", err)
	}
	return &res, nil
}

// capped keeps at most limit bytes; the first byte past it sets over and calls cancel, which kills the child. It
// does not embed bytes.Buffer: io.Copy would use that buffer's ReadFrom and skip the limit.
type capped struct {
	buf    bytes.Buffer
	limit  int
	over   bool
	cancel context.CancelFunc
}

func (c *capped) Bytes() []byte  { return c.buf.Bytes() }
func (c *capped) String() string { return c.buf.String() }

func (c *capped) Write(p []byte) (int, error) {
	if room := c.limit - c.buf.Len(); len(p) > room {
		c.buf.Write(p[:max(room, 0)])
		c.over = true
		if c.cancel != nil {
			c.cancel()
		}
		return len(p), nil
	}
	return c.buf.Write(p)
}
