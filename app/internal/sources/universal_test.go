// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package sources

import (
	"archive/zip"
	"bytes"
	"context"
	"errors"
	"io"
	"strings"
	"testing"

	"github.com/tobias-nawa/tona/app/internal/extract"
	"github.com/tobias-nawa/tona/app/internal/parseclient"
)

func makeSourceZip(t *testing.T, parts map[string]string) []byte {
	t.Helper()
	var buf bytes.Buffer
	zw := zip.NewWriter(&buf)
	for k, v := range parts {
		w, err := zw.Create(k)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := io.WriteString(w, v); err != nil {
			t.Fatal(err)
		}
	}
	if err := zw.Close(); err != nil {
		t.Fatal(err)
	}
	return buf.Bytes()
}

func TestSourcesUniversalOfficeAndODS(t *testing.T) {
	s, _ := open(t)
	idx := &fakeIndex{}
	s.Index = idx

	docx := makeSourceZip(t, map[string]string{
		"word/document.xml": `<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body><w:p><w:r><w:t>Design Spec v2</w:t></w:r></w:p></w:body></w:document>`,
	})
	srcDocx, err := s.AddContext(context.Background(), "spec.docx", Uploaded, "Uploaded from this PC", bytes.NewReader(docx))
	if err != nil || !srcDocx.HasText {
		t.Fatalf("docx source failed: err=%v src=%+v", err, srcDocx)
	}
	if txt, err := s.Text(srcDocx.ID); err != nil || !strings.Contains(txt, "Design Spec v2") {
		t.Fatalf("docx source text mismatch: err=%v txt=%q", err, txt)
	}

	ods := makeSourceZip(t, map[string]string{
		"content.xml": `<office:document-content xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0" xmlns:table="urn:oasis:names:tc:opendocument:xmlns:table:1.0" xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0"><office:body><office:spreadsheet><table:table table:name="Budget"><table:table-row><table:table-cell office:value-type="string"><text:p>Team</text:p></table:table-cell><table:table-cell office:value-type="string"><text:p>Cost</text:p></table:table-cell></table:table-row><table:table-row><table:table-cell office:value-type="string"><text:p>Core</text:p></table:table-cell><table:table-cell office:value-type="float" office:value="500"><text:p>500</text:p></table:table-cell></table:table-row></table:table></office:spreadsheet></office:body></office:document-content>`,
	})
	srcODS, err := s.AddContext(context.Background(), "budget.ods", Uploaded, "Uploaded from this PC", bytes.NewReader(ods))
	if err != nil || !srcODS.HasText {
		t.Fatalf("ods source failed: err=%v src=%+v", err, srcODS)
	}
	if txt, err := s.Text(srcODS.ID); err != nil || !strings.Contains(txt, "| Core | 500 |") {
		t.Fatalf("ods markdown mismatch: err=%v txt=%q", err, txt)
	}
	if len(idx.put) != 2 {
		t.Fatalf("expected 2 indexed sources, got %d", len(idx.put))
	}
}

func TestSourcesSVGAndAudioAndEncrypted(t *testing.T) {
	s, _ := open(t)
	idx := &fakeIndex{}
	s.Index = idx

	srcSVG, err := s.AddContext(context.Background(), "flow.svg", Uploaded, "Uploaded from this PC", strings.NewReader(`<svg><text>Pipeline</text></svg>`))
	if err != nil || !srcSVG.HasText {
		t.Fatalf("svg source failed: err=%v src=%+v", err, srcSVG)
	}
	if k, _ := MediaType("flow.svg"); k != "" {
		t.Fatalf("SVG must never be served via MediaType, got %q", k)
	}

	s.Transcriber = func(_ context.Context, _, _ string, _ []byte) (string, error) {
		return "Meeting summary: adopt universal formats.", nil
	}
	srcAudio, err := s.AddContext(context.Background(), "call.webm", Uploaded, "Uploaded from this PC", bytes.NewReader([]byte("webm-audio")))
	if err != nil || !srcAudio.HasText {
		t.Fatalf("audio source failed: err=%v src=%+v", err, srcAudio)
	}
	if txt, err := s.Text(srcAudio.ID); err != nil || !strings.Contains(txt, "adopt universal formats") {
		t.Fatalf("audio transcript missing: err=%v txt=%q", err, txt)
	}
	if len(idx.put) != 2 {
		t.Fatalf("expected 2 indexed sources, got %d", len(idx.put))
	}

	ole2 := append([]byte{0xD0, 0xCF, 0x11, 0xE0, 0xA1, 0xB1, 0x1A, 0xE1},
		[]byte{'E', 0, 'n', 0, 'c', 0, 'r', 0, 'y', 0, 'p', 0, 't', 0, 'e', 0, 'd', 0, 'P', 0, 'a', 0, 'c', 0, 'k', 0, 'a', 0, 'g', 0, 'e', 0}...)
	if _, err := s.AddContext(context.Background(), "locked.docx", Uploaded, "Uploaded from this PC", bytes.NewReader(ole2)); !errors.Is(err, extract.ErrPasswordProtected) {
		t.Fatalf("expected ErrPasswordProtected, got %v", err)
	}
}

type fakeSourceParser struct {
	calls []parseclient.Kind
	fn    func(kind parseclient.Kind, data []byte) (*parseclient.Result, error)
}

func (f *fakeSourceParser) Parse(_ context.Context, kind parseclient.Kind, data []byte) (*parseclient.Result, error) {
	f.calls = append(f.calls, kind)
	return f.fn(kind, data)
}

func TestSourcesRoutesOfficeThroughSandboxedParserFirst(t *testing.T) {
	s, _ := open(t)
	fp := &fakeSourceParser{
		fn: func(kind parseclient.Kind, _ []byte) (*parseclient.Result, error) {
			return &parseclient.Result{
				Kind:  string(kind),
				Pages: []parseclient.Page{{N: 1, Text: "Sandboxed source " + string(kind)}},
			}, nil
		},
	}
	s.Parser = fp

	cases := []struct {
		file string
		want parseclient.Kind
	}{
		{"memo.docx", parseclient.DOCX},
		{"sales.xlsx", parseclient.XLSX},
		{"budget.ods", parseclient.ODS},
		{"guide.epub", parseclient.EPUB},
		{"notes.rtf", parseclient.RTF},
	}
	for _, tc := range cases {
		src, err := s.AddContext(context.Background(), tc.file, Uploaded, "Uploaded from this PC", strings.NewReader("stub-bytes"))
		if err != nil || !src.HasText {
			t.Fatalf("add %s failed: err=%v src=%+v", tc.file, err, src)
		}
		txt, err := s.Text(src.ID)
		if err != nil || !strings.Contains(txt, "Sandboxed source "+string(tc.want)) {
			t.Fatalf("%s text mismatch: err=%v txt=%q", tc.file, err, txt)
		}
	}
	if len(fp.calls) != len(cases) {
		t.Fatalf("parser called %d times, want %d: %v", len(fp.calls), len(cases), fp.calls)
	}
	for i, tc := range cases {
		if fp.calls[i] != tc.want {
			t.Fatalf("call %d kind = %q, want %q", i, fp.calls[i], tc.want)
		}
	}

	// Unsupported format (.svg) must bypass Parser.Parse and use pure-Go extract.
	srcSVG, err := s.AddContext(context.Background(), "diagram.svg", Uploaded, "Uploaded from this PC", strings.NewReader(`<svg><text>PureGoSVG</text></svg>`))
	if err != nil || !srcSVG.HasText || len(fp.calls) != len(cases) {
		t.Fatalf("svg should bypass parser: err=%v calls=%d src=%+v", err, len(fp.calls), srcSVG)
	}
}

func TestSourcesFallbackToPureGoOnErrNoSandbox(t *testing.T) {
	s, _ := open(t)
	s.Parser = &fakeSourceParser{
		fn: func(_ parseclient.Kind, _ []byte) (*parseclient.Result, error) {
			return nil, parseclient.ErrNoSandbox
		},
	}
	docx := makeSourceZip(t, map[string]string{
		"word/document.xml": `<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body><w:p><w:r><w:t>Fallback Source OK</w:t></w:r></w:p></w:body></w:document>`,
	})
	fbSrc, err := s.AddContext(context.Background(), "fallback.docx", Uploaded, "Uploaded from this PC", bytes.NewReader(docx))
	if err != nil || !fbSrc.HasText {
		t.Fatalf("ErrNoSandbox fallback failed: err=%v src=%+v", err, fbSrc)
	}
	if txt, err := s.Text(fbSrc.ID); err != nil || !strings.Contains(txt, "Fallback Source OK") {
		t.Fatalf("fallback text mismatch: err=%v txt=%q", err, txt)
	}
}

func TestSourcesPDFParser(t *testing.T) {
	s, _ := open(t)
	idx := &fakeIndex{}
	s.Index = idx

	// Without Parser, uploading a PDF stores original cleanly with HasText=false.
	rawNoParser, err := s.Add("scan.pdf", Uploaded, "Uploaded from this PC", strings.NewReader("%PDF-1.4\n"))
	if err != nil || rawNoParser.HasText {
		t.Fatalf("pdf without parser: err=%v src=%+v", err, rawNoParser)
	}

	s.Parser = &fakeSourceParser{
		fn: func(kind parseclient.Kind, data []byte) (*parseclient.Result, error) {
			if kind != parseclient.PDF || !bytes.HasPrefix(data, []byte("%PDF-")) {
				return nil, errors.New("not pdf")
			}
			return &parseclient.Result{
				Kind: string(parseclient.PDF),
				Pages: []parseclient.Page{
					{N: 1, Text: "Quarterly budget total: 12,450 EUR"},
					{N: 2, Text: "Appendix"},
				},
			}, nil
		},
	}
	src, err := s.Add("budget-q1.pdf", Uploaded, "Uploaded from this PC", strings.NewReader("%PDF-1.4\nbody"))
	if err != nil || !src.HasText || src.Pages != 2 {
		t.Fatalf("pdf with parser: err=%v src=%+v", err, src)
	}
	txt, err := s.Text(src.ID)
	if err != nil || !strings.Contains(txt, "12,450 EUR") {
		t.Fatalf("pdf text mismatch: err=%v txt=%q", err, txt)
	}
	if len(idx.put) != 1 || idx.put[0] != src.ID {
		t.Fatalf("expected pdf indexed, got %v", idx.put)
	}
}
