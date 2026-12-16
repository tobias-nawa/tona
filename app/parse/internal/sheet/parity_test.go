// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package sheet

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tobias-nawa/tona/parse/internal/doc"
	"github.com/tobias-nawa/tona/parse/internal/office"
)

// TestExtractParityCorpus runs the shared corpus that the in-process extractor (app/internal/extract) also reads, so
// the sandboxed parser and the extractor cannot drift apart on the same file.
func TestExtractParityCorpus(t *testing.T) {
	dir := filepath.Join("..", "..", "..", "..", "data", "contracts", "extract-parity")
	raw, err := os.ReadFile(filepath.Join(dir, "cases.json"))
	if err != nil {
		t.Fatal(err)
	}
	var corpus struct {
		Cases []struct{ File, Expected string } `json:"cases"`
	}
	if err := json.Unmarshal(raw, &corpus); err != nil || len(corpus.Cases) == 0 {
		t.Fatalf("cases.json: %v", err)
	}
	for _, c := range corpus.Cases {
		t.Run(c.File, func(t *testing.T) {
			data, err := os.ReadFile(filepath.Join(dir, c.File))
			if err != nil {
				t.Fatal(err)
			}
			res, err := parseByExt(filepath.Ext(c.File), data)
			if err != nil {
				t.Fatal(err)
			}
			if got := strings.Join(strings.Fields(parityText(res)), " "); got != c.Expected {
				t.Fatalf("got %q, want %q", got, c.Expected)
			}
		})
	}
}

func parityText(res *doc.Result) string {
	var sb strings.Builder
	for _, p := range res.Pages {
		sb.WriteString(p.Text + "\n")
	}
	for _, s := range res.Sheets {
		for _, row := range s.Rows {
			sb.WriteString(strings.Join(row, ";") + "\n")
		}
	}
	return sb.String()
}

// parseByExt mirrors the kind dispatch in cmd/tona-parse without the PDF dependency, which needs cgo.
func parseByExt(ext string, data []byte) (*doc.Result, error) {
	switch ext {
	case ".csv":
		return ParseCSV(data)
	case ".docx":
		return office.ParseDOCX(data)
	case ".pptx":
		return office.ParsePPTX(data)
	case ".odt":
		return office.ParseODT(data)
	case ".odp":
		return office.ParseODP(data)
	}
	return office.ParseRTF(data)
}
