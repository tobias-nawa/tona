// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package extract

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"testing"
)

var slideHeading = regexp.MustCompile(`(?m)^## Slide \d+.*$`)

// TestExtractParityCorpus runs the shared corpus that the sandboxed parser (app/parse) also reads, so the two
// readers cannot drift apart on the same file.
func TestExtractParityCorpus(t *testing.T) {
	dir := filepath.Join("..", "..", "..", "data", "contracts", "extract-parity")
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
			res, err := Extract(context.Background(), c.File, data)
			if err != nil {
				t.Fatal(err)
			}
			var sb strings.Builder
			for _, p := range res.Pages {
				sb.WriteString(p.Text + "\n")
			}
			// The extractor adds a "## Slide N" heading that is not file text.
			got := strings.Join(strings.Fields(slideHeading.ReplaceAllString(sb.String(), "")), " ")
			if got != c.Expected {
				t.Fatalf("got %q, want %q", got, c.Expected)
			}
		})
	}
}
