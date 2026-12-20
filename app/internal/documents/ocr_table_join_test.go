// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package documents

import (
	"encoding/json"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/tobias-nawa/tona/app/internal/engine"
)

type joinVectorCase struct {
	Name     string               `json:"name"`
	Pages    [2][]engine.OCRBlock `json:"pages"`
	Expected struct {
		Joined             bool       `json:"joined"`
		FirstPageTableRows [][]string `json:"first_page_table_rows"`
		SecondPageTypes    []string   `json:"second_page_types"`
	} `json:"expected"`
}

// lastTable is the last table block of the page, whatever follows it.
func lastTable(p *DocPage) *DocBlock {
	for i := len(p.Blocks) - 1; i >= 0; i-- {
		if p.Blocks[i].Kind == "table" {
			return &p.Blocks[i]
		}
	}
	return nil
}

func tableRowTexts(p *DocPage) [][]string {
	tbl := lastTable(p)
	if tbl == nil {
		return nil
	}
	var out [][]string
	for _, row := range tbl.Rows {
		texts := make([]string, len(row))
		for c, cell := range row {
			texts[c] = cell.Text
		}
		out = append(out, texts)
	}
	return out
}

// The vectors are shared with the client of tona ocr, which joins the same tables in its output.
func TestJoinContinuedTableVectors(t *testing.T) {
	raw, err := os.ReadFile(filepath.Join("..", "..", "..", "data", "contracts", "vectors", "ocr_table_join.json"))
	if err != nil {
		t.Fatal(err)
	}
	var file struct {
		Cases []joinVectorCase `json:"cases"`
	}
	if err := json.Unmarshal(raw, &file); err != nil {
		t.Fatal(err)
	}
	if len(file.Cases) == 0 {
		t.Fatal("no cases")
	}
	for _, c := range file.Cases {
		t.Run(c.Name, func(t *testing.T) {
			prev := DocPageFromOCR(&engine.OCRResult{Blocks: c.Pages[0]})
			cur := DocPageFromOCR(&engine.OCRResult{Blocks: c.Pages[1]})
			if got := JoinContinuedTable(&prev, &cur); got != c.Expected.Joined {
				t.Fatalf("joined = %v, want %v", got, c.Expected.Joined)
			}
			if got := tableRowTexts(&prev); !slices.EqualFunc(got, c.Expected.FirstPageTableRows, slices.Equal) {
				t.Errorf("rows of the first table = %v, want %v", got, c.Expected.FirstPageTableRows)
			}
			var types []string
			for _, b := range cur.Blocks {
				types = append(types, b.src)
			}
			if !slices.Equal(types, c.Expected.SecondPageTypes) {
				t.Errorf("types left on the second page = %v, want %v", types, c.Expected.SecondPageTypes)
			}
			if c.Expected.Joined {
				for i, row := range lastTable(&prev).Rows {
					if row[0].Row != i {
						t.Errorf("row %d has index %d", i, row[0].Row)
					}
				}
			}
		})
	}
}
