// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package documents

import (
	"strings"
	"testing"

	"github.com/tobias-nawa/tona/app/internal/engine"
)

func blk(typ, content string, merge bool, bbox ...float64) engine.OCRBlock {
	b := engine.OCRBlock{Type: typ, Content: content, MergePrev: merge}
	copy(b.BBox[:], bbox)
	return b
}

func TestDocPageFromOCRStructure(t *testing.T) {
	res := &engine.OCRResult{Blocks: []engine.OCRBlock{
		blk("header", "Stadtwerke Berlin", false, 0.1, 0.02, 0.5, 0.04),
		blk("doc_title", "Annual report", false, 0.1, 0.06, 0.9, 0.1),
		blk("paragraph_title", "1 Summary", false, 0.1, 0.12, 0.5, 0.14),
		blk("text", "The year began with", false, 0.1, 0.15, 0.9, 0.2),
		blk("image", "", false, 0.1, 0.3, 0.9, 0.4),
		blk("text", "a strong quarter.", true, 0.1, 0.21, 0.6, 0.23),
		blk("equation", `E = mc^2`, false, 0.3, 0.5, 0.7, 0.55),
		blk("code", "total = 42", false, 0.1, 0.6, 0.5, 0.65),
		blk("page_number", "7", false, 0.48, 0.95, 0.52, 0.97),
		blk("footer", "Confidential", false, 0.1, 0.96, 0.9, 0.98),
	}}
	page := DocPageFromOCR(res)
	if page.PageNumber != "7" {
		t.Errorf("PageNumber = %q, want 7", page.PageNumber)
	}
	kinds := make([]string, 0, len(page.Blocks))
	for _, b := range page.Blocks {
		kinds = append(kinds, b.Kind)
	}
	want := "page_header heading heading text formula code page_footer"
	if strings.Join(kinds, " ") != want {
		t.Fatalf("kinds = %v, want %s", kinds, want)
	}
	if page.Blocks[1].Level != 1 || page.Blocks[2].Level != 2 {
		t.Errorf("heading levels = %d, %d, want 1 and 2", page.Blocks[1].Level, page.Blocks[2].Level)
	}
	merged := page.Blocks[3]
	if merged.Text != "The year began with a strong quarter." || merged.BBox.Y1 != 0.23 || merged.BBox.X1 != 0.9 {
		t.Errorf("merged block = %+v", merged)
	}
	md := page.Markdown()
	for _, line := range []string{"# Annual report", "## 1 Summary", "$$\nE = mc^2\n$$", "```\ntotal = 42\n```"} {
		if !strings.Contains(md, line) {
			t.Errorf("markdown lacks %q:\n%s", line, md)
		}
	}
	if strings.Contains(md, "\n7\n") || strings.HasSuffix(md, "7") {
		t.Errorf("the page number belongs outside the text:\n%s", md)
	}
	if DocPageFromOCR(nil).Blocks != nil {
		t.Error("no result, no blocks")
	}
}

func TestDocPageFromOCRMergeOnlyJoinsRunningText(t *testing.T) {
	page := DocPageFromOCR(&engine.OCRResult{Blocks: []engine.OCRBlock{
		blk("paragraph_title", "Heading", false),
		blk("text", "continues the heading?", true),
		blk("table", "<table><tr><td>a</td></tr></table>", false),
		blk("text", "after the table", true),
	}}).Blocks
	if len(page) != 4 {
		t.Fatalf("merge_prev must join running text only, got %d blocks: %+v", len(page), page)
	}
}

func TestParseHTMLTable(t *testing.T) {
	rows, cols := parseHTMLTable(`<table><tr><th colspan="2">Item &amp; price</th><th>Qty</th></tr>` +
		`<tr><td rowspan="2">Widget</td><td>$10<br/>net</td><td>2</td></tr><tr><td>$12</td><td>3</td></tr></table>`)
	if len(rows) != 3 || cols != 3 {
		t.Fatalf("rows=%d cols=%d, want 3 and 3: %+v", len(rows), cols, rows)
	}
	if h := rows[0][0]; h.Text != "Item & price" || h.ColSpan != 2 || !h.IsColHeader {
		t.Errorf("header cell = %+v", h)
	}
	if c := rows[1][0]; c.Text != "Widget" || c.RowSpan != 2 || c.Col != 0 {
		t.Errorf("rowspan cell = %+v", c)
	}
	if c := rows[1][1]; c.Text != "$10 net" {
		t.Errorf("a <br/> is a space in a cell, got %q", c.Text)
	}
	// The cell below a rowspan starts at the next free column
	if c := rows[2][0]; c.Text != "$12" || c.Col != 1 {
		t.Errorf("cell under a rowspan = %+v, want column 1", c)
	}
	if md := renderTableMarkdown(rows, cols); !strings.HasPrefix(md, "| Item & price |") || !strings.Contains(md, "| --- |") {
		t.Errorf("markdown table:\n%s", md)
	}
}

func TestParseHTMLTableWithoutCells(t *testing.T) {
	if r, c := parseHTMLTable("no table here"); len(r) != 0 || c != 0 {
		t.Errorf("text without cells gave rows=%d cols=%d", len(r), c)
	}
}

func TestParseHTMLTableLimits(t *testing.T) {
	var sb strings.Builder
	sb.WriteString("<table>")
	for r := 0; r < maxTableRows+50; r++ {
		sb.WriteString("<tr>")
		for c := 0; c < maxTableCols+10; c++ {
			sb.WriteString("<td>x</td>")
		}
		sb.WriteString("</tr>")
	}
	rows, cols := parseHTMLTable(sb.String())
	if len(rows) != maxTableRows || cols != maxTableCols {
		t.Fatalf("rows=%d cols=%d, want %d and %d", len(rows), cols, maxTableRows, maxTableCols)
	}
	for _, row := range rows {
		if len(row) > maxTableCols {
			t.Fatalf("a row has %d cells", len(row))
		}
	}
}
