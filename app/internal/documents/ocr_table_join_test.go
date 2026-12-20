// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package documents

import (
	"strings"
	"testing"

	"github.com/tobias-nawa/tona/app/internal/engine"
)

const (
	head3  = "<table><tr><th>Item</th><th>Qty</th><th>Price</th></tr>"
	rowsA  = "<tr><td>Bolt</td><td>10</td><td>2.00</td></tr><tr><td>Nut</td><td>20</td><td>1.00</td></tr>"
	rowsB  = "<tr><td>Screw</td><td>5</td><td>3.00</td></tr><tr><td>Washer</td><td>8</td><td>0.50</td></tr></table>"
	bottom = 0.9
)

// pageEnding is a page whose last content is a table cut by the page edge, followed by furniture.
func pageEnding(html string) *DocPage {
	p := DocPageFromOCR(&engine.OCRResult{Blocks: []engine.OCRBlock{
		blk("paragraph_title", "Parts list", false, 0.1, 0.1, 0.6, 0.15),
		blk("table", html, false, 0.1, 0.2, 0.9, bottom),
		blk("page_number", "1", false, 0.48, 0.95, 0.52, 0.97),
		blk("footer", "Company", false, 0.1, 0.96, 0.9, 0.98),
	}})
	return &p
}

// pageStarting is a page whose first content (after the header) is a table.
func pageStarting(html string, box ...float64) *DocPage {
	if len(box) == 0 {
		box = []float64{0.1, 0.08, 0.9, 0.4}
	}
	p := DocPageFromOCR(&engine.OCRResult{Blocks: []engine.OCRBlock{
		blk("header", "Company", false, 0.1, 0.01, 0.9, 0.03),
		blk("table_caption", "Table 1 continued", false, 0.1, 0.04, 0.5, 0.07),
		blk("table", html, false, box...),
		blk("text", "Total on the next page.", false, 0.1, 0.5, 0.9, 0.55),
	}})
	return &p
}

func tableRows(p *DocPage) [][]DocTableCell {
	for _, b := range p.Blocks {
		if b.Kind == "table" {
			return b.Rows
		}
	}
	return nil
}

func TestJoinContinuedTableDropsRepeatedHeaderOnce(t *testing.T) {
	prev := pageEnding(head3 + rowsA + "</table>")
	cur := pageStarting(head3 + rowsB)
	if !JoinContinuedTable(prev, cur) {
		t.Fatal("a continued table was not joined")
	}
	rows := tableRows(prev)
	if len(rows) != 5 {
		t.Fatalf("rows = %d, want 1 header + 4 data", len(rows))
	}
	for i, r := range rows {
		if r[0].Row != i {
			t.Errorf("row %d has index %d", i, r[0].Row)
		}
	}
	md := prev.Markdown()
	if strings.Count(md, "| Item | Qty | Price |") != 1 || !strings.Contains(md, "| Washer | 8 | 0.50 |") {
		t.Errorf("header must stay once and the rows follow:\n%s", md)
	}
	if tableRows(cur) != nil || !strings.Contains(cur.Markdown(), "Total on the next page.") {
		t.Errorf("the second page keeps its other content and loses the table:\n%s", cur.Markdown())
	}
}

func TestJoinContinuedTableWithoutRepeatedHeader(t *testing.T) {
	prev := pageEnding(head3 + rowsA + "</table>")
	cur := pageStarting("<table>" + rowsB)
	if !JoinContinuedTable(prev, cur) {
		t.Fatal("a continued table without a header was not joined")
	}
	if got := len(tableRows(prev)); got != 5 {
		t.Fatalf("rows = %d, want 5 (nothing dropped)", got)
	}
}

func TestJoinContinuedTableLeavesDifferentTables(t *testing.T) {
	cases := map[string]*DocPage{
		"other column count": pageStarting("<table><tr><th>Name</th><th>Date</th></tr><tr><td>A</td><td>B</td></tr></table>"),
		"other width":        pageStarting(head3+rowsB, 0.1, 0.08, 0.4, 0.4),
		"starts low":         pageStarting(head3+rowsB, 0.1, 0.6, 0.9, 0.9),
	}
	for name, cur := range cases {
		prev := pageEnding(head3 + rowsA + "</table>")
		if JoinContinuedTable(prev, cur) {
			t.Errorf("%s: joined", name)
		}
		if len(tableRows(prev)) != 3 {
			t.Errorf("%s: the first table changed", name)
		}
	}
	short := pageEnding(head3 + rowsA + "</table>")
	short.Blocks[1].BBox.Y1 = 0.3
	if JoinContinuedTable(short, pageStarting(head3+rowsB)) {
		t.Error("a table that ends high on its page was joined")
	}
}

func TestJoinContinuedTableNeedsTablesAtTheEdges(t *testing.T) {
	prev := DocPageFromOCR(&engine.OCRResult{Blocks: []engine.OCRBlock{
		blk("table", head3+rowsA+"</table>", false, 0.1, 0.2, 0.9, 0.7),
		blk("text", "A paragraph after the table.", false, 0.1, 0.75, 0.9, 0.8),
	}})
	if JoinContinuedTable(&prev, pageStarting(head3+rowsB)) {
		t.Error("text between the tables: the first table does not end its page")
	}
	text := DocPageFromOCR(&engine.OCRResult{Blocks: []engine.OCRBlock{
		blk("text", "Intro", false, 0.1, 0.05, 0.9, 0.1),
		blk("table", head3+rowsB, false, 0.1, 0.12, 0.9, 0.4),
	}})
	if JoinContinuedTable(pageEnding(head3+rowsA+"</table>"), &text) {
		t.Error("text before the second table: it does not start its page")
	}
	if JoinContinuedTable(&DocPage{}, &DocPage{}) {
		t.Error("two empty pages joined")
	}
}

func TestJoinContinuedTableKeepsHeaderOnlyContinuation(t *testing.T) {
	prev := pageEnding(head3 + rowsA + "</table>")
	if JoinContinuedTable(prev, pageStarting(head3+"</table>")) {
		t.Error("a table with only the repeated header has nothing to add")
	}
}
