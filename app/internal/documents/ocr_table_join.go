// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package documents

import "strings"

// skipBetweenTable lists the block types the reference pipeline steps over when it looks for the table at the end of a
// page or at the start of the next one. Source: mineru-vl-utils 2.1.0, post_process/cross_page_table.py,
// SKIP_BETWEEN_TABLE_TYPES, _find_last_table_index, _find_first_table_index and find_cross_page_table_pairs.
var skipBetweenTable = map[string]bool{
	"table_caption": true, "table_footnote": true, "image_caption": true, "image_footnote": true,
	"header": true, "footer": true, "page_number": true, "page_footnote": true,
}

// Geometry of a table that continues on the next page. The reference decides this in can_merge_by_structure of the
// compiled docvortex package (mineru-vl-utils passes both tables and both boxes to it), whose source is not readable;
// these limits are Tona's own. Boxes are fractions of the page.
const (
	// A table cut by the page edge runs to the bottom margin and resumes at the top margin, so its first piece ends in
	// the lower half of its page and its second starts in the upper half. Half the page separates these from a short
	// table in the middle without a tight limit that a large bottom margin would miss. A footer or caption between the
	// pieces is already handled by the skip list above, so it needs no allowance here.
	pageHalf = 0.5
	// The pieces keep the column layout of one table, so their boxes span nearly the same width. The reader's boxes
	// differ by a few percent between pages; 0.8 of the wider span tolerates that and rejects a narrower side table.
	minWidthOverlap = 0.8
)

// JoinContinuedTable appends the table at the top of cur to the table at the bottom of prev when the second is the
// continuation of the first, and reports whether it did. The rows of the second table leave cur. A header row repeated at
// the top of the second table is dropped once.
func JoinContinuedTable(prev, cur *DocPage) bool {
	pi, ci := lastTableIndex(prev.Blocks), firstTableIndex(cur.Blocks)
	if pi < 0 || ci < 0 {
		return false
	}
	a, b := &prev.Blocks[pi], &cur.Blocks[ci]
	if len(a.Rows) == 0 || len(b.Rows) == 0 || a.NumCols != b.NumCols || !tablesAlign(a.BBox, b.BBox) {
		return false
	}
	skip := repeatedHeaderRows(a.Rows, b.Rows)
	data := b.Rows[skip:]
	if len(data) == 0 || len(data[0]) != len(lastRow(a.Rows)) {
		return false
	}
	base := len(a.Rows)
	for r, row := range data {
		moved := make([]DocTableCell, len(row))
		for i, c := range row {
			c.Row = base + r
			moved[i] = c
		}
		a.Rows = append(a.Rows, moved)
	}
	a.BBox = unionBBox(a.BBox, b.BBox)
	cur.Blocks = append(cur.Blocks[:ci], cur.Blocks[ci+1:]...)
	return true
}

func lastRow(rows [][]DocTableCell) []DocTableCell { return rows[len(rows)-1] }

func lastTableIndex(blocks []DocBlock) int {
	for i := len(blocks) - 1; i >= 0; i-- {
		if blocks[i].src == "table" {
			return i
		}
		if !skipBetweenTable[blocks[i].src] {
			return -1
		}
	}
	return -1
}

func firstTableIndex(blocks []DocBlock) int {
	for i := range blocks {
		if blocks[i].src == "table" {
			return i
		}
		if !skipBetweenTable[blocks[i].src] {
			return -1
		}
	}
	return -1
}

func tablesAlign(prev, cur DocBBox) bool {
	if !prev.HasBBox || !cur.HasBBox || prev.Y1 < pageHalf || cur.Y0 > pageHalf {
		return false
	}
	overlap := min(prev.X1, cur.X1) - max(prev.X0, cur.X0)
	narrow := min(prev.X1-prev.X0, cur.X1-cur.X0)
	wide := max(prev.X1-prev.X0, cur.X1-cur.X0)
	return narrow > 0 && overlap >= minWidthOverlap*wide
}

// repeatedHeaderRows counts the leading rows of next that repeat the leading rows of prev. The reference does this in detect_table_headers (docvortex); here it is the longest run of equal rows.
func repeatedHeaderRows(prev, next [][]DocTableCell) int {
	n := 0
	for n < len(prev) && n < len(next) && sameRow(prev[n], next[n]) {
		n++
	}
	return n
}

func sameRow(a, b []DocTableCell) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if !strings.EqualFold(strings.TrimSpace(a[i].Text), strings.TrimSpace(b[i].Text)) {
			return false
		}
	}
	return true
}
