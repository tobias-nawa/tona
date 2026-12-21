// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package documents

import "strings"

// Limits for the HTML table of one block; the reader is a local model, but its answer is still untrusted input.
const (
	maxTableRows = 512
	maxTableCols = 64
)

// parseHTMLTable reads the cells of the HTML table in a block (<table>, <tr>, <th>, <td> with colspan and rowspan) into
// rows of resolved cells and returns them with the number of columns. Cells covered by a span are left empty.
func parseHTMLTable(s string) ([][]DocTableCell, int) {
	var (
		rows    [][]DocTableCell
		cur     []DocTableCell
		cell    *DocTableCell
		text    strings.Builder
		numCols int
	)
	// covered[row][col] marks grid positions taken by a rowspan of an earlier row
	covered := map[[2]int]bool{}
	col := 0
	closeCell := func() {
		if cell == nil {
			return
		}
		cell.Text = cleanInlineText(text.String())
		text.Reset()
		cur = append(cur, *cell)
		cell = nil
	}
	closeRow := func() {
		closeCell()
		if len(cur) > 0 && len(rows) < maxTableRows {
			rows = append(rows, cur)
		}
		cur, col = nil, 0
	}
	for pos := 0; pos < len(s); {
		lt := strings.IndexByte(s[pos:], '<')
		if lt < 0 {
			text.WriteString(s[pos:])
			break
		}
		text.WriteString(s[pos : pos+lt])
		tag, ok := readTag(s, pos+lt)
		if !ok {
			break
		}
		pos = tag.endPos
		switch {
		case tag.name == "tr":
			closeRow()
		case (tag.name == "td" || tag.name == "th") && !tag.closing:
			closeCell()
			text.Reset()
			for covered[[2]int{len(rows), col}] {
				col++
			}
			c := DocTableCell{
				Row:         len(rows),
				Col:         col,
				RowSpan:     clampInt(parseIntAttr(tag.attrs, "rowspan", 1), 1, maxTableRows),
				ColSpan:     clampInt(parseIntAttr(tag.attrs, "colspan", 1), 1, maxTableCols),
				IsColHeader: tag.name == "th",
			}
			if col >= maxTableCols {
				continue
			}
			for r := 1; r < c.RowSpan; r++ {
				for k := 0; k < c.ColSpan; k++ {
					covered[[2]int{c.Row + r, c.Col + k}] = true
				}
			}
			col += c.ColSpan
			numCols = max(numCols, min(col, maxTableCols))
			cell = &c
		case tag.name == "td" || tag.name == "th":
			closeCell()
		case tag.name == "br":
			text.WriteByte(' ')
		}
	}
	closeRow()
	return rows, numCols
}
