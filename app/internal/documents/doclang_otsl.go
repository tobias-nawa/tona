// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package documents

import (
	"math"
	"strings"

	"github.com/tobias-nawa/tona/app/internal/parseclient"
)

func parseOTSLTable(s string) ([][]DocTableCell, int) {
	var rows [][]DocTableCell
	var curRow []DocTableCell
	col, numCols := 0, 0
	pos := 0
	for pos < len(s) {
		lt := strings.IndexByte(s[pos:], '<')
		if lt < 0 {
			break
		}
		tag, ok := readTag(s, pos+lt)
		if !ok {
			break
		}
		pos = tag.endPos
		if tag.closing {
			continue
		}
		if tag.name == "nl" {
			if len(curRow) > 0 {
				rows = append(rows, curRow)
				numCols = max(numCols, col)
				curRow, col = nil, 0
			}
			continue
		}
		text, nextPos := readUntilNextTag(s, pos)
		pos = nextPos
		col = applyOTSLToken(tag.name, cleanInlineText(text), rows, &curRow, col)
	}
	if len(curRow) > 0 {
		rows = append(rows, curRow)
		numCols = max(numCols, col)
	}
	return rows, numCols
}

func readUntilNextTag(s string, pos int) (string, int) {
	var sb strings.Builder
	for pos < len(s) {
		lt := strings.IndexByte(s[pos:], '<')
		if lt < 0 {
			sb.WriteString(s[pos:])
			return sb.String(), len(s)
		}
		sb.WriteString(s[pos : pos+lt])
		tag, ok := readTag(s, pos+lt)
		if !ok {
			return sb.String(), len(s)
		}
		if isOTSLTag(tag.name) {
			return sb.String(), pos + lt
		}
		if tag.name == "br" {
			sb.WriteByte(' ')
		}
		pos = tag.endPos
	}
	return sb.String(), pos
}

func isOTSLTag(name string) bool {
	switch name {
	case "fcel", "ecel", "ched", "rhed", "srow", "lcel", "ucel", "xcel", "nl":
		return true
	}
	return false
}

func applyOTSLToken(tag, text string, prevRows [][]DocTableCell, curRow *[]DocTableCell, col int) int {
	rowIdx := len(prevRows)
	switch tag {
	case "fcel", "ched", "rhed", "srow":
		*curRow = append(*curRow, DocTableCell{
			Text:        text,
			Row:         rowIdx,
			Col:         col,
			RowSpan:     1,
			ColSpan:     1,
			IsColHeader: tag == "ched",
			IsRowHeader: tag == "rhed",
			IsSection:   tag == "srow",
		})
		return col + 1
	case "ecel":
		*curRow = append(*curRow, DocTableCell{Row: rowIdx, Col: col, RowSpan: 1, ColSpan: 1})
		return col + 1
	case "lcel":
		if n := len(*curRow); n > 0 {
			(*curRow)[n-1].ColSpan++
		}
		return col + 1
	case "ucel", "xcel":
		extendUpperCell(prevRows, col)
		return col + 1
	}
	return col
}

func extendUpperCell(prevRows [][]DocTableCell, col int) {
	for r := len(prevRows) - 1; r >= 0; r-- {
		for i := range prevRows[r] {
			c := &prevRows[r][i]
			if c.Col <= col && col < c.Col+c.ColSpan {
				c.RowSpan++
				return
			}
		}
	}
}

// Markdown renders the parsed DocLang page as clean Markdown with pipe tables.
func (p DocPage) Markdown() string {
	var parts []string
	for _, b := range p.Blocks {
		if rendered := renderBlockMarkdown(b); rendered != "" {
			parts = append(parts, rendered)
		}
	}
	return strings.TrimSpace(strings.Join(parts, "\n\n"))
}

func renderBlockMarkdown(b DocBlock) string {
	switch b.Kind {
	case "heading":
		lvl := clampInt(b.Level, 1, 6)
		return strings.Repeat("#", lvl) + " " + b.Text
	case "list_item":
		return "- " + b.Text
	case "code":
		return "```\n" + b.Text + "\n```"
	case "table":
		return renderTableMarkdown(b.Rows, b.NumCols)
	default:
		return b.Text
	}
}

func renderTableMarkdown(rows [][]DocTableCell, numCols int) string {
	if len(rows) == 0 || numCols <= 0 {
		return ""
	}
	var sb strings.Builder
	for rIdx, row := range rows {
		vals := make([]string, numCols)
		for _, c := range row {
			if c.Col >= 0 && c.Col < numCols {
				vals[c.Col] = strings.ReplaceAll(c.Text, "|", `\|`)
			}
		}
		sb.WriteString("| ")
		sb.WriteString(strings.Join(vals, " | "))
		sb.WriteString(" |\n")
		if rIdx == 0 {
			seps := make([]string, numCols)
			for i := range seps {
				seps[i] = "---"
			}
			sb.WriteString("| ")
			sb.WriteString(strings.Join(seps, " | "))
			sb.WriteString(" |\n")
		}
	}
	return strings.TrimRight(sb.String(), "\n")
}

// ToParsePage converts a parsed DocLang page into a parseclient.Page with positioned Word boxes
// derived from Granite Docling's normalized bounding boxes so downstream field grounding works.
func (p DocPage) ToParsePage(pageN int, width, height float64) parseclient.Page {
	if width <= 0 {
		width = 595.0
	}
	if height <= 0 {
		height = 842.0
	}
	md := p.Markdown()
	var words []parseclient.Word
	fallbackY := 24.0
	for _, b := range p.Blocks {
		if b.Kind == "table" {
			words = append(words, tableBlockWords(b, width, height, fallbackY)...)
			fallbackY += float64(len(b.Rows)+1) * 16.0
			continue
		}
		words = append(words, textBlockWords(b, width, height, fallbackY)...)
		fallbackY += 20.0
	}
	if len(words) == 0 && strings.TrimSpace(md) != "" {
		plain := parseclient.PagesFromPlainText(md)
		if len(plain) > 0 {
			words = plain[0].Words
		}
	}
	return parseclient.Page{
		N:      pageN,
		Text:   md,
		Width:  width,
		Height: height,
		Words:  words,
	}
}

func textBlockWords(b DocBlock, pageW, pageH, fallbackY float64) []parseclient.Word {
	toks := strings.Fields(b.Text)
	if len(toks) == 0 {
		return nil
	}
	x0, y0, boxW, boxH := resolveBlockRect(b.BBox, pageW, pageH, fallbackY, 14.0)
	return distributeWordBoxes(toks, x0, y0, boxW, boxH)
}

func tableBlockWords(b DocBlock, pageW, pageH, fallbackY float64) []parseclient.Word {
	if len(b.Rows) == 0 || b.NumCols <= 0 {
		return nil
	}
	x0, y0, boxW, boxH := resolveBlockRect(b.BBox, pageW, pageH, fallbackY, float64(len(b.Rows))*16.0)
	rowH := boxH / float64(len(b.Rows))
	colW := boxW / float64(b.NumCols)
	var out []parseclient.Word
	for rIdx, row := range b.Rows {
		ry := y0 + float64(rIdx)*rowH
		for _, c := range row {
			toks := strings.Fields(c.Text)
			if len(toks) == 0 {
				continue
			}
			cx := x0 + float64(c.Col)*colW
			cw := colW * float64(max(c.ColSpan, 1))
			out = append(out, distributeWordBoxes(toks, cx, ry, cw, rowH)...)
		}
	}
	return out
}

func resolveBlockRect(bb DocBBox, pageW, pageH, fallbackY, fallbackH float64) (x, y, w, h float64) {
	if bb.HasBBox {
		x = roundCoord(bb.X0 * pageW)
		y = roundCoord(bb.Y0 * pageH)
		w = roundCoord(max(12.0, (bb.X1-bb.X0)*pageW))
		h = roundCoord(max(10.0, (bb.Y1-bb.Y0)*pageH))
		return x, y, w, h
	}
	return 36.0, roundCoord(fallbackY), roundCoord(max(100.0, pageW-72.0)), roundCoord(fallbackH)
}

func distributeWordBoxes(toks []string, x0, y0, boxW, boxH float64) []parseclient.Word {
	totalChars := 0
	for _, t := range toks {
		totalChars += len([]rune(t)) + 1
	}
	if totalChars <= 0 {
		return nil
	}
	out := make([]parseclient.Word, 0, len(toks))
	cursor := x0
	charW := boxW / float64(totalChars)
	for _, t := range toks {
		tw := float64(len([]rune(t))) * charW
		out = append(out, parseclient.Word{
			Text: t,
			X:    roundCoord(cursor),
			Y:    roundCoord(y0),
			W:    roundCoord(max(4.0, tw)),
			H:    roundCoord(boxH),
		})
		cursor += tw + charW
	}
	return out
}

func roundCoord(v float64) float64 {
	return math.Round(v*100) / 100
}
