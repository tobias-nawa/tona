// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package documents

import (
	"math"
	"strings"

	"github.com/tobias-nawa/tona/app/internal/parseclient"
)

// DocBBox holds normalized [0, 1] page bounding-box coordinates of a block.
type DocBBox struct {
	X0, Y0, X1, Y1 float64
	HasBBox        bool
}

// DocTableCell is one resolved cell of a table.
type DocTableCell struct {
	Text        string
	Row, Col    int
	RowSpan     int
	ColSpan     int
	IsColHeader bool
	IsRowHeader bool
	IsSection   bool
}

// DocBlock is one structured layout element of a read page: a heading, a paragraph, a list item, a table, a formula,
// a code block, or the page furniture (page_header, page_footer).
type DocBlock struct {
	Kind    string
	Text    string
	Level   int
	BBox    DocBBox
	Rows    [][]DocTableCell
	NumCols int
	// src is the block type the reader gave; the join of tables across pages looks at it.
	src string
}

// DocPage is the structure of one page read by the document reader, in reading order.
type DocPage struct {
	Blocks []DocBlock
	// PageNumber is the printed number of the page when the reader found one; it stays out of the text.
	PageNumber string
}

// Markdown renders the page as clean Markdown with pipe tables.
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
	case "formula":
		return "$$\n" + b.Text + "\n$$"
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

// ToParsePage converts a read page into a parseclient.Page with positioned Word boxes derived from the normalized
// bounding boxes of its blocks so downstream field grounding works.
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
