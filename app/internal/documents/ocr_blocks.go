// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package documents

import (
	"strings"

	"github.com/tobias-nawa/tona/app/internal/engine"
)

// DocPageFromOCR builds the structure of a page from the blocks of POST /v1/ocr. The server gives the blocks in reading
// order and the order is kept. Titles become level 1 headings, section titles level 2, tables get their cells from the
// HTML of the block, a block marked as the continuation of the previous one joins it, the printed page number is kept
// apart from the text, and blocks the reader did not transcribe (images, charts) are left out.
func DocPageFromOCR(res *engine.OCRResult) DocPage {
	var page DocPage
	if res == nil {
		return page
	}
	for _, b := range res.Blocks {
		text := strings.TrimSpace(b.Content)
		if text == "" {
			continue
		}
		if b.Type == "page_number" {
			if page.PageNumber == "" {
				page.PageNumber = cleanInlineText(text)
			}
			continue
		}
		blk, ok := docBlockFromOCR(b, text)
		if !ok {
			continue
		}
		if n := len(page.Blocks); n > 0 && b.MergePrev && joinsPrevious(page.Blocks[n-1], blk) {
			prev := &page.Blocks[n-1]
			prev.Text += " " + blk.Text
			prev.BBox = unionBBox(prev.BBox, blk.BBox)
			continue
		}
		page.Blocks = append(page.Blocks, blk)
	}
	return page
}

func docBlockFromOCR(b engine.OCRBlock, text string) (DocBlock, bool) {
	blk := DocBlock{src: b.Type, BBox: DocBBox{X0: b.BBox[0], Y0: b.BBox[1], X1: b.BBox[2], Y1: b.BBox[3], HasBBox: true}}
	switch b.Type {
	case "title", "doc_title":
		blk.Kind, blk.Level = "heading", 1
	case "paragraph_title":
		blk.Kind, blk.Level = "heading", 2
	case "table":
		blk.Kind = "table"
		blk.Rows, blk.NumCols = parseHTMLTable(text)
		return blk, len(blk.Rows) > 0
	case "equation":
		blk.Kind = "formula"
	case "code", "algorithm":
		blk.Kind = "code"
		blk.Text = text
		return blk, true
	case "header":
		blk.Kind = "page_header"
	case "footer":
		blk.Kind = "page_footer"
	case "list":
		blk.Kind = "list_item"
	default:
		blk.Kind = "text"
	}
	blk.Text = cleanInlineText(text)
	return blk, blk.Text != ""
}

// joinsPrevious reports whether a block marked merge_prev continues the previous one: only running text does.
func joinsPrevious(prev, next DocBlock) bool {
	return prev.Kind == "text" && next.Kind == "text"
}

func unionBBox(a, b DocBBox) DocBBox {
	if !a.HasBBox || !b.HasBBox {
		return a
	}
	return DocBBox{X0: min(a.X0, b.X0), Y0: min(a.Y0, b.Y0), X1: max(a.X1, b.X1), Y1: max(a.Y1, b.Y1), HasBBox: true}
}
