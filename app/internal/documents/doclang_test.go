// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package documents

import (
	"math"
	"strings"
	"testing"
)

func TestParseDocLangBlocksAndBBoxes(t *testing.T) {
	raw := `<doclang>
<heading level="1"><location value="50"/><location value="30"/><location value="460"/><location value="70"/>Invoice Summary</heading>
<text><loc_50><loc_90><loc_450><loc_120>Sender: Nordwind GmbH &amp; Co.<br/>Date: 2026-03-15</text>
<list_text><location value="50"/><location value="140"/><location value="400"/><location value="165"/><checkbox selected="true"/>Paid by bank transfer</list_text>
</doclang>`

	page := ParseDocLang(raw)
	if len(page.Warnings) != 0 || len(page.Blocks) != 3 {
		t.Fatalf("unexpected warnings=%v blocks=%d", page.Warnings, len(page.Blocks))
	}
	assertDocLangBlocks(t, page.Blocks)
	assertDocLangMarkdownAndWords(t, page)
}

func assertDocLangBlocks(t *testing.T, blocks []DocBlock) {
	t.Helper()
	if blocks[0].Kind != "heading" || blocks[0].Level != 1 || blocks[0].Text != "Invoice Summary" {
		t.Fatalf("unexpected heading block: %+v", blocks[0])
	}
	if !blocks[0].BBox.HasBBox || math.Abs(blocks[0].BBox.X0-50.0/512.0) > 1e-6 {
		t.Fatalf("unexpected heading bbox: %+v", blocks[0].BBox)
	}
	if !blocks[1].BBox.HasBBox || !strings.Contains(blocks[1].Text, "Nordwind GmbH & Co.\nDate: 2026-03-15") {
		t.Fatalf("unexpected text block: %+v", blocks[1])
	}
	if blocks[2].Kind != "list_item" || blocks[2].Text != "[x] Paid by bank transfer" {
		t.Fatalf("unexpected list block: %+v", blocks[2])
	}
}

func assertDocLangMarkdownAndWords(t *testing.T, page DocPage) {
	t.Helper()
	md := page.Markdown()
	if !strings.Contains(md, "# Invoice Summary") || !strings.Contains(md, "- [x] Paid by bank transfer") {
		t.Fatalf("unexpected markdown:\n%s", md)
	}
	parsed := page.ToParsePage(1, 595, 842)
	if len(parsed.Words) < 8 {
		t.Fatalf("expected positioned words from DocLang bboxes, got %d", len(parsed.Words))
	}
	if parsed.Words[0].X < 50 || parsed.Words[0].W <= 0 || parsed.Words[0].H <= 0 {
		t.Fatalf("invalid first word box: %+v", parsed.Words[0])
	}
}

func TestParseDocLangOTSLTableAndSpans(t *testing.T) {
	raw := `<doclang>
<table><location value="40"/><location value="200"/><location value="480"/><location value="360"/>
<ched>Item<ched>Qty<ched>Amount<nl>
<fcel>Base Fee<fcel>1<fcel>28,50 EUR<nl>
<fcel>Usage<ecel><fcel>120,00 EUR<nl>
<fcel>Total<lcel><fcel>148,50 EUR<nl>
</table>
</doclang>`

	page := ParseDocLang(raw)
	if len(page.Blocks) != 1 || page.Blocks[0].Kind != "table" {
		t.Fatalf("expected 1 table block, got %+v", page.Blocks)
	}
	tbl := page.Blocks[0]
	if tbl.NumCols != 3 || len(tbl.Rows) != 4 {
		t.Fatalf("unexpected table dims: rows=%d cols=%d", len(tbl.Rows), tbl.NumCols)
	}
	if !tbl.Rows[0][0].IsColHeader || tbl.Rows[3][0].ColSpan != 2 {
		t.Fatalf("expected header flag and colspan=2 on merged Total cell: %+v", tbl.Rows)
	}
	md := page.Markdown()
	if !strings.Contains(md, "| Item | Qty | Amount |") || !strings.Contains(md, "| Usage |  | 120,00 EUR |") {
		t.Fatalf("unexpected markdown table:\n%s", md)
	}
	parsed := page.ToParsePage(1, 595, 842)
	foundAmount := false
	for _, w := range parsed.Words {
		if w.Text == "120,00" && w.Y > 300 && w.W > 0 {
			foundAmount = true
			break
		}
	}
	if !foundAmount {
		t.Fatalf("expected positioned word box for table cell 120,00: %+v", parsed.Words)
	}
}

func TestParseDocLangTruncationAndPlainFallback(t *testing.T) {
	trunc := `<doclang><heading level="2">Partial Header</heading><text>Cut off mid sentence`
	page := ParseDocLang(trunc)
	if len(page.Blocks) != 2 || len(page.Warnings) == 0 {
		t.Fatalf("expected truncated recovery with warnings: blocks=%d warnings=%v", len(page.Blocks), page.Warnings)
	}
	plain := ParseDocLang("Plain OCR fallback line without XML tags")
	if len(plain.Blocks) != 1 || plain.Blocks[0].Text != "Plain OCR fallback line without XML tags" {
		t.Fatalf("plain fallback failed: %+v", plain.Blocks)
	}
}

func TestParseDocLangCaseExpansionAttrs(t *testing.T) {
	if got := parseIntAttr("İİ value=", "value", -1); got != -1 {
		t.Fatalf("parseIntAttr(İİ value=) = %d, want -1", got)
	}
	if got := parseIntAttr("ȺȺ value=", "value", -1); got != -1 {
		t.Fatalf("parseIntAttr(ȺȺ value=) = %d, want -1", got)
	}
	if got := parseIntAttr(`ȺȺ value="100"`, "value", -1); got != 100 {
		t.Fatalf("parseIntAttr(ȺȺ value=100) = %d, want 100", got)
	}

	pageI := ParseDocLang(`<heading İİ level="2">Title</heading><text><location İİ value="100"/>x</text>`)
	if len(pageI.Blocks) != 2 || pageI.Blocks[0].Kind != "heading" || pageI.Blocks[0].Level != 2 || pageI.Blocks[0].Text != "Title" {
		t.Fatalf("unexpected blocks for İİ attrs: %+v", pageI.Blocks)
	}
	if pageI.Blocks[1].Kind != "text" || pageI.Blocks[1].Text != "x" {
		t.Fatalf("unexpected text block for İİ attrs: %+v", pageI.Blocks[1])
	}

	pageA := ParseDocLang(`<heading ȺȺ level="2">Title</heading><text><location ȺȺ value="100"/><location ȺȺ value="200"/><location ȺȺ value="300"/><location ȺȺ value="400"/>x</text>`)
	if len(pageA.Blocks) != 2 || pageA.Blocks[0].Level != 2 || !pageA.Blocks[1].BBox.HasBBox || math.Abs(pageA.Blocks[1].BBox.X0-100.0/512.0) > 1e-6 {
		t.Fatalf("unexpected blocks for ȺȺ attrs: %+v", pageA.Blocks)
	}
}
