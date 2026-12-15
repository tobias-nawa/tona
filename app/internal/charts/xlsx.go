// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package charts

import (
	"encoding/xml"
	"errors"
	"fmt"
	"io"
	"math"
	"strconv"
	"strings"
	"time"
	"unicode/utf8"

	"github.com/tobias-nawa/tona/app/internal/extract"
)

const maxXLSXCellBytes = 64 << 10

func parseXLSX(data []byte, budget *workbookBudget) ([]Sheet, error) {
	a, err := extract.OpenSafeZip(data)
	if err != nil {
		return nil, fmt.Errorf("open xlsx: %w", err)
	}
	shared, err := readOptionalSharedStrings(a)
	if err != nil {
		return nil, err
	}
	dateXf, err := readOptionalDateStyles(a)
	if err != nil {
		return nil, err
	}
	refs, date1904, err := readWorkbookMeta(a)
	if err != nil {
		return nil, err
	}
	if len(refs) == 0 {
		return readFallbackSheets(a, shared, dateXf, date1904, budget)
	}
	return readWorkbookSheets(a, refs, xlsxReadCtx{shared: shared, dateXf: dateXf, date1904: date1904, budget: budget})
}

type xlsxReadCtx struct {
	shared   []string
	dateXf   []bool
	date1904 bool
	budget   *workbookBudget
}

func readWorkbookSheets(a *extract.SafeArchive, refs []xlsxSheetMeta, ctx xlsxReadCtx) ([]Sheet, error) {
	out := make([]Sheet, 0, min(len(refs), maxSheets))
	seenTarget := make(map[string]bool, min(len(refs), maxSheets))
	for _, ref := range refs {
		if len(out) >= maxSheets || ctx.budget.exhausted() {
			break
		}
		targetKey := strings.ToLower(ref.RID)
		if seenTarget[targetKey] || !a.Has(ref.RID) {
			continue
		}
		seenTarget[targetKey] = true
		sh, ok, err := readOneSheet(a, ref, ctx, len(out) > 0)
		if err != nil {
			return nil, err
		}
		if !ok {
			break
		}
		out = append(out, sh)
	}
	if len(out) == 0 {
		return nil, errors.New("xlsx contains no readable worksheet")
	}
	return out, nil
}

func readOneSheet(a *extract.SafeArchive, ref xlsxSheetMeta, ctx xlsxReadCtx, hasSheets bool) (Sheet, bool, error) {
	raw, err := a.ReadPart(ref.RID)
	if err != nil {
		return Sheet{}, false, fmt.Errorf("sheet %q: %w", ref.Name, err)
	}
	rows, capped, err := readWorksheet(raw, ctx)
	if err != nil {
		return Sheet{}, false, fmt.Errorf("sheet %q: %w", ref.Name, err)
	}
	if hasSheets && capped && len(rows) == 0 {
		return Sheet{}, false, nil
	}
	sh := sheetFromRows(ref.Name, rows, ctx.budget)
	if hasSheets && len(rows) > 0 && len(sh.Headers) == 0 {
		return Sheet{}, false, nil
	}
	return sh, true, nil
}

func readFallbackSheets(a *extract.SafeArchive, shared []string, dateXf []bool, date1904 bool, budget *workbookBudget) ([]Sheet, error) {
	name := ""
	if a.Has("xl/worksheets/sheet1.xml") {
		name = "xl/worksheets/sheet1.xml"
	} else {
		for _, cand := range a.Names() {
			if strings.HasPrefix(cand, "xl/worksheets/sheet") && strings.HasSuffix(cand, ".xml") {
				name = cand
				break
			}
		}
	}
	if name == "" {
		return nil, errors.New("xlsx contains no worksheet")
	}
	raw, err := a.ReadPart(name)
	if err != nil {
		return nil, err
	}
	ctx := xlsxReadCtx{shared: shared, dateXf: dateXf, date1904: date1904, budget: budget}
	rows, _, err := readWorksheet(raw, ctx)
	if err != nil {
		return nil, err
	}
	return []Sheet{sheetFromRows("Sheet1", rows, budget)}, nil
}

type xmlCell struct {
	Type   string
	Style  string
	Value  string
	Inline string
}

type worksheetParser struct {
	shared    []string
	dateXf    []bool
	date1904  bool
	remCells  int
	remBytes  int
	maxWidth  int
	usedBytes int
	capped    bool
	rows      [][]string
	row       []string
	nextCol   int
	curCol    int
	cur       xmlCell
	valBuf    strings.Builder
	inlineBuf strings.Builder
	inRow     bool
	inCell    bool
	inVal     bool
	inInline  bool
	inInlineT bool
}

func readWorksheet(raw []byte, ctx xlsxReadCtx) ([][]string, bool, error) {
	remCells, remBytes := ctx.budget.remaining()
	if remCells <= 0 || remBytes <= 0 {
		return nil, true, nil
	}
	x := extract.NewSafeXML(raw)
	p := &worksheetParser{
		shared:   ctx.shared,
		dateXf:   ctx.dateXf,
		date1904: ctx.date1904,
		remCells: remCells,
		remBytes: remBytes,
	}
	for {
		tok, err := x.Next()
		if errors.Is(err, io.EOF) {
			return p.rows, p.capped, nil
		}
		if err != nil {
			return nil, false, fmt.Errorf("worksheet xml: %w", err)
		}
		p.step(tok)
		if p.capped || len(p.rows) >= maxRows {
			return p.rows, p.capped, nil
		}
	}
}

func (p *worksheetParser) step(tok xml.Token) {
	switch v := tok.(type) {
	case xml.StartElement:
		p.start(v)
	case xml.CharData:
		p.charData(v)
	case xml.EndElement:
		p.end(v)
	}
}

func (p *worksheetParser) start(se xml.StartElement) {
	switch se.Name.Local {
	case "row":
		p.inRow = true
		clear(p.row)
		p.row = p.row[:0]
		p.nextCol = 0
		p.resetCell()
	case "c":
		if p.inRow {
			p.startCell(se)
		}
	case "v":
		if p.inCell {
			p.inVal = true
		}
	case "is":
		if p.inCell {
			p.inInline = true
		}
	case "t":
		if p.inInline {
			p.inInlineT = true
		}
	}
}

func (p *worksheetParser) startCell(se xml.StartElement) {
	col := colIndex(extract.XMLAttr(se, "r"))
	if col < 0 {
		col = p.nextCol
	}
	if col >= maxCols {
		p.nextCol = maxCols
		p.resetCell()
		return
	}
	p.nextCol = col + 1
	p.curCol = col
	p.inCell = true
	p.inVal, p.inInline, p.inInlineT = false, false, false
	p.cur = xmlCell{
		Type:  extract.XMLAttr(se, "t"),
		Style: extract.XMLAttr(se, "s"),
	}
	p.valBuf.Reset()
	p.inlineBuf.Reset()
}

func (p *worksheetParser) resetCell() {
	p.inCell, p.inVal, p.inInline, p.inInlineT = false, false, false, false
}

func (p *worksheetParser) charData(cd xml.CharData) {
	if p.inVal {
		writeCapped(&p.valBuf, cd, maxXLSXCellBytes)
	} else if p.inInlineT {
		writeCapped(&p.inlineBuf, cd, maxXLSXCellBytes)
	}
}

func (p *worksheetParser) end(ee xml.EndElement) {
	switch ee.Name.Local {
	case "t":
		p.inInlineT = false
	case "is":
		p.inInline = false
		p.inInlineT = false
	case "v":
		p.inVal = false
	case "c":
		if p.inCell {
			p.cur.Value = p.valBuf.String()
			p.cur.Inline = p.inlineBuf.String()
			for len(p.row) <= p.curCol {
				p.row = append(p.row, "")
			}
			p.row[p.curCol] = resolveCell(p.cur, p.shared, p.dateXf, p.date1904)
			p.resetCell()
		}
	case "row":
		if p.inRow {
			p.commitRow()
			clear(p.row)
			p.row = p.row[:0]
			p.nextCol = 0
			p.resetCell()
			p.inRow = false
		}
	}
}

func (p *worksheetParser) commitRow() {
	if emptyRow(p.row) {
		return
	}
	nextWidth := max(p.maxWidth, len(p.row))
	rowBytes := rowStringBytes(p.row)
	if (len(p.rows)+1)*nextWidth > p.remCells || p.usedBytes+rowBytes > p.remBytes {
		p.capped = true
		return
	}
	cp := make([]string, len(p.row))
	copy(cp, p.row)
	p.rows = append(p.rows, cp)
	p.maxWidth = nextWidth
	p.usedBytes += rowBytes
}

func writeCapped(sb *strings.Builder, data []byte, limit int) {
	rem := limit - sb.Len()
	if rem <= 0 {
		return
	}
	if len(data) > rem {
		cut := rem
		for cut > 0 && !utf8.RuneStart(data[cut]) {
			cut--
		}
		if cut == 0 {
			return
		}
		data = data[:cut]
	}
	sb.Write(data)
}

func resolveCell(c xmlCell, shared []string, dateXf []bool, date1904 bool) string {
	switch c.Type {
	case "s":
		if idx, err := strconv.Atoi(strings.TrimSpace(c.Value)); err == nil && idx >= 0 && idx < len(shared) {
			return shared[idx]
		}
		return ""
	case "inlineStr":
		return trimCell(c.Inline)
	case "b":
		if strings.TrimSpace(c.Value) == "1" {
			return "TRUE"
		}
		return "FALSE"
	case "", "n":
		if idx, err := strconv.Atoi(c.Style); err == nil && idx >= 0 && idx < len(dateXf) && dateXf[idx] {
			return excelDate(c.Value, date1904)
		}
	}
	return trimCell(c.Value)
}

func excelDate(v string, date1904 bool) string {
	f, err := strconv.ParseFloat(strings.TrimSpace(v), 64)
	if err != nil || math.IsNaN(f) || math.IsInf(f, 0) || f < 0 || f > 2958465 {
		return strings.TrimSpace(v)
	}
	epoch := time.Date(1899, 12, 30, 0, 0, 0, 0, time.UTC)
	if date1904 {
		epoch = time.Date(1904, 1, 1, 0, 0, 0, 0, time.UTC)
	}
	return epoch.AddDate(0, 0, int(f)).Format("2006-01-02")
}

func colIndex(ref string) int {
	col := 0
	found := false
	for _, r := range ref {
		if r >= 'A' && r <= 'Z' {
			col = col*26 + int(r-'A'+1)
			found = true
		} else if r >= 'a' && r <= 'z' {
			col = col*26 + int(r-'a'+1)
			found = true
		} else {
			break
		}
		if col > maxCols {
			return maxCols
		}
	}
	if !found {
		return -1
	}
	return col - 1
}
