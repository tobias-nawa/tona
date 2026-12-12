// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package documents

import (
	"encoding/xml"
	"errors"
	"fmt"
	"io"
	"strconv"
	"strings"
	"unicode/utf8"

	"github.com/tobias-nawa/tona/app/internal/extract"
)

const maxXLSXCellBytes = 64 << 10

// ParseTabularXLSX reads the first worksheet of an .xlsx workbook using only the Go standard library (#282).
func ParseTabularXLSX(data []byte) ([][]string, error) {
	a, err := extract.OpenSafeZip(data)
	if err != nil {
		return nil, fmt.Errorf("open xlsx zip: %w", err)
	}
	sheetName := findFirstXLSXSheet(a)
	if sheetName == "" {
		return nil, errors.New("xlsx contains no worksheet")
	}
	var shared []string
	if a.Has("xl/sharedstrings.xml") {
		raw, err := a.ReadPart("xl/sharedstrings.xml")
		if err != nil {
			return nil, err
		}
		if shared, err = readXLSXSharedStrings(raw); err != nil {
			return nil, err
		}
	}
	sheetRaw, err := a.ReadPart(sheetName)
	if err != nil {
		return nil, err
	}
	return readXLSXSheet(sheetRaw, shared)
}

func findFirstXLSXSheet(a *extract.SafeArchive) string {
	if a.Has("xl/worksheets/sheet1.xml") {
		return "xl/worksheets/sheet1.xml"
	}
	for _, name := range a.Names() {
		if strings.HasPrefix(name, "xl/worksheets/sheet") && strings.HasSuffix(name, ".xml") {
			return name
		}
	}
	return ""
}

type xlsxSharedStringsParser struct {
	out        []string
	cur        strings.Builder
	totalBytes int
	capped     bool
	inSI       bool
	inT        bool
	inPhonetic bool
}

func readXLSXSharedStrings(raw []byte) ([]string, error) {
	x := extract.NewSafeXML(raw)
	p := &xlsxSharedStringsParser{}
	for {
		tok, err := x.Next()
		if errors.Is(err, io.EOF) {
			return p.out, nil
		}
		if err != nil {
			return nil, fmt.Errorf("parse sharedStrings: %w", err)
		}
		p.step(tok)
		if p.capped || len(p.out) >= maxSharedStringCnt {
			return p.out, nil
		}
	}
}

func (p *xlsxSharedStringsParser) step(tok xml.Token) {
	switch t := tok.(type) {
	case xml.StartElement:
		p.start(t.Name.Local)
	case xml.CharData:
		if p.inSI && p.inT {
			writeCapped(&p.cur, t, maxXLSXCellBytes)
		}
	case xml.EndElement:
		p.end(t.Name.Local)
	}
}

func (p *xlsxSharedStringsParser) start(local string) {
	switch local {
	case "si":
		p.inSI = true
		p.cur.Reset()
	case "rPh":
		p.inPhonetic = true
	case "t":
		if p.inSI && !p.inPhonetic {
			p.inT = true
		}
	}
}

func (p *xlsxSharedStringsParser) end(local string) {
	switch local {
	case "t":
		p.inT = false
	case "rPh":
		p.inPhonetic = false
	case "si":
		if p.inSI {
			p.inSI = false
			s := p.cur.String()
			if p.totalBytes+len(s) > maxTabularTextBytes {
				p.capped = true
				return
			}
			p.totalBytes += len(s)
			p.out = append(p.out, s)
		}
	}
}

type xlsxCell struct {
	Type   string
	Value  string
	Inline string
}

type xlsxSheetParser struct {
	shared     []string
	rows       [][]string
	row        []string
	totalBytes int
	capped     bool
	nextCol    int
	curCol     int
	cur        xlsxCell
	valBuf     strings.Builder
	inlineBuf  strings.Builder
	inRow      bool
	inCell     bool
	inVal      bool
	inInline   bool
	inInlineT  bool
}

func readXLSXSheet(raw []byte, shared []string) ([][]string, error) {
	x := extract.NewSafeXML(raw)
	p := &xlsxSheetParser{shared: shared}
	for {
		tok, err := x.Next()
		if errors.Is(err, io.EOF) {
			return p.rows, nil
		}
		if err != nil {
			return nil, fmt.Errorf("parse worksheet: %w", err)
		}
		p.step(tok)
		if p.capped || len(p.rows) >= maxTabularRows {
			return p.rows, nil
		}
	}
}

func (p *xlsxSheetParser) step(tok xml.Token) {
	switch v := tok.(type) {
	case xml.StartElement:
		p.start(v)
	case xml.CharData:
		p.charData(v)
	case xml.EndElement:
		p.end(v)
	}
}

func (p *xlsxSheetParser) start(se xml.StartElement) {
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

func (p *xlsxSheetParser) startCell(se xml.StartElement) {
	col := xlsxColIndex(extract.XMLAttr(se, "r"))
	if col < 0 {
		col = p.nextCol
	}
	if col >= maxTabularCols {
		p.nextCol = maxTabularCols
		p.resetCell()
		return
	}
	p.nextCol = col + 1
	p.curCol = col
	p.inCell = true
	p.inVal, p.inInline, p.inInlineT = false, false, false
	p.cur = xlsxCell{Type: extract.XMLAttr(se, "t")}
	p.valBuf.Reset()
	p.inlineBuf.Reset()
}

func (p *xlsxSheetParser) resetCell() {
	p.inCell, p.inVal, p.inInline, p.inInlineT = false, false, false, false
}

func (p *xlsxSheetParser) charData(cd xml.CharData) {
	if p.inVal {
		writeCapped(&p.valBuf, cd, maxXLSXCellBytes)
	} else if p.inInlineT {
		writeCapped(&p.inlineBuf, cd, maxXLSXCellBytes)
	}
}

func (p *xlsxSheetParser) end(ee xml.EndElement) {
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
			p.row[p.curCol] = resolveXLSXCell(p.cur, p.shared)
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

func (p *xlsxSheetParser) commitRow() {
	if rowIsEmpty(p.row) {
		return
	}
	rowBytes := tabularRowBytes(p.row)
	if p.totalBytes+rowBytes > maxTabularTextBytes {
		p.capped = true
		return
	}
	cp := make([]string, len(p.row))
	copy(cp, p.row)
	p.rows = append(p.rows, cp)
	p.totalBytes += rowBytes
}

func tabularRowBytes(row []string) int {
	total := 0
	for _, c := range row {
		total += len(c)
	}
	return total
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

func resolveXLSXCell(c xlsxCell, shared []string) string {
	switch c.Type {
	case "s":
		idx, err := strconv.Atoi(strings.TrimSpace(c.Value))
		if err == nil && idx >= 0 && idx < len(shared) {
			return shared[idx]
		}
		return ""
	case "inlineStr":
		return c.Inline
	default:
		return strings.TrimSpace(c.Value)
	}
}

func xlsxColIndex(ref string) int {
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
		if col > maxTabularCols {
			return maxTabularCols
		}
	}
	if !found {
		return -1
	}
	return col - 1
}
