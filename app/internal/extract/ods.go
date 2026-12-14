// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package extract

import (
	"encoding/xml"
	"errors"
	"fmt"
	"io"
	"strings"
	"unicode/utf8"
)

const (
	maxODSCols       = 256
	maxODSRows       = 50000
	maxODSSheets     = 64
	maxODSTotalCells = 200_000
	maxODSTotalBytes = 4 << 20
	maxODSCellBytes  = 8192
)

// ExtractODSSheets parses all worksheets of a LibreOffice Calc .ods file using pure Go stdlib.
func ExtractODSSheets(data []byte) ([]SheetData, error) {
	raw, err := openODFContent(data)
	if err != nil {
		return nil, err
	}
	o := &odsReader{x: newSafeXML(raw)}
	if err := o.run(); err != nil {
		return nil, err
	}
	o.finishTable()
	if len(o.sheets) == 0 {
		return nil, errors.New("ods contains no readable sheets")
	}
	return o.sheets, nil
}

func extractODSResult(data []byte) (*Result, error) {
	sheets, err := ExtractODSSheets(data)
	if err != nil {
		return nil, err
	}
	var sb strings.Builder
	for _, sh := range sheets {
		if sb.Len() >= maxExtractedText {
			break
		}
		if len(sh.Rows) == 0 {
			continue
		}
		fmt.Fprintf(&sb, "## Sheet %s\n\n", sh.Name)
		for i, row := range sh.Rows {
			if sb.Len() >= maxExtractedText {
				break
			}
			sb.WriteString(formatPipeRow(row) + "\n")
			if i == 0 {
				sb.WriteString("|" + strings.Repeat(" --- |", len(row)) + "\n")
			}
		}
		sb.WriteByte('\n')
	}
	return &Result{
		Category: CategoryOffice,
		Mime:     MimeOf(".ods"),
		Pages:    []Page{{N: 1, Text: clipText(strings.TrimSpace(sb.String()), maxExtractedText)}},
	}, nil
}

type odsReader struct {
	x          *safeXML
	sheets     []SheetData
	cur        *SheetData
	row        []string
	rowRep     int
	pad        int
	totalCells int
	totalBytes int
	capped     bool
}

func (o *odsReader) finishTable() {
	if o.cur != nil {
		o.sheets = append(o.sheets, *o.cur)
		o.cur = nil
	}
}

func (o *odsReader) run() error {
	o.rowRep = 1
	for !o.capped {
		tok, err := o.x.next()
		if errors.Is(err, io.EOF) {
			return nil
		}
		if err != nil {
			return fmt.Errorf("parse ods xml: %w", err)
		}
		if se, ok := tok.(xml.StartElement); ok {
			if err := o.start(se); err != nil {
				return err
			}
		} else if ee, ok := tok.(xml.EndElement); ok && ee.Name.Local == "table-row" && o.cur != nil {
			o.appendRow(o.row, o.rowRep)
			o.row = o.row[:0]
			o.rowRep = 1
			o.pad = 0
		}
	}
	return nil
}

func (o *odsReader) start(se xml.StartElement) error {
	switch se.Name.Local {
	case "table":
		o.finishTable()
		if len(o.sheets) >= maxODSSheets {
			return nil
		}
		name := xmlAttr(se, "name")
		if name == "" {
			name = fmt.Sprintf("Sheet%d", len(o.sheets)+1)
		}
		o.cur = &SheetData{Name: name}
	case "table-row":
		o.row = o.row[:0]
		o.rowRep = odfRepeat(se, "number-rows-repeated")
		o.pad = 0
	case "table-cell", "covered-table-cell":
		if o.cur == nil {
			return nil
		}
		nextRow, err := o.readCell(se, o.row)
		if err != nil {
			return err
		}
		o.row = nextRow
	}
	return nil
}

func (o *odsReader) appendRow(row []string, rep int) {
	if odsRowEmpty(row) || o.capped {
		return
	}
	rowBytes := 0
	for _, c := range row {
		rowBytes += len(c)
	}
	rowCells := len(row)
	for rep > 0 && len(o.cur.Rows) < maxODSRows {
		if o.totalCells+rowCells > maxODSTotalCells || o.totalBytes+rowBytes > maxODSTotalBytes {
			o.capped = true
			return
		}
		cp := make([]string, len(row))
		copy(cp, row)
		o.cur.Rows = append(o.cur.Rows, cp)
		o.totalCells += rowCells
		o.totalBytes += rowBytes
		rep--
	}
}

func (o *odsReader) readCell(se xml.StartElement, row []string) ([]string, error) {
	n := odfRepeat(se, "number-columns-repeated")
	typed := odsTypedValue(se)
	text, err := o.readCellParas()
	if err != nil {
		return row, err
	}
	if typed != "" {
		text = clipText(typed, maxODSCellBytes)
	}
	if text == "" {
		o.pad = min(o.pad+n, maxODSCols)
		return row, nil
	}
	for ; o.pad > 0 && len(row) < maxODSCols; o.pad-- {
		row = append(row, "")
	}
	o.pad = 0
	for ; n > 0 && len(row) < maxODSCols; n-- {
		row = append(row, text)
	}
	return row, nil
}

func odsTypedValue(se xml.StartElement) string {
	switch xmlAttr(se, "value-type") {
	case "float", "percentage", "currency":
		return xmlAttr(se, "value")
	case "date":
		return xmlAttr(se, "date-value")
	case "time":
		return xmlAttr(se, "time-value")
	case "boolean":
		return strings.ToUpper(xmlAttr(se, "boolean-value"))
	default:
		return ""
	}
}

func (o *odsReader) readCellParas() (string, error) {
	start := o.x.depth
	var sb strings.Builder
	paras := 0
	for o.x.depth >= start {
		tok, err := o.x.next()
		if err != nil {
			return sb.String(), err
		}
		if se, ok := tok.(xml.StartElement); ok {
			rem := maxODSCellBytes - sb.Len()
			switch se.Name.Local {
			case "p":
				if paras > 0 && rem > 0 {
					sb.WriteByte('\n')
				}
				paras++
			case "s":
				if rem > 0 {
					sb.WriteString(strings.Repeat(" ", min(odfRepeat(se, "c"), 64, rem)))
				}
			case "tab":
				if rem > 0 {
					sb.WriteByte('\t')
				}
			}
		} else if cd, ok := tok.(xml.CharData); ok {
			writeCappedUTF8(&sb, cd, maxODSCellBytes)
		}
	}
	return strings.TrimSpace(sb.String()), nil
}

func writeCappedUTF8(sb *strings.Builder, data []byte, limit int) {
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

func odsRowEmpty(row []string) bool {
	for _, c := range row {
		if strings.TrimSpace(c) != "" {
			return false
		}
	}
	return true
}
