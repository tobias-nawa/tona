// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package sheet

import (
	"encoding/xml"
	"errors"
	"fmt"
	"io"
	"strconv"
	"strings"

	"github.com/tobias-nawa/tona/parse/internal/doc"
)

// maxRepeat bounds one repeat count of ODS (table:number-columns-repeated). Files use huge counts for empty space
// (1,048,576 rows, 16,384 columns); the bound keeps a hostile count from costing time.
const maxRepeat = 1 << 20

// ParseODS reads an OpenDocument spreadsheet from content.xml.
func ParseODS(data []byte) (*doc.Result, error) {
	a, err := openArchive(data)
	if err != nil {
		return nil, err
	}
	if !a.has("content.xml") {
		return nil, errors.New("not an ODS file: content.xml is missing")
	}
	rc, err := a.open("content.xml")
	if err != nil {
		return nil, err
	}
	defer rc.Close()
	o := &ods{t: newTokens(rc), res: &doc.Result{Kind: "ods"}, budget: &doc.Budget{}}
	err = o.run()
	o.finish()
	if errors.Is(err, doc.ErrBudget) || errors.Is(err, errTooBig) || errors.Is(err, errDepth) {
		o.res.Truncated = true
		o.res.Warnings = append(o.res.Warnings, err.Error())
		err = nil
	}
	if err != nil && len(o.res.Sheets) == 0 {
		return nil, err
	}
	if err != nil {
		o.res.Warnings = append(o.res.Warnings, err.Error())
	}
	return o.res, nil
}

type ods struct {
	t      *tokens
	res    *doc.Result
	budget *doc.Budget
	cur    *builder
	name   string
	pad    int
}

func (o *ods) finish() {
	if o.cur != nil {
		o.res.Sheets = append(o.res.Sheets, doc.Sheet{Name: o.name, Rows: o.cur.rows})
		o.res.Truncated = o.res.Truncated || o.cur.clipped
		o.cur = nil
	}
}

func (o *ods) startTable(v xml.StartElement) (bool, error) {
	o.finish()
	if len(o.res.Sheets) >= maxSheets {
		o.res.Truncated = true
		o.res.Warnings = append(o.res.Warnings, fmt.Sprintf("workbook exceeds %d sheet limit", maxSheets))
		return true, nil
	}
	name, nameClipped := doc.Clip(attr(v, "name"))
	o.res.Truncated = o.res.Truncated || nameClipped
	if err := o.budget.Sheet(name); err != nil {
		return false, err
	}
	o.name = name
	o.cur = &builder{budget: o.budget}
	return false, nil
}

func (o *ods) run() error {
	var row []string
	rowRepeat := 1
	for {
		tok, err := o.t.next()
		if err == io.EOF {
			return nil
		}
		if err != nil {
			return err
		}
		switch v := tok.(type) {
		case xml.StartElement:
			switch v.Name.Local {
			case "table":
				stop, err := o.startTable(v)
				if err != nil || stop {
					return err
				}
			case "table-row":
				row, rowRepeat, o.pad = row[:0], repeat(v, "number-rows-repeated"), 0
			case "table-cell", "covered-table-cell":
				if row, err = o.cell(v, row); err != nil {
					return err
				}
			}
		case xml.EndElement:
			if v.Name.Local == "table-row" && o.cur != nil {
				if err := o.cur.add(row, rowRepeat); err != nil {
					return err
				}
			}
		}
	}
}

func repeat(se xml.StartElement, name string) int {
	n, err := strconv.Atoi(attr(se, name))
	if err != nil || n < 1 {
		return 1
	}
	return min(n, maxRepeat)
}

// cell reads one cell whose start was just consumed and appends it, repeated, to row. Empty cells only count as
// padding (o.pad) until a cell with text follows: the repeat counts of empty space are large and mean nothing.
func (o *ods) cell(se xml.StartElement, row []string) ([]string, error) {
	n := repeat(se, "number-columns-repeated")
	text, err := o.cellText(se)
	if err != nil {
		return row, err
	}
	if text == "" {
		o.pad = min(o.pad+n, maxColumn)
		return row, nil
	}
	for ; o.pad > 0 && len(row) < maxColumn; o.pad-- {
		row = append(row, "")
	}
	o.pad = 0
	for ; n > 0 && len(row) < maxColumn; n-- {
		row = append(row, text)
	}
	return row, nil
}

// cellText returns the value of a cell: the typed office:* attribute when there is one, else its paragraphs.
func (o *ods) cellText(se xml.StartElement) (string, error) {
	typed := ""
	switch attr(se, "value-type") {
	case "float", "percentage", "currency":
		typed = attr(se, "value")
	case "date":
		typed = attr(se, "date-value")
	case "time":
		typed = attr(se, "time-value")
	case "boolean":
		typed = strings.ToUpper(attr(se, "boolean-value"))
	}
	text, err := o.paragraphs()
	if typed != "" {
		return typed, err
	}
	return text, err
}

// paragraphs reads up to the end of the element whose start was just consumed and joins its text:p texts with
// newlines. A nested table inside a cell is read as text and does not start a sheet.
func (o *ods) paragraphs() (string, error) {
	start := o.t.depth
	var sb strings.Builder
	paras := 0
	for o.t.depth >= start {
		tok, err := o.t.next()
		if err != nil {
			return sb.String(), err
		}
		switch v := tok.(type) {
		case xml.StartElement:
			switch v.Name.Local {
			case "p":
				if paras > 0 && sb.Len() < doc.MaxCellBytes*2 {
					sb.WriteByte('\n')
				}
				paras++
			case "s":
				if rem := doc.MaxCellBytes*2 - sb.Len(); rem > 0 {
					sb.WriteString(strings.Repeat(" ", min(repeat(v, "c"), 64, rem)))
				}
			case "tab":
				if sb.Len() < doc.MaxCellBytes*2 {
					sb.WriteByte('\t')
				}
			}
		case xml.CharData:
			if rem := doc.MaxCellBytes*2 - sb.Len(); rem > 0 {
				if len(v) > rem {
					v = v[:rem]
				}
				sb.Write(v)
			}
		}
	}
	return sb.String(), nil
}
