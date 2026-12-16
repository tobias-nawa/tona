// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Package sheet reads spreadsheets (XLSX, ODS, CSV) into rows of text. The readers stream, count what they produce
// against a doc.Budget and never touch the file system.
package sheet

import (
	"encoding/xml"
	"errors"
	"fmt"
	"io"
	"math"
	"strconv"
	"strings"
	"time"

	"github.com/tobias-nawa/tona/parse/internal/doc"
)

const (
	maxColumn        = 16384 // XFD, the last column of XLSX
	maxSheets        = 1000
	maxSheetWarnings = 64
)

// ParseXLSX reads an XLSX (or XLSM) workbook. Formula cells give their stored result. A limit that is hit ends the
// read; what was read stays in the result, which is then marked truncated.
func ParseXLSX(data []byte) (*doc.Result, error) {
	a, err := openArchive(data)
	if err != nil {
		return nil, err
	}
	if !a.has("xl/workbook.xml") {
		return nil, errors.New("not an XLSX workbook: xl/workbook.xml is missing")
	}
	x := &xlsx{a: a, res: &doc.Result{Kind: "xlsx"}, budget: &doc.Budget{}}
	if err := x.load(); err != nil {
		return nil, err
	}
	return x.res, x.sheets()
}

type xlsx struct {
	a              *archive
	res            *doc.Result
	budget         *doc.Budget
	wb             *workbook
	rels           map[string]string
	shared         []sharedString
	dateXf         []bool
	date1904       bool
	warningsCapped bool
}

// load reads the workbook, its relationships, the shared strings and the styles. Only the workbook is required.
func (x *xlsx) load() error {
	var err error
	if x.wb, err = readPart(x.a, "xl/workbook.xml", parseWorkbook); err != nil {
		return err
	}
	x.date1904 = x.wb.date1904
	if x.rels, err = readPart(x.a, "xl/_rels/workbook.xml.rels", parseRels); err != nil {
		return err
	}
	x.shared, err = optionalPart(x.a, "xl/sharedstrings.xml", parseSharedStrings, x.res)
	if err != nil {
		return err
	}
	x.dateXf, err = optionalPart(x.a, "xl/styles.xml", parseStyles, x.res)
	return err
}

func readPart[T any](a *archive, name string, parse func(io.Reader) (T, error)) (T, error) {
	var zero T
	rc, err := a.open(name)
	if err != nil {
		return zero, err
	}
	defer rc.Close()
	v, err := parse(rc)
	if err != nil {
		return zero, fmt.Errorf("%s: %w", name, err)
	}
	return v, nil
}

// optionalPart is readPart for a part the format allows to be absent; a damaged one is a warning, not a failure.
func optionalPart[T any](a *archive, name string, parse func(io.Reader) (T, error), res *doc.Result) (T, error) {
	var zero T
	if !a.has(name) {
		return zero, nil
	}
	v, err := readPart(a, name, parse)
	if err != nil {
		if errors.Is(err, errBomb) {
			return zero, err
		}
		res.Warnings = append(res.Warnings, err.Error())
		return zero, nil
	}
	return v, nil
}

const maxSheetWarningBytes = 256

func (x *xlsx) addWarning(msg string) {
	if clipped, cut := clipUTF8Bytes(msg, maxSheetWarningBytes); cut {
		msg = clipped
		x.res.Truncated = true
	}
	if len(x.res.Warnings) < maxSheetWarnings {
		x.res.Warnings = append(x.res.Warnings, msg)
		return
	}
	if !x.warningsCapped {
		x.warningsCapped = true
		x.res.Truncated = true
		x.res.Warnings = append(x.res.Warnings, fmt.Sprintf("additional sheet warnings omitted (limit %d)", maxSheetWarnings))
	}
}

// sheets reads every worksheet in workbook order up to maxSheets, rejecting duplicate targets.
func (x *xlsx) sheets() error {
	if x.wb.nameClipped {
		x.res.Truncated = true
	}
	if x.wb.truncated {
		x.res.Truncated = true
		x.addWarning(fmt.Sprintf("workbook exceeds %d sheet reference limit", maxWorkbookSheetRefs))
	}
	seenTarget := make(map[string]bool, min(len(x.wb.sheets), maxSheets))
	readCount := 0
	for _, ref := range x.wb.sheets {
		if readCount >= maxSheets {
			x.res.Truncated = true
			x.addWarning(fmt.Sprintf("workbook exceeds %d sheet limit", maxSheets))
			return nil
		}
		target, ok := x.rels[ref.rid]
		if !ok {
			x.addWarning("sheet " + ref.name + ": no part")
			continue
		}
		part := resolve("xl/workbook.xml", target)
		partKey := strings.ToLower(part)
		if seenTarget[partKey] {
			x.addWarning("sheet " + ref.name + ": duplicate target")
			continue
		}
		seenTarget[partKey] = true
		readCount++
		name, nameClipped := doc.Clip(ref.name)
		x.res.Truncated = x.res.Truncated || nameClipped
		if err := x.budget.Sheet(name); err != nil {
			x.res.Truncated = true
			x.addWarning("sheet " + name + ": " + err.Error())
			return nil
		}
		b := &builder{budget: x.budget}
		err := x.readSheet(part, b)
		x.res.Sheets = append(x.res.Sheets, doc.Sheet{Name: name, Hidden: ref.hidden, Rows: b.rows})
		x.res.Truncated = x.res.Truncated || b.clipped
		if x.handleSheetErr(name, err) {
			return nil
		}
	}
	return nil
}

func (x *xlsx) handleSheetErr(name string, err error) bool {
	if err == nil {
		return false
	}
	if errors.Is(err, doc.ErrBudget) || errors.Is(err, errTooBig) || errors.Is(err, errDepth) {
		x.res.Truncated = true
		x.addWarning("sheet " + name + ": " + err.Error())
		return errors.Is(err, doc.ErrBudget) || x.a.totalRead >= maxTotalRead
	}
	x.addWarning("sheet " + name + ": " + err.Error())
	return false
}

func (x *xlsx) readSheet(part string, b *builder) error {
	rc, err := x.a.open(part)
	if err != nil {
		return err
	}
	defer rc.Close()
	t := newTokens(rc)
	var row []string
	for {
		tok, err := t.next()
		if err == io.EOF {
			return nil
		}
		if err != nil {
			return err
		}
		switch v := tok.(type) {
		case xml.StartElement:
			switch v.Name.Local {
			case "row":
				row = row[:0]
			case "c":
				if row, err = x.cell(t, v, row); err != nil {
					return err
				}
			}
		case xml.EndElement:
			if v.Name.Local == "row" {
				if err := b.add(row, 1); err != nil {
					return err
				}
				row = row[:0]
			}
		}
	}
}

// cell reads one <c> element whose start was just consumed and puts its text at its column in row.
func (x *xlsx) cell(t *tokens, se xml.StartElement, row []string) ([]string, error) {
	col := columnOf(attr(se, "r"), len(row))
	kind, style := attr(se, "t"), attr(se, "s")
	start := t.depth
	if col >= maxColumn {
		return row, skipElement(t, start)
	}
	v, inline, err := readCellContent(t, start)
	if err != nil {
		return row, err
	}
	if col < len(row) {
		row[col] = x.render(kind, style, v, inline)
		return row, nil
	}
	if err := x.budget.Cells(col - len(row)); err != nil {
		return row, err
	}
	for len(row) < col {
		row = append(row, "")
	}
	return append(row, x.render(kind, style, v, inline)), nil
}

func skipElement(t *tokens, start int) error {
	for t.depth >= start {
		if _, err := t.next(); err != nil {
			return err
		}
	}
	return nil
}

func readCellContent(t *tokens, start int) (string, string, error) {
	var v, inline string
	for t.depth >= start {
		tok, err := t.next()
		if err != nil {
			return "", "", err
		}
		s, ok := tok.(xml.StartElement)
		if !ok {
			continue
		}
		switch s.Name.Local {
		case "v":
			v, err = textOf(t)
		case "is":
			inline, err = textUnder(t, "rPh")
		}
		if err != nil {
			return "", "", err
		}
	}
	return v, inline, nil
}

// textOf reads the character data of the element whose start was just consumed.
func textOf(t *tokens) (string, error) {
	start := t.depth
	var sb strings.Builder
	for t.depth >= start {
		tok, err := t.next()
		if err != nil {
			return sb.String(), err
		}
		if cd, ok := tok.(xml.CharData); ok && sb.Len() < doc.MaxCellBytes*2 {
			sb.Write(cd)
		}
	}
	return sb.String(), nil
}

// render turns a cell's type, style, stored value and inline string into text.
func (x *xlsx) render(kind, style, v, inline string) string {
	switch kind {
	case "s":
		if i, err := strconv.Atoi(strings.TrimSpace(v)); err == nil && i >= 0 && i < len(x.shared) {
			if x.shared[i].clipped {
				x.res.Truncated = true
			}
			return x.shared[i].text
		}
		return ""
	case "inlineStr":
		return inline
	case "b":
		if strings.TrimSpace(v) == "1" {
			return "TRUE"
		}
		return "FALSE"
	case "", "n":
		if i, err := strconv.Atoi(style); err == nil && i >= 0 && i < len(x.dateXf) && x.dateXf[i] {
			return x.date(v)
		}
	}
	return v
}

// date shows an Excel serial number as a date and time; text that is not a number stays as it is.
func (x *xlsx) date(v string) string {
	f, err := strconv.ParseFloat(strings.TrimSpace(v), 64)
	if err != nil || math.IsNaN(f) || math.IsInf(f, 0) || f < 0 || f > 2958465 {
		return v
	}
	epoch := time.Date(1899, 12, 30, 0, 0, 0, 0, time.UTC)
	if x.date1904 {
		epoch = time.Date(1904, 1, 1, 0, 0, 0, 0, time.UTC)
	}
	days := int(f)
	t := epoch.AddDate(0, 0, days).Add(time.Duration((f - float64(days)) * 24 * float64(time.Hour)).Round(time.Second))
	switch {
	case f == float64(days):
		return t.Format("2006-01-02")
	case days == 0:
		return t.Format("15:04:05")
	}
	return t.Format("2006-01-02 15:04:05")
}

// columnOf returns the zero-based column of a cell reference such as "AB12"; without a reference it is next.
func columnOf(ref string, next int) int {
	col, n := 0, 0
	for _, c := range ref {
		if c < 'A' || c > 'Z' {
			break
		}
		col = col*26 + int(c-'A') + 1
		if n++; n > 3 {
			return maxColumn
		}
	}
	if n == 0 {
		return next
	}
	return col - 1
}
