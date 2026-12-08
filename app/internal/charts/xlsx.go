// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package charts

import (
	"archive/zip"
	"bytes"
	"encoding/xml"
	"errors"
	"fmt"
	"io"
	"path"
	"strconv"
	"strings"
	"time"

	"github.com/tobias-nawa/tona/app/internal/extract"
)

type xlsxSheetMeta struct {
	Name string
	RID  string
}

func parseXLSX(data []byte) ([]Sheet, error) {
	if extract.IsEncryptedOffice(data) {
		return nil, extract.ErrPasswordProtected
	}
	zr, err := zip.NewReader(bytes.NewReader(data), int64(len(data)))
	if err != nil {
		return nil, fmt.Errorf("open xlsx: %w", err)
	}
	files := map[string]*zip.File{}
	for _, f := range zr.File {
		files[strings.ToLower(strings.TrimPrefix(path.Clean(strings.ReplaceAll(f.Name, "\\", "/")), "/"))] = f
	}
	var shared []string
	if f := files["xl/sharedstrings.xml"]; f != nil {
		if shared, err = readSharedStrings(f); err != nil {
			return nil, err
		}
	}
	var dateXf []bool
	if f := files["xl/styles.xml"]; f != nil {
		dateXf, _ = readDateStyles(f)
	}
	refs, date1904 := readWorkbookMeta(files)
	if len(refs) == 0 {
		return readFallbackSheets(files, shared, dateXf, date1904)
	}
	out := make([]Sheet, 0, len(refs))
	for _, ref := range refs {
		if len(out) >= maxSheets {
			break
		}
		f := files[ref.RID]
		if f == nil {
			continue
		}
		rows, err := readWorksheet(f, shared, dateXf, date1904)
		if err != nil {
			return nil, fmt.Errorf("sheet %q: %w", ref.Name, err)
		}
		out = append(out, sheetFromRows(ref.Name, rows))
	}
	if len(out) == 0 {
		return nil, errors.New("xlsx contains no readable worksheet")
	}
	return out, nil
}

func readWorkbookMeta(files map[string]*zip.File) ([]xlsxSheetMeta, bool) {
	wbFile := files["xl/workbook.xml"]
	relsFile := files["xl/_rels/workbook.xml.rels"]
	if wbFile == nil || relsFile == nil {
		return nil, false
	}
	rels := readRels(relsFile)
	rc, err := wbFile.Open()
	if err != nil {
		return nil, false
	}
	defer rc.Close()
	dec := xml.NewDecoder(io.LimitReader(rc, maxEntryBytes))
	var sheets []xlsxSheetMeta
	date1904 := false
	for {
		tok, err := dec.Token()
		if err != nil {
			break
		}
		se, ok := tok.(xml.StartElement)
		if !ok {
			continue
		}
		switch se.Name.Local {
		case "workbookPr":
			v := xmlAttr(se, "date1904")
			date1904 = v == "1" || v == "true"
		case "sheet":
			name := xmlAttr(se, "name")
			rid := xmlAttr(se, "id")
			if target := rels[rid]; target != "" {
				sheets = append(sheets, xlsxSheetMeta{Name: name, RID: resolveXLSXPath(target)})
			}
		}
	}
	return sheets, date1904
}

func readRels(f *zip.File) map[string]string {
	out := map[string]string{}
	rc, err := f.Open()
	if err != nil {
		return out
	}
	defer rc.Close()
	dec := xml.NewDecoder(io.LimitReader(rc, maxEntryBytes))
	for {
		tok, err := dec.Token()
		if err != nil {
			break
		}
		if se, ok := tok.(xml.StartElement); ok && se.Name.Local == "Relationship" {
			out[xmlAttr(se, "Id")] = xmlAttr(se, "Target")
		}
	}
	return out
}

func resolveXLSXPath(target string) string {
	t := strings.ReplaceAll(strings.TrimSpace(target), "\\", "/")
	if strings.HasPrefix(t, "/") {
		return strings.ToLower(strings.TrimPrefix(path.Clean(t), "/"))
	}
	return strings.ToLower(strings.TrimPrefix(path.Clean(path.Join("xl", t)), "/"))
}

func readFallbackSheets(files map[string]*zip.File, shared []string, dateXf []bool, date1904 bool) ([]Sheet, error) {
	f := files["xl/worksheets/sheet1.xml"]
	if f == nil {
		for k, cand := range files {
			if strings.HasPrefix(k, "xl/worksheets/sheet") && strings.HasSuffix(k, ".xml") {
				f = cand
				break
			}
		}
	}
	if f == nil {
		return nil, errors.New("xlsx contains no worksheet")
	}
	rows, err := readWorksheet(f, shared, dateXf, date1904)
	if err != nil {
		return nil, err
	}
	return []Sheet{sheetFromRows("Sheet1", rows)}, nil
}

func readSharedStrings(f *zip.File) ([]string, error) {
	rc, err := f.Open()
	if err != nil {
		return nil, err
	}
	defer rc.Close()
	dec := xml.NewDecoder(io.LimitReader(rc, maxEntryBytes))
	var out []string
	var cur strings.Builder
	inSI := false
	for {
		tok, err := dec.Token()
		if errors.Is(err, io.EOF) {
			break
		}
		if err != nil {
			return nil, fmt.Errorf("sharedStrings: %w", err)
		}
		switch t := tok.(type) {
		case xml.StartElement:
			if t.Name.Local == "si" {
				inSI = true
				cur.Reset()
			} else if inSI && t.Name.Local == "t" {
				var s string
				if dec.DecodeElement(&s, &t) == nil {
					cur.WriteString(s)
				}
			}
		case xml.EndElement:
			if t.Name.Local == "si" && inSI {
				inSI = false
				out = append(out, trimCell(cur.String()))
				if len(out) >= maxSharedStrings {
					return out, nil
				}
			}
		}
	}
	return out, nil
}

func readDateStyles(f *zip.File) ([]bool, error) {
	rc, err := f.Open()
	if err != nil {
		return nil, err
	}
	defer rc.Close()
	dec := xml.NewDecoder(io.LimitReader(rc, maxEntryBytes))
	custom := map[int]bool{}
	var xfs []bool
	inXfs := false
	for {
		tok, err := dec.Token()
		if err != nil {
			return xfs, nil
		}
		switch v := tok.(type) {
		case xml.StartElement:
			if v.Name.Local == "numFmt" {
				if id, err := strconv.Atoi(xmlAttr(v, "numFmtId")); err == nil {
					code := strings.ToLower(xmlAttr(v, "formatCode"))
					custom[id] = strings.ContainsAny(code, "ydm") && !strings.Contains(code, "0.0")
				}
			} else if v.Name.Local == "cellXfs" {
				inXfs = true
			} else if v.Name.Local == "xf" && inXfs {
				id, _ := strconv.Atoi(xmlAttr(v, "numFmtId"))
				xfs = append(xfs, (id >= 14 && id <= 22) || custom[id])
			}
		case xml.EndElement:
			if v.Name.Local == "cellXfs" {
				inXfs = false
			}
		}
	}
}

type xmlCell struct {
	Ref    string `xml:"r,attr"`
	Type   string `xml:"t,attr"`
	Style  string `xml:"s,attr"`
	Value  string `xml:"v"`
	Inline struct {
		T string `xml:"t"`
	} `xml:"is"`
}

type xmlRow struct {
	Cells []xmlCell `xml:"c"`
}

func readWorksheet(f *zip.File, shared []string, dateXf []bool, date1904 bool) ([][]string, error) {
	rc, err := f.Open()
	if err != nil {
		return nil, err
	}
	defer rc.Close()
	dec := xml.NewDecoder(io.LimitReader(rc, maxEntryBytes))
	var rows [][]string
	for {
		tok, err := dec.Token()
		if errors.Is(err, io.EOF) {
			break
		}
		if err != nil {
			return nil, fmt.Errorf("worksheet xml: %w", err)
		}
		se, ok := tok.(xml.StartElement)
		if !ok || se.Name.Local != "row" {
			continue
		}
		var xr xmlRow
		if err := dec.DecodeElement(&xr, &se); err != nil {
			return nil, fmt.Errorf("worksheet row: %w", err)
		}
		rec := decodeRow(xr.Cells, shared, dateXf, date1904)
		if !emptyRow(rec) {
			rows = append(rows, rec)
			if len(rows) >= maxRows {
				break
			}
		}
	}
	return rows, nil
}

func decodeRow(cells []xmlCell, shared []string, dateXf []bool, date1904 bool) []string {
	out := make([]string, 0, len(cells))
	for _, c := range cells {
		col := colIndex(c.Ref)
		if col < 0 {
			col = len(out)
		}
		if col >= maxCols {
			continue
		}
		for len(out) <= col {
			out = append(out, "")
		}
		out[col] = resolveCell(c, shared, dateXf, date1904)
	}
	return out
}

func resolveCell(c xmlCell, shared []string, dateXf []bool, date1904 bool) string {
	switch c.Type {
	case "s":
		if idx, err := strconv.Atoi(strings.TrimSpace(c.Value)); err == nil && idx >= 0 && idx < len(shared) {
			return shared[idx]
		}
		return ""
	case "inlineStr":
		return trimCell(c.Inline.T)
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
	if err != nil || f < 0 || f > 2958465 {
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
	}
	if !found {
		return -1
	}
	return col - 1
}

func xmlAttr(se xml.StartElement, local string) string {
	for _, a := range se.Attr {
		if a.Name.Local == local {
			return a.Value
		}
	}
	return ""
}
