// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package charts

import (
	"encoding/xml"
	"errors"
	"fmt"
	"io"
	"path"
	"strconv"
	"strings"

	"github.com/tobias-nawa/tona/app/internal/extract"
)

type xlsxSheetMeta struct {
	Name string
	RID  string
}

func readOptionalSharedStrings(a *extract.SafeArchive) ([]string, error) {
	if !a.Has("xl/sharedstrings.xml") {
		return nil, nil
	}
	raw, err := a.ReadPart("xl/sharedstrings.xml")
	if err != nil {
		return nil, err
	}
	return readSharedStrings(raw)
}

func readOptionalDateStyles(a *extract.SafeArchive) ([]bool, error) {
	if !a.Has("xl/styles.xml") {
		return nil, nil
	}
	raw, err := a.ReadPart("xl/styles.xml")
	if err != nil {
		if isSecurityParseError(err) {
			return nil, err
		}
		return nil, nil
	}
	dateXf, err := readDateStyles(raw)
	if err != nil && isSecurityParseError(err) {
		return nil, err
	}
	return dateXf, nil
}

func isSecurityParseError(err error) bool {
	return errors.Is(err, extract.ErrZipBomb) ||
		errors.Is(err, extract.ErrPasswordProtected) ||
		errors.Is(err, extract.ErrXMLDepth)
}

func readWorkbookMeta(a *extract.SafeArchive) ([]xlsxSheetMeta, bool, error) {
	if !a.Has("xl/workbook.xml") || !a.Has("xl/_rels/workbook.xml.rels") {
		return nil, false, nil
	}
	relsRaw, err := a.ReadPart("xl/_rels/workbook.xml.rels")
	if err != nil {
		if isSecurityParseError(err) {
			return nil, false, err
		}
		return nil, false, nil
	}
	rels, err := readRels(relsRaw)
	if err != nil {
		if isSecurityParseError(err) {
			return nil, false, err
		}
		return nil, false, nil
	}
	wbRaw, err := a.ReadPart("xl/workbook.xml")
	if err != nil {
		if isSecurityParseError(err) {
			return nil, false, err
		}
		return nil, false, nil
	}
	return parseWorkbookXML(wbRaw, rels)
}

func parseWorkbookXML(raw []byte, rels map[string]string) ([]xlsxSheetMeta, bool, error) {
	x := extract.NewSafeXML(raw)
	var sheets []xlsxSheetMeta
	date1904 := false
	for {
		tok, err := x.Next()
		if errors.Is(err, io.EOF) {
			return sheets, date1904, nil
		}
		if err != nil {
			if isSecurityParseError(err) {
				return nil, false, err
			}
			return sheets, date1904, nil
		}
		se, ok := tok.(xml.StartElement)
		if !ok {
			continue
		}
		switch se.Name.Local {
		case "workbookPr":
			v := extract.XMLAttr(se, "date1904")
			date1904 = v == "1" || v == "true"
		case "sheet":
			name := extract.XMLAttr(se, "name")
			rid := extract.XMLAttr(se, "id")
			if target := rels[rid]; target != "" {
				sheets = append(sheets, xlsxSheetMeta{Name: name, RID: resolveXLSXPath(target)})
			}
		}
	}
}

func readRels(raw []byte) (map[string]string, error) {
	out := map[string]string{}
	x := extract.NewSafeXML(raw)
	for {
		tok, err := x.Next()
		if errors.Is(err, io.EOF) {
			return out, nil
		}
		if err != nil {
			return out, err
		}
		if se, ok := tok.(xml.StartElement); ok && se.Name.Local == "Relationship" {
			out[extract.XMLAttr(se, "Id")] = extract.XMLAttr(se, "Target")
		}
	}
}

func resolveXLSXPath(target string) string {
	t := strings.ReplaceAll(strings.TrimSpace(target), "\\", "/")
	if strings.HasPrefix(t, "/") {
		return strings.ToLower(strings.TrimPrefix(path.Clean(t), "/"))
	}
	return strings.ToLower(strings.TrimPrefix(path.Clean(path.Join("xl", t)), "/"))
}

type sharedStringParser struct {
	out        []string
	cur        strings.Builder
	inSI       bool
	inT        bool
	inPhonetic bool
}

func readSharedStrings(raw []byte) ([]string, error) {
	x := extract.NewSafeXML(raw)
	p := &sharedStringParser{}
	for {
		tok, err := x.Next()
		if errors.Is(err, io.EOF) {
			return p.out, nil
		}
		if err != nil {
			return nil, fmt.Errorf("sharedStrings: %w", err)
		}
		p.step(tok)
		if len(p.out) >= maxSharedStrings {
			return p.out, nil
		}
	}
}

func (p *sharedStringParser) step(tok xml.Token) {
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

func (p *sharedStringParser) start(local string) {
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

func (p *sharedStringParser) end(local string) {
	switch local {
	case "t":
		p.inT = false
	case "rPh":
		p.inPhonetic = false
	case "si":
		if p.inSI {
			p.inSI = false
			p.out = append(p.out, trimCell(p.cur.String()))
		}
	}
}

func readDateStyles(raw []byte) ([]bool, error) {
	x := extract.NewSafeXML(raw)
	custom := map[int]bool{}
	var xfs []bool
	inXfs := false
	for {
		tok, err := x.Next()
		if errors.Is(err, io.EOF) {
			return xfs, nil
		}
		if err != nil {
			return xfs, err
		}
		switch v := tok.(type) {
		case xml.StartElement:
			if v.Name.Local == "numFmt" {
				if id, err := strconv.Atoi(extract.XMLAttr(v, "numFmtId")); err == nil {
					code := strings.ToLower(extract.XMLAttr(v, "formatCode"))
					custom[id] = strings.ContainsAny(code, "ydm") && !strings.Contains(code, "0.0")
				}
			} else if v.Name.Local == "cellXfs" {
				inXfs = true
			} else if v.Name.Local == "xf" && inXfs {
				id, _ := strconv.Atoi(extract.XMLAttr(v, "numFmtId"))
				xfs = append(xfs, (id >= 14 && id <= 22) || custom[id])
			}
		case xml.EndElement:
			if v.Name.Local == "cellXfs" {
				inXfs = false
			}
		}
	}
}
