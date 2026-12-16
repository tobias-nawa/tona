// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package sheet

import (
	"encoding/xml"
	"io"
	"strconv"
	"strings"
	"unicode/utf8"

	"github.com/tobias-nawa/tona/parse/internal/doc"
)

const (
	maxWorkbookSheetRefs = maxSheets * 4
	maxSheetNameBytes    = 128
)

func clipUTF8Bytes(s string, limit int) (string, bool) {
	if len(s) <= limit {
		return s, false
	}
	cut := limit
	for cut > 0 && !utf8.RuneStart(s[cut]) {
		cut--
	}
	return s[:cut], true
}

// sheetRef is one <sheet> of workbook.xml.
type sheetRef struct {
	name, rid string
	hidden    bool
}

type workbook struct {
	sheets      []sheetRef
	date1904    bool
	truncated   bool
	nameClipped bool
}

func parseWorkbook(r io.Reader) (*workbook, error) {
	t := newTokens(r)
	wb := &workbook{}
	for {
		tok, err := t.next()
		if err == io.EOF {
			return wb, nil
		}
		if err != nil {
			return wb, err
		}
		se, ok := tok.(xml.StartElement)
		if !ok {
			continue
		}
		switch se.Name.Local {
		case "workbookPr":
			wb.date1904 = attr(se, "date1904") == "1" || attr(se, "date1904") == "true"
		case "sheet":
			if len(wb.sheets) >= maxWorkbookSheetRefs {
				wb.truncated = true
				continue
			}
			name, clipped := clipUTF8Bytes(attr(se, "name"), maxSheetNameBytes)
			if clipped {
				wb.nameClipped = true
			}
			wb.sheets = append(wb.sheets, sheetRef{
				name:   name,
				rid:    attr(se, "id"),
				hidden: attr(se, "state") != "" && attr(se, "state") != "visible",
			})
		}
	}
}

// parseRels maps relationship ids to targets.
func parseRels(r io.Reader) (map[string]string, error) {
	t := newTokens(r)
	out := map[string]string{}
	for {
		tok, err := t.next()
		if err == io.EOF {
			return out, nil
		}
		if err != nil {
			return out, err
		}
		if se, ok := tok.(xml.StartElement); ok && se.Name.Local == "Relationship" {
			out[attr(se, "Id")] = attr(se, "Target")
		}
	}
}

const maxSharedBytes = 64 << 20

type sharedString struct {
	text    string
	clipped bool
}

// parseSharedStrings returns the shared string table; each entry is clipped once to doc.MaxCellBytes and the total
// size is capped.
func parseSharedStrings(r io.Reader) ([]sharedString, error) {
	t := newTokens(r)
	var out []sharedString
	total := 0
	for {
		tok, err := t.next()
		if err == io.EOF {
			return out, nil
		}
		if err != nil {
			return out, err
		}
		if se, ok := tok.(xml.StartElement); ok && se.Name.Local == "si" {
			s, err := textUnder(t, "rPh")
			if err != nil {
				return out, err
			}
			clippedText, clipped := doc.Clip(s)
			total += len(clippedText)
			if total > maxSharedBytes {
				return out, errTooBig
			}
			out = append(out, sharedString{text: clippedText, clipped: clipped})
		}
	}
}

// textUnder reads up to the end of the element whose start was just consumed and returns the text of its <t> children
// (not those below a skip element: phonetic hints).
func textUnder(t *tokens, skip string) (string, error) {
	start := t.depth
	var sb strings.Builder
	inT, skipAt := 0, 0
	for {
		tok, err := t.next()
		if err != nil {
			return sb.String(), err
		}
		switch v := tok.(type) {
		case xml.StartElement:
			if v.Name.Local == skip && skipAt == 0 {
				skipAt = t.depth
			}
			if v.Name.Local == "t" && skipAt == 0 {
				inT = t.depth
			}
		case xml.CharData:
			if inT != 0 && skipAt == 0 {
				writeCappedBytes(&sb, v, doc.MaxCellBytes*2)
			}
		case xml.EndElement:
			if t.depth < start {
				return sb.String(), nil
			}
			if t.depth < skipAt {
				skipAt = 0
			}
			if t.depth < inT {
				inT = 0
			}
		}
	}
}

func writeCappedBytes(sb *strings.Builder, data []byte, limit int) {
	rem := limit - sb.Len()
	if rem <= 0 {
		return
	}
	if len(data) > rem {
		data = data[:rem]
	}
	sb.Write(data)
}

// parseStyles returns, per cell format index, whether it shows a date or time.
func parseStyles(r io.Reader) ([]bool, error) {
	t := newTokens(r)
	custom := map[int]bool{}
	var xfs []bool
	inXfs := false
	for {
		tok, err := t.next()
		if err == io.EOF {
			return xfs, nil
		}
		if err != nil {
			return xfs, err
		}
		switch v := tok.(type) {
		case xml.StartElement:
			switch v.Name.Local {
			case "numFmt":
				if id, err := strconv.Atoi(attr(v, "numFmtId")); err == nil {
					custom[id] = isDateFormat(attr(v, "formatCode"))
				}
			case "cellXfs":
				inXfs = true
			case "xf":
				if inXfs {
					id, _ := strconv.Atoi(attr(v, "numFmtId"))
					xfs = append(xfs, builtinDate(id) || custom[id])
				}
			}
		case xml.EndElement:
			if v.Name.Local == "cellXfs" {
				inXfs = false
			}
		}
	}
}

func builtinDate(id int) bool {
	return (id >= 14 && id <= 22) || (id >= 45 && id <= 47)
}

// isDateFormat reports whether a number format code shows a date or time: a y, d, m, h or s outside quotes,
// brackets and escapes.
func isDateFormat(code string) bool {
	inQuote, inBracket, esc := false, false, false
	for _, c := range code {
		switch {
		case esc:
			esc = false
		case c == '\\' || c == '_' || c == '*':
			esc = true
		case c == '"':
			inQuote = !inQuote
		case inQuote:
		case c == '[':
			inBracket = true
		case c == ']':
			inBracket = false
		case inBracket:
		case strings.ContainsRune("ydmhsYDMHS", c):
			return true
		}
	}
	return false
}
