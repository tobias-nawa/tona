// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package extract

import (
	"encoding/xml"
	"errors"
	"fmt"
	"io"
	"strconv"
	"strings"
)

func extractDOCX(data []byte) (*Result, error) {
	a, err := openSafeZip(data)
	if err != nil {
		return nil, err
	}
	if !a.has("word/document.xml") {
		return nil, errors.New("not a valid DOCX file: word/document.xml is missing")
	}
	docBytes, err := a.readPart("word/document.xml")
	if err != nil {
		return nil, err
	}
	pages, err := parseDOCXDocument(docBytes)
	if err != nil {
		return nil, err
	}
	if a.has("word/footnotes.xml") {
		if fnBytes, ferr := a.readPart("word/footnotes.xml"); ferr == nil {
			if fnText := parseDOCXFootnotes(fnBytes); fnText != "" && len(pages) > 0 {
				last := &pages[len(pages)-1]
				last.Text = strings.TrimSpace(last.Text) + "\n\n## Footnotes\n\n" + fnText
			}
		}
	}
	return &Result{
		Category: CategoryOffice,
		Mime:     MimeOf(".docx"),
		Pages:    pages,
	}, nil
}

type docxParser struct {
	pages      []string
	cur        strings.Builder
	inPara     bool
	para       strings.Builder
	headingLvl int
	inTable    bool
	rowCells   []string
	cellBuf    strings.Builder
	inCell     bool
	tableRows  int
}

func parseDOCXDocument(data []byte) ([]Page, error) {
	x := newSafeXML(data)
	p := &docxParser{}
	for {
		tok, err := x.next()
		if errors.Is(err, io.EOF) {
			break
		}
		if err != nil {
			return nil, fmt.Errorf("parse docx xml: %w", err)
		}
		p.handleToken(tok)
		if p.cur.Len() > maxExtractedText {
			break
		}
	}
	p.flushPage(true)
	if len(p.pages) == 0 {
		p.pages = []string{""}
	}
	out := make([]Page, len(p.pages))
	for i, txt := range p.pages {
		out[i] = Page{N: i + 1, Text: clipText(strings.TrimSpace(txt), maxExtractedText)}
	}
	return out, nil
}

func (p *docxParser) handleToken(tok xml.Token) {
	switch v := tok.(type) {
	case xml.StartElement:
		p.startElem(v)
	case xml.EndElement:
		p.endElem(v)
	case xml.CharData:
		if p.inPara {
			p.para.Write(v)
		}
	}
}

func (p *docxParser) startElem(se xml.StartElement) {
	switch se.Name.Local {
	case "tbl":
		p.inTable = true
		p.tableRows = 0
	case "tr":
		p.rowCells = p.rowCells[:0]
	case "tc":
		p.inCell = true
		p.cellBuf.Reset()
	case "p":
		p.inPara = true
		p.para.Reset()
		p.headingLvl = 0
	case "pStyle":
		if p.inPara {
			p.headingLvl = docxHeadingLevel(xmlAttr(se, "val"))
		}
	case "tab", "br", "lastRenderedPageBreak", "footnoteReference":
		p.startInline(se)
	}
}

func (p *docxParser) startInline(se xml.StartElement) {
	switch se.Name.Local {
	case "tab":
		if p.inPara {
			p.para.WriteByte('\t')
		}
	case "br":
		if xmlAttr(se, "type") == "page" && !p.inTable {
			p.flushPara()
			p.flushPage(false)
		} else if p.inPara {
			p.para.WriteByte('\n')
		}
	case "lastRenderedPageBreak":
		if !p.inTable && p.cur.Len() > 0 {
			p.flushPara()
			p.flushPage(false)
		}
	case "footnoteReference":
		if id := xmlAttr(se, "id"); id != "" && p.inPara {
			p.para.WriteString("[" + id + "]")
		}
	}
}

func (p *docxParser) endElem(se xml.EndElement) {
	switch se.Name.Local {
	case "p":
		p.flushPara()
		p.inPara = false
	case "tc":
		p.rowCells = append(p.rowCells, strings.TrimSpace(p.cellBuf.String()))
		p.inCell = false
	case "tr":
		if len(p.rowCells) > 0 {
			p.cur.WriteString(formatPipeRow(p.rowCells))
			p.cur.WriteByte('\n')
			if p.tableRows == 0 {
				p.cur.WriteString("|" + strings.Repeat(" --- |", len(p.rowCells)) + "\n")
			}
			p.tableRows++
		}
	case "tbl":
		p.inTable = false
		p.cur.WriteByte('\n')
	}
}

func (p *docxParser) flushPara() {
	txt := strings.TrimSpace(p.para.String())
	p.para.Reset()
	if txt == "" {
		return
	}
	if p.inCell {
		if p.cellBuf.Len() > 0 {
			p.cellBuf.WriteByte(' ')
		}
		p.cellBuf.WriteString(txt)
		return
	}
	if p.headingLvl > 0 {
		p.cur.WriteString(strings.Repeat("#", p.headingLvl) + " " + txt + "\n\n")
		return
	}
	p.cur.WriteString(txt + "\n\n")
}

func (p *docxParser) flushPage(force bool) {
	txt := strings.TrimSpace(p.cur.String())
	p.cur.Reset()
	if txt != "" || force {
		p.pages = append(p.pages, txt)
	}
}

func docxHeadingLevel(style string) int {
	low := strings.ToLower(strings.TrimSpace(style))
	if low == "title" {
		return 1
	}
	for _, pref := range []string{"heading", "berschrift"} {
		if idx := strings.Index(low, pref); idx >= 0 {
			rest := strings.TrimSpace(low[idx+len(pref):])
			if n, err := strconv.Atoi(rest); err == nil && n >= 1 && n <= 6 {
				return n
			}
		}
	}
	return 0
}

func parseDOCXFootnotes(data []byte) string {
	x := newSafeXML(data)
	var lines []string
	var cur strings.Builder
	curID := ""
	skip := false
	for {
		tok, err := x.next()
		if err != nil {
			break
		}
		switch v := tok.(type) {
		case xml.StartElement:
			if v.Name.Local == "footnote" {
				t := xmlAttr(v, "type")
				skip = t == "separator" || t == "continuationSeparator" || t == "continuationNotice"
				curID = xmlAttr(v, "id")
				cur.Reset()
			}
		case xml.CharData:
			if curID != "" && !skip {
				cur.Write(v)
			}
		case xml.EndElement:
			if v.Name.Local == "footnote" {
				if txt := strings.TrimSpace(cur.String()); txt != "" && !skip {
					lines = append(lines, fmt.Sprintf("[%s] %s", curID, txt))
				}
				curID, skip = "", false
			}
		}
	}
	return strings.Join(lines, "\n")
}
