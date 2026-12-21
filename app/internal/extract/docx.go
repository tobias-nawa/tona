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
	if err := addDOCXHeaderFooter(a, pages); err != nil {
		return nil, err
	}
	if err := appendDOCXFootnotes(a, pages); err != nil {
		return nil, err
	}
	return &Result{
		Category: CategoryOffice,
		Mime:     MimeOf(".docx"),
		Pages:    pages,
	}, nil
}

func appendDOCXFootnotes(a *safeArchive, pages []Page) error {
	if len(pages) == 0 || !a.has("word/footnotes.xml") {
		return nil
	}
	totalBytes := 0
	for _, p := range pages {
		totalBytes += len(p.Text)
	}
	rem := maxExtractedText - totalBytes
	if rem <= 0 {
		return nil
	}
	fnBytes, err := a.readPart("word/footnotes.xml")
	if err != nil {
		if isHardZipErr(err) {
			return err
		}
		return nil
	}
	fnText := parseDOCXFootnotes(fnBytes, rem)
	if fnText == "" {
		return nil
	}
	last := &pages[len(pages)-1]
	lastMax := len(last.Text) + rem
	combined := strings.TrimSpace(last.Text) + "\n\n## Footnotes\n\n" + fnText
	last.Text = strings.TrimSpace(clipText(combined, lastMax))
	return nil
}

type docxParser struct {
	pages      []string
	totalBytes int
	cur        strings.Builder
	inPara     bool
	para       strings.Builder
	headingLvl int
	inTable    bool
	rowCells   []string
	rowBytes   int
	cellBuf    strings.Builder
	inCell     bool
	tableRows  int
}

func parseDOCXDocument(data []byte) ([]Page, error) {
	x := newSafeXML(data)
	p := &docxParser{}
	fallbackDepth := 0
	for p.totalBytes+p.cur.Len() < maxExtractedText && len(p.pages) < maxExtractedPages {
		tok, err := x.next()
		if errors.Is(err, io.EOF) {
			break
		}
		if err != nil {
			return nil, fmt.Errorf("parse docx xml: %w", err)
		}
		if skipDOCXFallback(tok, &fallbackDepth) {
			continue
		}
		p.handleToken(tok)
	}
	p.flushPage(len(p.pages) == 0)
	if len(p.pages) == 0 {
		p.pages = []string{""}
	}
	out := make([]Page, len(p.pages))
	for i, txt := range p.pages {
		out[i] = Page{N: i + 1, Text: txt}
	}
	return out, nil
}

func (p *docxParser) handleToken(tok xml.Token) {
	if se, ok := tok.(xml.StartElement); ok {
		p.startElem(se)
	} else if ee, ok := tok.(xml.EndElement); ok {
		p.endElem(ee)
	} else if cd, ok := tok.(xml.CharData); ok && p.inPara {
		writeCappedUTF8(&p.para, cd, maxExtractedText)
	}
}

func (p *docxParser) startElem(se xml.StartElement) {
	switch se.Name.Local {
	case "tbl":
		p.inTable = true
		p.tableRows = 0
	case "tr":
		p.rowCells = p.rowCells[:0]
		p.rowBytes = 0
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
	case "tab", "br", "cr", "lastRenderedPageBreak", "footnoteReference":
		p.startInline(se)
	}
}

func (p *docxParser) startInline(se xml.StartElement) {
	switch se.Name.Local {
	case "tab":
		if p.inPara {
			writeCappedUTF8(&p.para, []byte("\t"), maxExtractedText)
		}
	case "cr":
		if p.inPara {
			writeCappedUTF8(&p.para, []byte("\n"), maxExtractedText)
		}
	case "br":
		if xmlAttr(se, "type") == "page" && !p.inTable {
			p.flushPara()
			p.flushPage(false)
		} else if p.inPara {
			writeCappedUTF8(&p.para, []byte("\n"), maxExtractedText)
		}
	case "lastRenderedPageBreak":
		if !p.inTable && p.cur.Len() > 0 {
			p.flushPara()
			p.flushPage(false)
		}
	case "footnoteReference":
		if id := xmlAttr(se, "id"); id != "" && p.inPara {
			writeCappedUTF8(&p.para, []byte("["+id+"]"), maxExtractedText)
		}
	}
}

func (p *docxParser) endElem(se xml.EndElement) {
	switch se.Name.Local {
	case "p":
		p.flushPara()
		p.inPara = false
	case "tc":
		if p.inCell {
			cell := strings.TrimSpace(p.cellBuf.String())
			if len(p.rowCells) < maxODSCols && p.rowBytes < maxExtractedText {
				cell = clipText(cell, maxExtractedText-p.rowBytes)
				p.rowCells = append(p.rowCells, cell)
				p.rowBytes += len(cell)
			}
		}
		p.cellBuf.Reset()
		p.inCell = false
	case "tr":
		if len(p.rowCells) > 0 {
			p.writeCur(formatPipeRow(p.rowCells) + "\n")
			if p.tableRows == 0 {
				p.writeCur("|" + strings.Repeat(" --- |", len(p.rowCells)) + "\n")
			}
			p.tableRows++
		}
		p.rowCells = p.rowCells[:0]
		p.rowBytes = 0
	case "tbl":
		p.inTable = false
		p.writeCur("\n")
	}
}

func (p *docxParser) writeCur(s string) {
	rem := maxExtractedText - p.totalBytes
	if rem <= 0 {
		return
	}
	writeCappedUTF8(&p.cur, []byte(s), rem)
}

func (p *docxParser) flushPara() {
	txt := strings.TrimSpace(p.para.String())
	p.para.Reset()
	if txt == "" {
		return
	}
	if p.inCell {
		if p.cellBuf.Len() > 0 && p.cellBuf.Len() < maxExtractedText {
			p.cellBuf.WriteByte(' ')
		}
		writeCappedUTF8(&p.cellBuf, []byte(txt), maxExtractedText)
		return
	}
	if p.headingLvl > 0 {
		p.writeCur(strings.Repeat("#", p.headingLvl) + " " + txt + "\n\n")
		return
	}
	p.writeCur(txt + "\n\n")
}

func (p *docxParser) flushPage(force bool) {
	txt := strings.TrimSpace(p.cur.String())
	p.cur.Reset()
	if len(p.pages) >= maxExtractedPages {
		return
	}
	if txt == "" && !force {
		return
	}
	rem := maxExtractedText - p.totalBytes
	if rem <= 0 {
		if force && len(p.pages) == 0 {
			p.pages = append(p.pages, "")
		}
		return
	}
	txt = strings.TrimSpace(clipText(txt, rem))
	if txt == "" && !force {
		return
	}
	p.totalBytes += len(txt)
	p.pages = append(p.pages, txt)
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

func parseDOCXFootnotes(data []byte, limit int) string {
	limit = min(limit, maxExtractedText)
	if limit <= 0 {
		return ""
	}
	x := newSafeXML(data)
	var out strings.Builder
	var cur strings.Builder
	curID := ""
	skip := false
	for out.Len() < limit {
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
				writeCappedUTF8(&cur, v, limit)
			}
		case xml.EndElement:
			if v.Name.Local == "footnote" {
				appendDOCXFootnote(&out, curID, skip, &cur, limit)
				curID, skip = "", false
			}
		}
	}
	return strings.TrimSpace(out.String())
}

func appendDOCXFootnote(out *strings.Builder, id string, skip bool, cur *strings.Builder, limit int) {
	txt := strings.TrimSpace(cur.String())
	cur.Reset()
	if id == "" || skip || txt == "" || out.Len() >= limit {
		return
	}
	if out.Len() > 0 {
		writeCappedUTF8(out, []byte("\n"), limit)
	}
	writeCappedUTF8(out, []byte(fmt.Sprintf("[%s] %s", id, txt)), limit)
}
