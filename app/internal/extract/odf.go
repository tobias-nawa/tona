// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package extract

import (
	"bytes"
	"encoding/xml"
	"errors"
	"fmt"
	"io"
	"strconv"
	"strings"
)

const maxODFRepeat = 1 << 20

func openODFContent(data []byte) ([]byte, error) {
	a, err := openSafeZip(data)
	if err != nil {
		return nil, err
	}
	if a.has("meta-inf/manifest.xml") {
		m, merr := a.readPart("meta-inf/manifest.xml")
		if isHardZipErr(merr) {
			return nil, merr
		}
		if merr == nil && bytes.Contains(bytes.ToLower(m), []byte("encryption-data")) {
			return nil, ErrPasswordProtected
		}
	}
	if !a.has("content.xml") {
		return nil, errors.New("not a valid OpenDocument file: content.xml is missing")
	}
	return a.readPart("content.xml")
}

func extractODT(data []byte) (*Result, error) {
	raw, err := openODFContent(data)
	if err != nil {
		return nil, err
	}
	text, err := parseODTContent(raw)
	if err != nil {
		return nil, err
	}
	return &Result{
		Category: CategoryOffice,
		Mime:     MimeOf(".odt"),
		Pages:    []Page{{N: 1, Text: clipText(text, maxExtractedText)}},
	}, nil
}

type odtState struct {
	out        strings.Builder
	para       strings.Builder
	cellBuf    strings.Builder
	rowCells   []string
	rowBytes   int
	headingLvl int
	inText     bool
	depth      int // open text:p and text:h elements; footnotes and text boxes nest them
	inTable    bool
	inCell     bool
	tableRows  int
}

func parseODTContent(data []byte) (string, error) {
	x := newSafeXML(data)
	st := &odtState{}
	for {
		tok, err := x.next()
		if errors.Is(err, io.EOF) {
			break
		}
		if err != nil {
			return "", fmt.Errorf("parse odt xml: %w", err)
		}
		st.step(tok)
		if st.out.Len() >= maxExtractedText {
			break
		}
	}
	return strings.TrimSpace(st.out.String()), nil
}

func (s *odtState) step(tok xml.Token) {
	if se, ok := tok.(xml.StartElement); ok {
		s.start(se)
	} else if ee, ok := tok.(xml.EndElement); ok {
		s.end(ee)
	} else if cd, ok := tok.(xml.CharData); ok && s.inText {
		writeCappedUTF8(&s.para, cd, maxExtractedText)
	}
}

func (s *odtState) start(se xml.StartElement) {
	switch se.Name.Local {
	case "table":
		s.inTable, s.tableRows = true, 0
	case "table-row":
		s.rowCells = s.rowCells[:0]
		s.rowBytes = 0
	case "table-cell":
		s.inCell = true
		s.cellBuf.Reset()
	case "h":
		s.openText()
		lvl, _ := strconv.Atoi(xmlAttr(se, "outline-level"))
		s.headingLvl = clampInt(lvl, 1, 6)
	case "p":
		s.openText()
		s.headingLvl = 0
	case "s", "tab", "line-break":
		if s.inText {
			appendODFInline(&s.para, se, maxExtractedText)
		}
	}
}

func (s *odtState) end(se xml.EndElement) {
	switch se.Name.Local {
	case "h", "p":
		s.flushText()
		s.depth = max(s.depth-1, 0)
		s.inText = s.depth > 0
	case "table-cell":
		if s.inCell {
			cell := strings.TrimSpace(s.cellBuf.String())
			if len(s.rowCells) < maxODSCols && s.rowBytes < maxExtractedText {
				rem := maxExtractedText - s.rowBytes
				cell = clipText(cell, rem)
				s.rowCells = append(s.rowCells, cell)
				s.rowBytes += len(cell)
			}
		}
		s.cellBuf.Reset()
		s.inCell = false
	case "table-row":
		if len(s.rowCells) > 0 {
			writeCappedUTF8(&s.out, []byte(formatPipeRow(s.rowCells)+"\n"), maxExtractedText)
			if s.tableRows == 0 {
				writeCappedUTF8(&s.out, []byte("|"+strings.Repeat(" --- |", len(s.rowCells))+"\n"), maxExtractedText)
			}
			s.tableRows++
		}
		s.rowCells = s.rowCells[:0]
		s.rowBytes = 0
	case "table":
		s.inTable = false
		writeCappedUTF8(&s.out, []byte("\n"), maxExtractedText)
	}
}

// openText starts a paragraph. A paragraph nested in another (footnote body, text box) first flushes the outer text
// written so far, so the text after the nested one is not lost.
func (s *odtState) openText() {
	if s.depth > 0 {
		s.flushText()
	}
	s.depth++
	s.inText = true
}

func (s *odtState) flushText() {
	txt := strings.TrimSpace(s.para.String())
	s.para.Reset()
	if txt == "" {
		return
	}
	if s.inCell {
		if s.cellBuf.Len() > 0 && s.cellBuf.Len() < maxExtractedText {
			s.cellBuf.WriteByte(' ')
		}
		writeCappedUTF8(&s.cellBuf, []byte(txt), maxExtractedText)
		return
	}
	if s.headingLvl > 0 {
		writeCappedUTF8(&s.out, []byte(strings.Repeat("#", s.headingLvl)+" "+txt+"\n\n"), maxExtractedText)
		return
	}
	writeCappedUTF8(&s.out, []byte(txt+"\n\n"), maxExtractedText)
}

func extractODP(data []byte) (*Result, error) {
	raw, err := openODFContent(data)
	if err != nil {
		return nil, err
	}
	pages, err := parseODPContent(raw)
	if err != nil {
		return nil, err
	}
	return &Result{
		Category: CategoryOffice,
		Mime:     MimeOf(".odp"),
		Pages:    pages,
	}, nil
}

type odpState struct {
	pages      []Page
	slide      strings.Builder
	notes      strings.Builder
	para       strings.Builder
	totalBytes int
	inSlide    bool
	inNotes    bool
	inText     bool
	depth      int // open text:p and text:h elements; text boxes nest them
	name       string
}

func parseODPContent(data []byte) ([]Page, error) {
	x := newSafeXML(data)
	st := &odpState{}
	for st.totalBytes < maxExtractedText && len(st.pages) < maxExtractedPages {
		tok, err := x.next()
		if errors.Is(err, io.EOF) {
			break
		}
		if err != nil {
			return nil, fmt.Errorf("parse odp xml: %w", err)
		}
		st.step(tok)
	}
	if len(st.pages) == 0 {
		return nil, errors.New("not a valid ODP file: no slides found")
	}
	return st.pages, nil
}

func (s *odpState) step(tok xml.Token) {
	if se, ok := tok.(xml.StartElement); ok {
		s.start(se)
	} else if ee, ok := tok.(xml.EndElement); ok {
		s.end(ee)
	} else if cd, ok := tok.(xml.CharData); ok && s.inText {
		writeCappedUTF8(&s.para, cd, maxExtractedText)
	}
}

func (s *odpState) start(se xml.StartElement) {
	switch se.Name.Local {
	case "page":
		s.inSlide = true
		s.name = strings.TrimSpace(xmlAttr(se, "name"))
		s.slide.Reset()
		s.notes.Reset()
	case "notes":
		if s.inSlide {
			s.inNotes = true
		}
	case "h", "p":
		if s.inSlide {
			if s.depth > 0 {
				s.flushPara()
			}
			s.depth++
			s.inText = true
		}
	case "s", "tab", "line-break":
		if s.inText {
			appendODFInline(&s.para, se, maxExtractedText)
		}
	}
}

func (s *odpState) end(se xml.EndElement) {
	switch se.Name.Local {
	case "h", "p":
		s.flushPara()
		s.depth = max(s.depth-1, 0)
		s.inText = s.depth > 0
	case "notes":
		s.inNotes = false
	case "page":
		if s.inSlide {
			s.finishSlide()
			s.inSlide = false
		}
	}
}

func (s *odpState) flushPara() {
	if txt := strings.TrimSpace(s.para.String()); txt != "" {
		dst := &s.slide
		if s.inNotes {
			dst = &s.notes
		}
		writeCappedUTF8(dst, []byte(txt), maxExtractedText)
		if dst.Len() < maxExtractedText {
			dst.WriteByte('\n')
		}
	}
	s.para.Reset()
}

func (s *odpState) finishSlide() {
	rem := maxExtractedText - s.totalBytes
	if rem <= 0 || len(s.pages) >= maxExtractedPages {
		return
	}
	n := len(s.pages) + 1
	header := fmt.Sprintf("## Slide %d", n)
	if s.name != "" {
		header += " - " + s.name
	}
	var sb strings.Builder
	writeCappedUTF8(&sb, []byte(header+"\n\n"), rem)
	writeCappedUTF8(&sb, []byte(strings.TrimSpace(s.slide.String())), rem)
	if notes := strings.TrimSpace(s.notes.String()); notes != "" {
		writeCappedUTF8(&sb, []byte("\n\nSpeaker Notes:\n"+notes), rem)
	}
	text := clipText(strings.TrimSpace(sb.String()), rem)
	s.totalBytes += len(text)
	s.pages = append(s.pages, Page{N: n, Text: text})
}

func appendODFInline(sb *strings.Builder, se xml.StartElement, limit int) {
	rem := limit - sb.Len()
	if rem <= 0 {
		return
	}
	switch se.Name.Local {
	case "s":
		sb.WriteString(strings.Repeat(" ", min(odfRepeat(se, "c"), 64, rem)))
	case "tab":
		sb.WriteByte('\t')
	case "line-break":
		sb.WriteByte('\n')
	}
}

func odfRepeat(se xml.StartElement, attrName string) int {
	n, err := strconv.Atoi(xmlAttr(se, attrName))
	if err != nil || n < 1 {
		return 1
	}
	return min(n, maxODFRepeat)
}

func clampInt(v, lo, hi int) int {
	if v < lo {
		return lo
	}
	if v > hi {
		return hi
	}
	return v
}
