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
		if m, merr := a.readPart("meta-inf/manifest.xml"); merr == nil {
			if bytes.Contains(bytes.ToLower(m), []byte("encryption-data")) {
				return nil, ErrPasswordProtected
			}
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
	headingLvl int
	inText     bool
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
		if st.out.Len() > maxExtractedText {
			break
		}
	}
	return strings.TrimSpace(st.out.String()), nil
}

func (s *odtState) step(tok xml.Token) {
	switch v := tok.(type) {
	case xml.StartElement:
		s.start(v)
	case xml.EndElement:
		s.end(v)
	case xml.CharData:
		if s.inText {
			s.para.Write(v)
		}
	}
}

func (s *odtState) start(se xml.StartElement) {
	switch se.Name.Local {
	case "table":
		s.inTable, s.tableRows = true, 0
	case "table-row":
		s.rowCells = s.rowCells[:0]
	case "table-cell":
		s.inCell = true
		s.cellBuf.Reset()
	case "h":
		s.inText = true
		s.para.Reset()
		lvl, _ := strconv.Atoi(xmlAttr(se, "outline-level"))
		s.headingLvl = clampInt(lvl, 1, 6)
	case "p":
		s.inText = true
		s.para.Reset()
		s.headingLvl = 0
	case "s":
		if s.inText {
			n := odfRepeat(se, "c")
			s.para.WriteString(strings.Repeat(" ", min(n, 64)))
		}
	case "tab":
		if s.inText {
			s.para.WriteByte('\t')
		}
	case "line-break":
		if s.inText {
			s.para.WriteByte('\n')
		}
	}
}

func (s *odtState) end(se xml.EndElement) {
	switch se.Name.Local {
	case "h", "p":
		s.flushText()
		s.inText = false
	case "table-cell":
		s.rowCells = append(s.rowCells, strings.TrimSpace(s.cellBuf.String()))
		s.inCell = false
	case "table-row":
		if len(s.rowCells) > 0 {
			s.out.WriteString(formatPipeRow(s.rowCells) + "\n")
			if s.tableRows == 0 {
				s.out.WriteString("|" + strings.Repeat(" --- |", len(s.rowCells)) + "\n")
			}
			s.tableRows++
		}
	case "table":
		s.inTable = false
		s.out.WriteByte('\n')
	}
}

func (s *odtState) flushText() {
	txt := strings.TrimSpace(s.para.String())
	s.para.Reset()
	if txt == "" {
		return
	}
	if s.inCell {
		if s.cellBuf.Len() > 0 {
			s.cellBuf.WriteByte(' ')
		}
		s.cellBuf.WriteString(txt)
		return
	}
	if s.headingLvl > 0 {
		s.out.WriteString(strings.Repeat("#", s.headingLvl) + " " + txt + "\n\n")
		return
	}
	s.out.WriteString(txt + "\n\n")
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
	pages   []Page
	slide   strings.Builder
	notes   strings.Builder
	para    strings.Builder
	inSlide bool
	inNotes bool
	inText  bool
	name    string
}

func parseODPContent(data []byte) ([]Page, error) {
	x := newSafeXML(data)
	st := &odpState{}
	for {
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
	switch v := tok.(type) {
	case xml.StartElement:
		s.start(v)
	case xml.EndElement:
		s.end(v)
	case xml.CharData:
		if s.inText {
			s.para.Write(v)
		}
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
			s.inText = true
			s.para.Reset()
		}
	case "s":
		if s.inText {
			s.para.WriteString(strings.Repeat(" ", min(odfRepeat(se, "c"), 64)))
		}
	case "tab":
		if s.inText {
			s.para.WriteByte('\t')
		}
	case "line-break":
		if s.inText {
			s.para.WriteByte('\n')
		}
	}
}

func (s *odpState) end(se xml.EndElement) {
	switch se.Name.Local {
	case "h", "p":
		if txt := strings.TrimSpace(s.para.String()); txt != "" {
			if s.inNotes {
				s.notes.WriteString(txt + "\n")
			} else {
				s.slide.WriteString(txt + "\n")
			}
		}
		s.para.Reset()
		s.inText = false
	case "notes":
		s.inNotes = false
	case "page":
		if s.inSlide {
			s.finishSlide()
			s.inSlide = false
		}
	}
}

func (s *odpState) finishSlide() {
	n := len(s.pages) + 1
	header := fmt.Sprintf("## Slide %d", n)
	if s.name != "" {
		header += " - " + s.name
	}
	var sb strings.Builder
	sb.WriteString(header + "\n\n")
	sb.WriteString(strings.TrimSpace(s.slide.String()))
	if notes := strings.TrimSpace(s.notes.String()); notes != "" {
		sb.WriteString("\n\nSpeaker Notes:\n" + notes)
	}
	s.pages = append(s.pages, Page{N: n, Text: strings.TrimSpace(sb.String())})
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
