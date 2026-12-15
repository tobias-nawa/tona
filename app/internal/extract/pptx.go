// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package extract

import (
	"encoding/xml"
	"errors"
	"fmt"
	"io"
	"path"
	"sort"
	"strconv"
	"strings"
)

type numberedPart struct {
	num  int
	name string
}

func extractPPTX(data []byte) (*Result, error) {
	a, err := openSafeZip(data)
	if err != nil {
		return nil, err
	}
	slides := findNumberedParts(a.names, "ppt/slides/slide", ".xml")
	if len(slides) == 0 {
		return nil, errors.New("not a valid PPTX file: no slides found")
	}
	totalBytes := 0
	pages := make([]Page, 0, min(len(slides), maxExtractedPages))
	for i, sl := range slides {
		if totalBytes >= maxExtractedText || len(pages) >= maxExtractedPages {
			break
		}
		rem := maxExtractedText - totalBytes
		pageText, err := extractPPTXSlide(a, sl, i+1, rem)
		if err != nil {
			return nil, err
		}
		totalBytes += len(pageText)
		pages = append(pages, Page{N: i + 1, Text: pageText})
	}
	return &Result{
		Category: CategoryOffice,
		Mime:     MimeOf(".pptx"),
		Pages:    pages,
	}, nil
}

func extractPPTXSlide(a *safeArchive, sl numberedPart, num, limit int) (string, error) {
	slideBytes, err := a.readPart(sl.name)
	if err != nil {
		return "", err
	}
	text, err := parseDrawingMLTextLimit(slideBytes, limit)
	if err != nil {
		return "", fmt.Errorf("slide %d: %w", sl.num, err)
	}
	var sb strings.Builder
	writeCappedUTF8(&sb, []byte(fmt.Sprintf("## Slide %d\n\n", num)), limit)
	writeCappedUTF8(&sb, []byte(text), limit)
	const notesHeader = "\n\nSpeaker Notes:\n"
	if notesRem := limit - sb.Len() - len(notesHeader); notesRem > 0 {
		notes, err := readSlideNotes(a, sl, notesRem)
		if err != nil {
			return "", err
		}
		if notes != "" {
			writeCappedUTF8(&sb, []byte(notesHeader), limit)
			writeCappedUTF8(&sb, []byte(notes), limit)
		}
	}
	return strings.TrimSpace(clipText(sb.String(), limit)), nil
}

func findNumberedParts(names []string, prefix, suffix string) []numberedPart {
	var out []numberedPart
	for _, name := range names {
		if !strings.HasPrefix(name, prefix) || !strings.HasSuffix(name, suffix) {
			continue
		}
		mid := strings.TrimSuffix(strings.TrimPrefix(name, prefix), suffix)
		if strings.Contains(mid, "/") {
			continue
		}
		n, err := strconv.Atoi(mid)
		if err != nil {
			continue
		}
		out = append(out, numberedPart{num: n, name: name})
	}
	sort.Slice(out, func(i, j int) bool { return out[i].num < out[j].num })
	return out
}

// maxSlideRels caps the number of Relationship elements inspected per slide .rels file.
const maxSlideRels = 256

func readSlideNotes(a *safeArchive, sl numberedPart, limit int) (string, error) {
	relPath := path.Join("ppt/slides/_rels", path.Base(sl.name)+".rels")
	if a.has(relPath) {
		txt, err := readSlideNotesFromRel(a, sl, relPath, limit)
		if err != nil || txt != "" {
			return txt, err
		}
	}
	fallback := fmt.Sprintf("ppt/notesSlides/notesSlide%d.xml", sl.num)
	if !a.has(fallback) {
		return "", nil
	}
	nb, err := a.readPart(fallback)
	if err != nil {
		if isHardZipErr(err) {
			return "", err
		}
		return "", nil
	}
	txt, err := parseDrawingMLTextLimit(nb, limit)
	if err != nil {
		return "", nil
	}
	return txt, nil
}

func readSlideNotesFromRel(a *safeArchive, sl numberedPart, relPath string, limit int) (string, error) {
	relBytes, err := a.readPart(relPath)
	if err != nil {
		if isHardZipErr(err) {
			return "", err
		}
		return "", nil
	}
	target := findNotesTarget(relBytes)
	if target == "" {
		return "", nil
	}
	resolved := resolveZipRel(sl.name, target)
	if !a.has(resolved) {
		return "", nil
	}
	nb, err := a.readPart(resolved)
	if err != nil {
		if isHardZipErr(err) {
			return "", err
		}
		return "", nil
	}
	txt, err := parseDrawingMLTextLimit(nb, limit)
	if err != nil {
		return "", nil
	}
	return txt, nil
}

func findNotesTarget(relBytes []byte) string {
	x := newSafeXML(relBytes)
	for seen := 0; seen < maxSlideRels; {
		tok, err := x.next()
		if err != nil {
			return ""
		}
		se, ok := tok.(xml.StartElement)
		if !ok || se.Name.Local != "Relationship" {
			continue
		}
		seen++
		if strings.Contains(strings.ToLower(xmlAttr(se, "Type")), "notesslide") {
			return xmlAttr(se, "Target")
		}
	}
	return ""
}

type drawingMLParser struct {
	out       strings.Builder
	para      strings.Builder
	cellBuf   strings.Builder
	rowCells  []string
	rowBytes  int
	limit     int
	inT       bool
	inCell    bool
	tableRows int
}

func parseDrawingMLText(data []byte) (string, error) {
	return parseDrawingMLTextLimit(data, maxExtractedText)
}

func parseDrawingMLTextLimit(data []byte, limit int) (string, error) {
	limit = min(limit, maxExtractedText)
	if limit <= 0 {
		return "", nil
	}
	x := newSafeXML(data)
	p := &drawingMLParser{limit: limit}
	for p.out.Len() < p.limit {
		tok, err := x.next()
		if errors.Is(err, io.EOF) {
			break
		}
		if err != nil {
			return "", err
		}
		p.step(tok)
	}
	return strings.TrimSpace(clipText(p.out.String(), p.limit)), nil
}

func (p *drawingMLParser) step(tok xml.Token) {
	switch v := tok.(type) {
	case xml.StartElement:
		p.start(v)
	case xml.CharData:
		if p.inT {
			writeCappedUTF8(&p.para, v, p.limit)
		}
	case xml.EndElement:
		p.end(v)
	}
}

func (p *drawingMLParser) start(se xml.StartElement) {
	switch se.Name.Local {
	case "tbl":
		p.tableRows = 0
	case "tr":
		p.rowCells = p.rowCells[:0]
		p.rowBytes = 0
	case "tc":
		p.inCell = true
		p.cellBuf.Reset()
	case "p":
		p.para.Reset()
	case "t":
		p.inT = true
	case "br":
		writeCappedUTF8(&p.para, []byte("\n"), p.limit)
	}
}

func (p *drawingMLParser) end(se xml.EndElement) {
	switch se.Name.Local {
	case "t":
		p.inT = false
	case "p":
		flushDrawingPara(&p.out, &p.cellBuf, &p.para, p.inCell, p.limit)
	case "tc":
		if p.inCell {
			cell := strings.TrimSpace(p.cellBuf.String())
			if len(p.rowCells) < maxODSCols && p.rowBytes < p.limit {
				cell = clipText(cell, p.limit-p.rowBytes)
				p.rowCells = append(p.rowCells, cell)
				p.rowBytes += len(cell)
			}
		}
		p.cellBuf.Reset()
		p.inCell = false
	case "tr":
		writeDrawingRow(&p.out, p.rowCells, &p.tableRows, p.limit)
		p.rowCells = p.rowCells[:0]
		p.rowBytes = 0
	case "tbl":
		writeCappedUTF8(&p.out, []byte("\n"), p.limit)
	}
}

func flushDrawingPara(out, cellBuf, para *strings.Builder, inCell bool, limit int) {
	txt := strings.TrimSpace(para.String())
	para.Reset()
	if txt == "" {
		return
	}
	if inCell {
		if cellBuf.Len() > 0 && cellBuf.Len() < limit {
			cellBuf.WriteByte(' ')
		}
		writeCappedUTF8(cellBuf, []byte(txt), limit)
		return
	}
	writeCappedUTF8(out, []byte(txt), limit)
	writeCappedUTF8(out, []byte("\n"), limit)
}

func writeDrawingRow(out *strings.Builder, cells []string, tableRows *int, limit int) {
	if len(cells) == 0 {
		return
	}
	writeCappedUTF8(out, []byte(formatPipeRow(cells)+"\n"), limit)
	if *tableRows == 0 {
		writeCappedUTF8(out, []byte("|"+strings.Repeat(" --- |", len(cells))+"\n"), limit)
	}
	*tableRows++
}
