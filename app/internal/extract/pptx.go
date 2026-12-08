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
	pages := make([]Page, 0, len(slides))
	for i, sl := range slides {
		slideBytes, err := a.readPart(sl.name)
		if err != nil {
			return nil, err
		}
		text, err := parseDrawingMLText(slideBytes)
		if err != nil {
			return nil, fmt.Errorf("slide %d: %w", sl.num, err)
		}
		notes := readSlideNotes(a, sl)
		var sb strings.Builder
		fmt.Fprintf(&sb, "## Slide %d\n\n%s", i+1, text)
		if notes != "" {
			sb.WriteString("\n\nSpeaker Notes:\n")
			sb.WriteString(notes)
		}
		pages = append(pages, Page{N: i + 1, Text: strings.TrimSpace(sb.String())})
	}
	return &Result{
		Category: CategoryOffice,
		Mime:     MimeOf(".pptx"),
		Pages:    pages,
	}, nil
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

func readSlideNotes(a *safeArchive, sl numberedPart) string {
	relPath := path.Join("ppt/slides/_rels", path.Base(sl.name)+".rels")
	if a.has(relPath) {
		if relBytes, err := a.readPart(relPath); err == nil {
			if target := findNotesTarget(relBytes); target != "" {
				resolved := resolveZipRel(sl.name, target)
				if nb, err := a.readPart(resolved); err == nil {
					if txt, err := parseDrawingMLText(nb); err == nil {
						return txt
					}
				}
			}
		}
	}
	fallback := fmt.Sprintf("ppt/notesSlides/notesSlide%d.xml", sl.num)
	if a.has(fallback) {
		if nb, err := a.readPart(fallback); err == nil {
			if txt, err := parseDrawingMLText(nb); err == nil {
				return txt
			}
		}
	}
	return ""
}

func findNotesTarget(relBytes []byte) string {
	x := newSafeXML(relBytes)
	for {
		tok, err := x.next()
		if err != nil {
			return ""
		}
		se, ok := tok.(xml.StartElement)
		if !ok || se.Name.Local != "Relationship" {
			continue
		}
		if strings.Contains(strings.ToLower(xmlAttr(se, "Type")), "notesslide") {
			return xmlAttr(se, "Target")
		}
	}
}

type drawingMLParser struct {
	out       strings.Builder
	para      strings.Builder
	cellBuf   strings.Builder
	rowCells  []string
	inT       bool
	inCell    bool
	tableRows int
}

func parseDrawingMLText(data []byte) (string, error) {
	x := newSafeXML(data)
	p := &drawingMLParser{}
	for {
		tok, err := x.next()
		if errors.Is(err, io.EOF) {
			break
		}
		if err != nil {
			return "", err
		}
		p.step(tok)
		if p.out.Len() > maxExtractedText {
			break
		}
	}
	return strings.TrimSpace(p.out.String()), nil
}

func (p *drawingMLParser) step(tok xml.Token) {
	switch v := tok.(type) {
	case xml.StartElement:
		p.start(v)
	case xml.CharData:
		if p.inT {
			p.para.Write(v)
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
	case "tc":
		p.inCell = true
		p.cellBuf.Reset()
	case "p":
		p.para.Reset()
	case "t":
		p.inT = true
	case "br":
		p.para.WriteByte('\n')
	}
}

func (p *drawingMLParser) end(se xml.EndElement) {
	switch se.Name.Local {
	case "t":
		p.inT = false
	case "p":
		flushDrawingPara(&p.out, &p.cellBuf, &p.para, p.inCell)
	case "tc":
		p.rowCells = append(p.rowCells, strings.TrimSpace(p.cellBuf.String()))
		p.inCell = false
	case "tr":
		writeDrawingRow(&p.out, p.rowCells, &p.tableRows)
	case "tbl":
		p.out.WriteByte('\n')
	}
}

func flushDrawingPara(out, cellBuf, para *strings.Builder, inCell bool) {
	txt := strings.TrimSpace(para.String())
	para.Reset()
	if txt == "" {
		return
	}
	if inCell {
		if cellBuf.Len() > 0 {
			cellBuf.WriteByte(' ')
		}
		cellBuf.WriteString(txt)
		return
	}
	out.WriteString(txt + "\n")
}

func writeDrawingRow(out *strings.Builder, cells []string, tableRows *int) {
	if len(cells) == 0 {
		return
	}
	out.WriteString(formatPipeRow(cells) + "\n")
	if *tableRows == 0 {
		out.WriteString("|" + strings.Repeat(" --- |", len(cells)) + "\n")
	}
	*tableRows++
}
