// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package office

import (
	"bytes"
	"encoding/xml"
	"errors"
	"fmt"
	"io"
	"path"
	"sort"
	"strconv"
	"strings"
	"unicode/utf8"

	"github.com/tobias-nawa/tona/parse/internal/doc"
)

// ParseDOCX extracts paragraphs, tables, and footnotes from a Word .docx file.
func ParseDOCX(data []byte) (*doc.Result, error) {
	a, err := openArchive(data)
	if err != nil {
		return nil, err
	}
	if !a.has("word/document.xml") {
		return nil, errors.New("not a DOCX file: word/document.xml is missing")
	}
	raw, err := a.read("word/document.xml")
	if err != nil {
		return nil, err
	}
	text, err := collectXMLText(raw, "p", "t")
	if err != nil {
		return nil, err
	}
	if a.has("word/footnotes.xml") {
		fn, ferr := a.read("word/footnotes.xml")
		if isHardArchiveErr(ferr) {
			return nil, ferr
		}
		if ferr == nil {
			if fnTxt, _ := collectXMLText(fn, "p", "t"); fnTxt != "" {
				text = strings.TrimSpace(text) + "\n\nFootnotes:\n" + fnTxt
			}
		}
	}
	return singlePageResult("docx", text), nil
}

// ParsePPTX extracts ordered slides and speaker notes from a PowerPoint .pptx file.
func ParsePPTX(data []byte) (*doc.Result, error) {
	a, err := openArchive(data)
	if err != nil {
		return nil, err
	}
	slides := numberedParts(a.names, "ppt/slides/slide", ".xml")
	if len(slides) == 0 {
		return nil, errors.New("not a PPTX file: no slides found")
	}
	res := &doc.Result{Kind: "pptx"}
	budget := &doc.Budget{}
	for i, sl := range slides {
		raw, err := a.read(sl.name)
		if err != nil {
			return nil, err
		}
		txt, err := collectXMLText(raw, "p", "t")
		if err != nil {
			return nil, err
		}
		notes, err := readPPTXNotes(a, sl)
		if err != nil {
			return nil, err
		}
		if notes != "" {
			txt = strings.TrimSpace(txt) + "\n\nSpeaker Notes:\n" + notes
		}
		pageText := strings.TrimSpace(txt)
		if err := budget.Page(pageText); err != nil {
			res.Truncated = true
			break
		}
		res.Pages = append(res.Pages, doc.Page{N: i + 1, Text: pageText})
	}
	return res, nil
}

// ParseODT extracts text from a LibreOffice Writer .odt file.
func ParseODT(data []byte) (*doc.Result, error) {
	raw, err := openODF(data)
	if err != nil {
		return nil, err
	}
	txt, err := collectODFText(raw)
	if err != nil {
		return nil, err
	}
	return singlePageResult("odt", txt), nil
}

// maxODPSlides caps the number of slides extracted from one ODP presentation so empty
// <draw:page/> elements cannot grow the Pages slice without bound.
const maxODPSlides = 10_000

// ParseODP extracts slides and speaker notes from a LibreOffice Impress .odp file.
func ParseODP(data []byte) (*doc.Result, error) {
	raw, err := openODF(data)
	if err != nil {
		return nil, err
	}
	st := &odpCollector{res: &doc.Result{Kind: "odp"}, budget: &doc.Budget{}}
	x := newXMLStream(raw)
	for {
		tok, err := x.next()
		if errors.Is(err, io.EOF) {
			break
		}
		if err != nil {
			return nil, err
		}
		if st.step(tok) {
			return st.res, nil
		}
	}
	if len(st.res.Pages) == 0 {
		return nil, errors.New("not an ODP file: no slides found")
	}
	return st.res, nil
}

type odpCollector struct {
	res     *doc.Result
	budget  *doc.Budget
	cur     strings.Builder
	inSlide bool
	depth   paraDepth
}

func (c *odpCollector) step(tok xml.Token) bool {
	switch v := tok.(type) {
	case xml.StartElement:
		if v.Name.Local == "page" {
			c.inSlide = true
			c.cur.Reset()
		} else if c.inSlide && (v.Name.Local == "p" || v.Name.Local == "h") {
			c.depth.open(c.flush)
		} else if c.depth.n > 0 {
			writeBoundedBuilder(&c.cur, []byte(inlineBreak(v)), doc.MaxCellBytes)
		}
	case xml.CharData:
		if c.depth.n > 0 {
			writeBoundedBuilder(&c.cur, v, doc.MaxCellBytes)
		}
	case xml.EndElement:
		return c.onEnd(v.Name.Local)
	}
	return false
}

// flush ends the current line; the slide text is trimmed once at the end of the slide.
func (c *odpCollector) flush() {
	if strings.TrimSpace(lastLine(c.cur.String())) != "" {
		c.cur.WriteByte('\n')
	}
}

func lastLine(s string) string {
	return s[strings.LastIndexByte(s, '\n')+1:]
}

func (c *odpCollector) onEnd(local string) bool {
	if c.depth.n > 0 && (local == "p" || local == "h") {
		c.flush()
		c.depth.close()
		return false
	}
	if local != "page" || !c.inSlide {
		return false
	}
	c.inSlide = false
	if len(c.res.Pages) >= maxODPSlides {
		c.res.Truncated = true
		return true
	}
	t := strings.TrimSpace(c.cur.String())
	if err := c.budget.Page(t); err != nil {
		c.res.Truncated = true
		return true
	}
	c.res.Pages = append(c.res.Pages, doc.Page{N: len(c.res.Pages) + 1, Text: t})
	return false
}

func openODF(data []byte) ([]byte, error) {
	a, err := openArchive(data)
	if err != nil {
		return nil, err
	}
	if a.has("meta-inf/manifest.xml") {
		m, merr := a.read("meta-inf/manifest.xml")
		if isHardArchiveErr(merr) {
			return nil, merr
		}
		if merr == nil && bytes.Contains(bytes.ToLower(m), []byte("encryption-data")) {
			return nil, errPassword
		}
	}
	if !a.has("content.xml") {
		return nil, errors.New("not an OpenDocument file: content.xml is missing")
	}
	return a.read("content.xml")
}

// inlineBreak returns the text for a line break or tab element, so words on both sides do not merge. DOCX and PPTX
// use br, cr, and tab; ODF uses line-break, tab, and s (with a repeat count c).
func inlineBreak(se xml.StartElement) string {
	switch se.Name.Local {
	case "br", "cr", "line-break":
		return "\n"
	case "tab":
		return "\t"
	case "s":
		n := 1
		for _, a := range se.Attr {
			if a.Name.Local == "c" {
				if v, err := strconv.Atoi(a.Value); err == nil && v > 0 {
					n = min(v, 64)
				}
			}
		}
		return strings.Repeat(" ", n)
	}
	return ""
}

// paraDepth tracks nested ODF paragraphs. A footnote body or text box holds a text:p inside another text:p; the outer
// text written so far is flushed when the inner one opens, so the text after the inner one is kept.
type paraDepth struct{ n int }

func (d *paraDepth) open(flush func()) {
	if d.n > 0 {
		flush()
	}
	d.n++
}

func (d *paraDepth) close() bool {
	d.n = max(d.n-1, 0)
	return d.n > 0
}

// collectXMLText joins the text of OOXML paragraphs (blockTag) from their text runs (textTag). Line breaks and tabs
// inside a paragraph become "\n" and "\t"; the elements sit between runs, so they only count inside a paragraph.
func collectXMLText(data []byte, blockTag, textTag string) (string, error) {
	x := newXMLStream(data)
	var out, cur strings.Builder
	inText := false
	for {
		tok, err := x.next()
		if errors.Is(err, io.EOF) {
			break
		}
		if err != nil {
			return "", err
		}
		switch v := tok.(type) {
		case xml.StartElement:
			if v.Name.Local == textTag {
				inText = true
			} else {
				writeBoundedBuilder(&cur, []byte(inlineBreak(v)), doc.MaxCellBytes)
			}
		case xml.CharData:
			if inText {
				writeBoundedBuilder(&cur, v, doc.MaxCellBytes)
			}
		case xml.EndElement:
			if v.Name.Local == textTag {
				inText = false
			} else if v.Name.Local == blockTag {
				if t := strings.TrimSpace(cur.String()); t != "" {
					out.WriteString(t + "\n")
				}
				cur.Reset()
			}
		}
		if out.Len() > doc.MaxText {
			break
		}
	}
	return strings.TrimSpace(out.String()), nil
}

func collectODFText(data []byte) (string, error) {
	x := newXMLStream(data)
	var out, cur strings.Builder
	var depth paraDepth
	flush := func() {
		if t := strings.TrimSpace(cur.String()); t != "" {
			out.WriteString(t + "\n")
		}
		cur.Reset()
	}
	for {
		tok, err := x.next()
		if errors.Is(err, io.EOF) {
			break
		}
		if err != nil {
			return "", err
		}
		switch v := tok.(type) {
		case xml.StartElement:
			if v.Name.Local == "p" || v.Name.Local == "h" {
				depth.open(flush)
			} else if depth.n > 0 {
				writeBoundedBuilder(&cur, []byte(inlineBreak(v)), doc.MaxCellBytes)
			}
		case xml.CharData:
			if depth.n > 0 {
				writeBoundedBuilder(&cur, v, doc.MaxCellBytes)
			}
		case xml.EndElement:
			if v.Name.Local == "p" || v.Name.Local == "h" {
				flush()
				depth.close()
			}
		}
		if out.Len() > doc.MaxText {
			break
		}
	}
	return strings.TrimSpace(out.String()), nil
}

type numPart struct {
	num  int
	name string
}

func numberedParts(names []string, prefix, suffix string) []numPart {
	var out []numPart
	for _, n := range names {
		if !strings.HasPrefix(n, prefix) || !strings.HasSuffix(n, suffix) {
			continue
		}
		mid := strings.TrimSuffix(strings.TrimPrefix(n, prefix), suffix)
		if idx, err := strconv.Atoi(mid); err == nil {
			out = append(out, numPart{num: idx, name: n})
		}
	}
	sort.Slice(out, func(i, j int) bool { return out[i].num < out[j].num })
	return out
}

// maxSlideRels caps the number of Relationship elements inspected per slide .rels file.
const maxSlideRels = 256

func readPPTXNotes(a *archive, sl numPart) (string, error) {
	rel := path.Join("ppt/slides/_rels", path.Base(sl.name)+".rels")
	if a.has(rel) {
		txt, err := readPPTXNotesFromRel(a, sl, rel)
		if err != nil || txt != "" {
			return txt, err
		}
	}
	fb := fmt.Sprintf("ppt/notesSlides/notesSlide%d.xml", sl.num)
	if !a.has(fb) {
		return "", nil
	}
	nb, err := a.read(fb)
	if err != nil {
		if isHardArchiveErr(err) {
			return "", err
		}
		return "", nil
	}
	txt, err := collectXMLText(nb, "p", "t")
	if err != nil {
		return "", nil
	}
	return txt, nil
}

func readPPTXNotesFromRel(a *archive, sl numPart, rel string) (string, error) {
	rb, err := a.read(rel)
	if err != nil {
		if isHardArchiveErr(err) {
			return "", err
		}
		return "", nil
	}
	x := newXMLStream(rb)
	for seen := 0; seen < maxSlideRels; {
		tok, err := x.next()
		if err != nil {
			return "", nil
		}
		se, ok := tok.(xml.StartElement)
		if !ok || se.Name.Local != "Relationship" {
			continue
		}
		seen++
		if !strings.Contains(strings.ToLower(attr(se, "Type")), "notesslide") {
			continue
		}
		target := resolveRel(sl.name, attr(se, "Target"))
		if !a.has(target) {
			continue
		}
		nb, rerr := a.read(target)
		if rerr != nil {
			if isHardArchiveErr(rerr) {
				return "", rerr
			}
			return "", nil
		}
		if txt, perr := collectXMLText(nb, "p", "t"); perr == nil && txt != "" {
			return txt, nil
		}
		return "", nil
	}
	return "", nil
}

func singlePageResult(kind, text string) *doc.Result {
	text = strings.TrimSpace(text)
	res := &doc.Result{Kind: kind}
	budget := &doc.Budget{}
	if len(text) > doc.MaxText {
		text = clipUTF8(text, doc.MaxText)
		res.Truncated = true
	}
	if len(text) <= doc.MaxCellBytes {
		res.Pages = []doc.Page{{N: 1, Text: text}}
		return res
	}
	for len(text) > 0 {
		chunk := text
		if len(chunk) > doc.MaxCellBytes {
			cut := len(clipUTF8(chunk, doc.MaxCellBytes))
			if cut == 0 {
				cut = doc.MaxCellBytes
			}
			if nl := strings.LastIndexByte(chunk[:cut], '\n'); nl > doc.MaxCellBytes/2 {
				cut = nl + 1
			}
			chunk = chunk[:cut]
		}
		pageText := strings.TrimSpace(chunk)
		if err := budget.Page(pageText); err != nil {
			res.Truncated = true
			break
		}
		res.Pages = append(res.Pages, doc.Page{N: len(res.Pages) + 1, Text: pageText})
		text = text[len(chunk):]
	}
	return res
}

func writeBoundedBuilder(sb *strings.Builder, data []byte, limit int) {
	rem := limit - sb.Len()
	if rem <= 0 {
		return
	}
	if len(data) > rem {
		cut := rem
		for cut > 0 && !utf8.RuneStart(data[cut]) {
			cut--
		}
		if cut == 0 {
			return
		}
		data = data[:cut]
	}
	sb.Write(data)
}

func clipUTF8(s string, maxBytes int) string {
	if len(s) <= maxBytes {
		return s
	}
	cut := maxBytes
	for cut > 0 && s[cut]&0xC0 == 0x80 {
		cut--
	}
	return s[:cut]
}
