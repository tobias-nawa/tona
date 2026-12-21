// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package extract

import (
	"encoding/xml"
	"sort"
	"strconv"
	"strings"
	"unicode"
)

const (
	maxStoryBytes = 8 << 10
	maxStoryLines = 256
)

// skipDOCXFallback tracks the depth inside an mc:Fallback element and reports whether tok lies in it: a drawing or
// text box is stored twice, as Choice and as Fallback, and only the Choice is read.
func skipDOCXFallback(tok xml.Token, depth *int) bool {
	switch v := tok.(type) {
	case xml.StartElement:
		if *depth > 0 || v.Name.Local == "Fallback" {
			*depth++
			return true
		}
	case xml.EndElement:
		if *depth > 0 {
			*depth--
			return true
		}
	}
	return false
}

// docxStoryText joins the lines of the header (or footer) parts of a DOCX once: Word keeps one part for the first
// page, one for even pages and one for the rest, and most documents repeat the same text in them. Lines without a
// letter (page numbers) are dropped.
func docxStoryText(a *safeArchive, prefix string) (string, error) {
	type numbered struct {
		n    int
		name string
	}
	var parts []numbered
	for _, name := range a.Names() {
		if !strings.HasPrefix(name, prefix) || !strings.HasSuffix(name, ".xml") {
			continue
		}
		if n, err := strconv.Atoi(strings.TrimSuffix(strings.TrimPrefix(name, prefix), ".xml")); err == nil {
			parts = append(parts, numbered{n, name})
		}
	}
	sort.Slice(parts, func(i, j int) bool { return parts[i].n < parts[j].n })
	seen := map[string]bool{}
	var lines []string
	for _, part := range parts {
		raw, err := a.readPart(part.name)
		if err != nil {
			if isHardZipErr(err) {
				return "", err
			}
			continue
		}
		pages, err := parseDOCXDocument(raw)
		if err != nil {
			continue
		}
		for _, pg := range pages {
			for _, line := range strings.SplitN(pg.Text, "\n", maxStoryLines) {
				line = strings.TrimSpace(line)
				if line == "" || seen[line] || !strings.ContainsFunc(line, unicode.IsLetter) {
					continue
				}
				seen[line] = true
				lines = append(lines, line)
			}
		}
	}
	return strings.Join(lines, "\n"), nil
}

// addDOCXHeaderFooter puts the header text before the first page and the footer text after the last page.
func addDOCXHeaderFooter(a *safeArchive, pages []Page) error {
	if len(pages) == 0 {
		return nil
	}
	header, err := docxStoryText(a, "word/header")
	if err != nil {
		return err
	}
	footer, err := docxStoryText(a, "word/footer")
	if err != nil {
		return err
	}
	// A header or footer is a few lines; the cap keeps a crafted one from using the text budget.
	header, footer = clipText(header, maxStoryBytes), clipText(footer, maxStoryBytes)
	if header != "" {
		pages[0].Text = strings.TrimSpace(clipText(header+"\n\n"+pages[0].Text, len(pages[0].Text)+len(header)+2))
	}
	if footer != "" {
		last := &pages[len(pages)-1]
		last.Text = strings.TrimSpace(clipText(last.Text+"\n\n"+footer, len(last.Text)+len(footer)+2))
	}
	return nil
}
