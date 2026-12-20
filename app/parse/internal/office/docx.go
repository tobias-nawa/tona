// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package office

import (
	"errors"
	"strings"
	"unicode"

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
	// The sender, the document kind and the page title often stand only in the header or footer.
	headers, err := docxStoryText(a, "word/header")
	if err != nil {
		return nil, err
	}
	footers, err := docxStoryText(a, "word/footer")
	if err != nil {
		return nil, err
	}
	text = strings.TrimSpace(strings.Join(nonEmpty(headers, text, footers), "\n"))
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

func nonEmpty(parts ...string) []string {
	var out []string
	for _, p := range parts {
		if strings.TrimSpace(p) != "" {
			out = append(out, strings.TrimSpace(p))
		}
	}
	return out
}

// docxStoryText joins the lines of the header (or footer) parts of a DOCX once: Word keeps one part for the first
// page, one for even pages and one for the rest, and most documents repeat the same text in them. Lines without a
// letter (page numbers) are dropped.
func docxStoryText(a *archive, prefix string) (string, error) {
	seen := map[string]bool{}
	var lines []string
	for _, part := range numberedParts(a.names, prefix, ".xml") {
		raw, err := a.read(part.name)
		if err != nil {
			if isHardArchiveErr(err) {
				return "", err
			}
			continue
		}
		txt, err := collectXMLText(raw, "p", "t")
		if err != nil {
			continue
		}
		for _, line := range strings.SplitN(txt, "\n", 256) {
			line = strings.TrimSpace(line)
			if line == "" || seen[line] || !strings.ContainsFunc(line, unicode.IsLetter) {
				continue
			}
			seen[line] = true
			lines = append(lines, line)
		}
	}
	return strings.Join(lines, "\n"), nil
}
