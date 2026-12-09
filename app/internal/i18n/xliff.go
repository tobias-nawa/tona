// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Package i18n parses OASIS XLIFF 2.0 catalogs with stdlib encoding/xml and resolves UI strings with English fallback.
package i18n

import (
	"bytes"
	"encoding/xml"
	"errors"
	"fmt"
	"io"
	"regexp"
	"sort"
	"strings"
)

// Namespace is the OASIS XLIFF 2.0 XML namespace URI.
const Namespace = "urn:oasis:names:tc:xliff:document:2.0"

// placeholderRe matches named interpolation tokens like {count} or {version}.
var placeholderRe = regexp.MustCompile(`\{([a-zA-Z0-9_]+)\}`)

// Document represents a parsed XLIFF 2.0 file.
type Document struct {
	Version    string
	SrcLang    string
	TrgLang    string
	FileID     string
	LocaleName string
	NativeName string
	Units      []Unit
}

// Unit is one translatable message with its context note and segment text.
type Unit struct {
	ID      string
	Context string
	Source  string
	Target  string
}

type xmlXliff struct {
	XMLName xml.Name  `xml:"xliff"`
	Version string    `xml:"version,attr"`
	SrcLang string    `xml:"srcLang,attr"`
	TrgLang string    `xml:"trgLang,attr"`
	Files   []xmlFile `xml:"file"`
}

type xmlFile struct {
	ID     string     `xml:"id,attr"`
	Notes  []xmlNote  `xml:"notes>note"`
	Units  []xmlUnit  `xml:"unit"`
	Groups []xmlGroup `xml:"group"`
}

type xmlGroup struct {
	ID     string     `xml:"id,attr"`
	Units  []xmlUnit  `xml:"unit"`
	Groups []xmlGroup `xml:"group"`
}

type xmlUnit struct {
	ID       string       `xml:"id,attr"`
	Notes    []xmlNote    `xml:"notes>note"`
	Segments []xmlSegment `xml:"segment"`
}

type xmlNote struct {
	Category string `xml:"category,attr"`
	Text     string `xml:",chardata"`
}

type xmlSegment struct {
	Source string `xml:"source"`
	Target string `xml:"target"`
}

// ParseXLIFF decodes and validates an OASIS XLIFF 2.0 document using only stdlib encoding/xml.
func ParseXLIFF(data []byte) (*Document, error) {
	dec := xml.NewDecoder(bytes.NewReader(data))
	var raw xmlXliff
	if err := dec.Decode(&raw); err != nil {
		return nil, fmt.Errorf("xliff xml: %w", err)
	}
	if err := ensureEOF(dec); err != nil {
		return nil, err
	}
	if raw.XMLName.Space != Namespace {
		return nil, fmt.Errorf("xliff namespace %q, want %q", raw.XMLName.Space, Namespace)
	}
	if strings.TrimSpace(raw.Version) != "2.0" {
		return nil, fmt.Errorf("xliff version %q, want 2.0", raw.Version)
	}
	src := strings.TrimSpace(raw.SrcLang)
	if src == "" {
		return nil, errors.New("xliff missing srcLang attribute")
	}
	if len(raw.Files) == 0 {
		return nil, errors.New("xliff missing <file> element")
	}
	doc := &Document{
		Version: strings.TrimSpace(raw.Version),
		SrcLang: src,
		TrgLang: strings.TrimSpace(raw.TrgLang),
		FileID:  strings.TrimSpace(raw.Files[0].ID),
	}
	seen := make(map[string]bool)
	for _, f := range raw.Files {
		applyFileNotes(doc, f.Notes)
		if err := collectUnits(doc, seen, f.Units, f.Groups); err != nil {
			return nil, err
		}
	}
	return doc, nil
}

func ensureEOF(dec *xml.Decoder) error {
	for {
		tok, err := dec.Token()
		if errors.Is(err, io.EOF) {
			return nil
		}
		if err != nil {
			return fmt.Errorf("xliff trailing xml: %w", err)
		}
		switch t := tok.(type) {
		case xml.CharData:
			if strings.TrimSpace(string(t)) != "" {
				return errors.New("xliff unexpected trailing character data")
			}
		case xml.Comment, xml.ProcInst:
			continue
		default:
			return errors.New("xliff unexpected trailing XML token")
		}
	}
}

func applyFileNotes(doc *Document, notes []xmlNote) {
	for _, n := range notes {
		text := strings.TrimSpace(n.Text)
		if text == "" {
			continue
		}
		switch strings.ToLower(strings.TrimSpace(n.Category)) {
		case "locale-name":
			if doc.LocaleName == "" {
				doc.LocaleName = text
			}
		case "locale-native-name":
			if doc.NativeName == "" {
				doc.NativeName = text
			}
		}
	}
}

func collectUnits(doc *Document, seen map[string]bool, units []xmlUnit, groups []xmlGroup) error {
	for _, u := range units {
		parsed, err := parseUnit(u)
		if err != nil {
			return err
		}
		if seen[parsed.ID] {
			return fmt.Errorf("xliff duplicate unit id %q", parsed.ID)
		}
		seen[parsed.ID] = true
		doc.Units = append(doc.Units, parsed)
	}
	for _, g := range groups {
		if err := collectUnits(doc, seen, g.Units, g.Groups); err != nil {
			return err
		}
	}
	return nil
}

func parseUnit(u xmlUnit) (Unit, error) {
	id := strings.TrimSpace(u.ID)
	if id == "" {
		return Unit{}, errors.New("xliff unit missing id")
	}
	if len(u.Segments) == 0 {
		return Unit{}, fmt.Errorf("xliff unit %q missing <segment>", id)
	}
	var srcBuf, trgBuf strings.Builder
	for _, seg := range u.Segments {
		srcBuf.WriteString(seg.Source)
		trgBuf.WriteString(seg.Target)
	}
	var ctx string
	for _, n := range u.Notes {
		if strings.EqualFold(strings.TrimSpace(n.Category), "context") {
			ctx = strings.TrimSpace(n.Text)
			break
		}
	}
	return Unit{
		ID:      id,
		Context: ctx,
		Source:  srcBuf.String(),
		Target:  trgBuf.String(),
	}, nil
}

// Placeholders returns the sorted unique list of {name} placeholders referenced in text.
func Placeholders(text string) []string {
	matches := placeholderRe.FindAllStringSubmatch(text, -1)
	if len(matches) == 0 {
		return nil
	}
	seen := make(map[string]bool, len(matches))
	out := make([]string, 0, len(matches))
	for _, m := range matches {
		if !seen[m[1]] {
			seen[m[1]] = true
			out = append(out, m[1])
		}
	}
	sort.Strings(out)
	return out
}
