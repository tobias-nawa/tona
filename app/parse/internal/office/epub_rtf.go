// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package office

import (
	"bytes"
	"encoding/xml"
	"errors"
	"html"
	"io"
	"strconv"
	"strings"

	"github.com/tobias-nawa/tona/parse/internal/doc"
)

const (
	maxEPUBChapters      = 256
	maxEPUBSpineItems    = 2048
	maxEPUBManifestItems = 10000
)

// ParseRTF strips RTF control sequences into plain text pages.
func ParseRTF(data []byte) (*doc.Result, error) {
	return singlePageResult("rtf", stripRTFSimple(data)), nil
}

// ParseEPUB extracts spine-ordered XHTML chapters from an .epub archive.
func ParseEPUB(data []byte) (*doc.Result, error) {
	a, err := openArchive(data)
	if err != nil {
		return nil, err
	}
	if err := checkEPUBEncryption(a); err != nil {
		return nil, err
	}
	opfPath, err := epubRootfile(a)
	if err != nil {
		return nil, err
	}
	opf, err := a.read(opfPath)
	if err != nil {
		return nil, err
	}
	manifest, spine, truncated, err := parseOPF(opf)
	if err != nil {
		return nil, err
	}
	return collectEPUBChapters(a, opfPath, manifest, spine, truncated)
}

func checkEPUBEncryption(a *archive) error {
	if !a.has("meta-inf/encryption.xml") {
		return nil
	}
	enc, err := a.read("meta-inf/encryption.xml")
	if err != nil {
		if isHardArchiveErr(err) {
			return err
		}
		return nil
	}
	low := bytes.ToLower(enc)
	if bytes.Contains(low, []byte("encrypteddata")) && !bytes.Contains(low, []byte("font-mangling")) {
		return errPassword
	}
	return nil
}

func collectEPUBChapters(a *archive, opfPath string, manifest map[string]string, spine []string, truncated bool) (*doc.Result, error) {
	res := &doc.Result{Kind: "epub", Truncated: truncated}
	budget := &doc.Budget{}
	seen := make(map[string]bool, min(len(spine), maxEPUBSpineItems))
	for _, idref := range spine {
		if len(res.Pages) >= maxEPUBChapters {
			res.Truncated = true
			break
		}
		href := manifest[idref]
		if href == "" {
			continue
		}
		part := resolveRel(opfPath, href)
		if seen[part] || !a.has(part) {
			continue
		}
		seen[part] = true
		raw, err := a.read(part)
		if err != nil {
			return nil, err
		}
		txt := stripHTMLTags(string(raw))
		if txt == "" {
			continue
		}
		if err := budget.Page(txt); err != nil {
			res.Truncated = true
			break
		}
		res.Pages = append(res.Pages, doc.Page{N: len(res.Pages) + 1, Text: txt})
	}
	if len(res.Pages) == 0 {
		return nil, errors.New("epub has no readable chapters")
	}
	return res, nil
}

func epubRootfile(a *archive) (string, error) {
	if !a.has("meta-inf/container.xml") {
		return "", errors.New("not an EPUB file: META-INF/container.xml is missing")
	}
	raw, err := a.read("meta-inf/container.xml")
	if err != nil {
		return "", err
	}
	x := newXMLStream(raw)
	for {
		tok, err := x.next()
		if err != nil {
			break
		}
		if se, ok := tok.(xml.StartElement); ok && se.Name.Local == "rootfile" {
			if p := strings.TrimSpace(attr(se, "full-path")); p != "" {
				return cleanName(p), nil
			}
		}
	}
	return "", errors.New("not an EPUB file: rootfile path missing")
}

func parseOPF(data []byte) (map[string]string, []string, bool, error) {
	x := newXMLStream(data)
	manifest := map[string]string{}
	var spine []string
	truncated := false
	for {
		tok, err := x.next()
		if errors.Is(err, io.EOF) {
			break
		}
		if err != nil {
			return nil, nil, false, err
		}
		se, ok := tok.(xml.StartElement)
		if !ok {
			continue
		}
		switch se.Name.Local {
		case "item":
			if len(manifest) >= maxEPUBManifestItems {
				truncated = true
				continue
			}
			if id, href := attr(se, "id"), attr(se, "href"); id != "" && href != "" {
				manifest[id] = href
			}
		case "itemref":
			if id := attr(se, "idref"); id != "" {
				if len(spine) >= maxEPUBSpineItems {
					truncated = true
					continue
				}
				spine = append(spine, id)
			}
		}
	}
	return manifest, spine, truncated, nil
}

type rtfStripState struct {
	out       strings.Builder
	skip      bool
	depth     int
	skipDepth int
}

func stripRTFSimple(data []byte) string {
	st := &rtfStripState{}
	for i := 0; i < len(data) && st.out.Len() < doc.MaxText; i++ {
		switch data[i] {
		case '{':
			st.depth++
		case '}':
			st.closeBrace()
		case '\\':
			i = st.escape(data, i+1)
		case '\r', '\n':
		default:
			if !st.skip && data[i] >= 0x20 {
				st.out.WriteByte(data[i])
			}
		}
	}
	return strings.TrimSpace(st.out.String())
}

func (s *rtfStripState) closeBrace() {
	if s.skip && s.depth == s.skipDepth {
		s.skip = false
	}
	if s.depth > 0 {
		s.depth--
	}
}

func (s *rtfStripState) escape(data []byte, i int) int {
	if i >= len(data) {
		return i
	}
	if !isRTFAlpha(data[i]) {
		return s.escapeSymbol(data, i)
	}
	word, end := scanRTFControl(data, i)
	if isRTFSkipWord(word) {
		s.skip, s.skipDepth = true, s.depth
	} else if !s.skip && (word == "par" || word == "line") {
		s.out.WriteByte('\n')
	}
	return end
}

func (s *rtfStripState) escapeSymbol(data []byte, i int) int {
	c := data[i]
	if c == '*' {
		s.skip, s.skipDepth = true, s.depth
		return i
	}
	if c == '\'' && i+2 < len(data) {
		if v, err := strconv.ParseUint(string(data[i+1:i+3]), 16, 8); err == nil && !s.skip {
			s.out.WriteRune(rune(v))
		}
		return i + 2
	}
	if !s.skip {
		switch c {
		case '\\', '{', '}':
			s.out.WriteByte(c)
		case '~':
			s.out.WriteByte(' ')
		case '_':
			s.out.WriteByte('-')
		case '\r', '\n':
			s.out.WriteByte('\n')
		}
	}
	return i
}

func isRTFSkipWord(word string) bool {
	return word == "fonttbl" || word == "colortbl" || word == "stylesheet" || word == "info"
}

func scanRTFControl(data []byte, i int) (string, int) {
	start := i
	for i < len(data) && isRTFAlpha(data[i]) {
		i++
	}
	word := string(data[start:i])
	for i < len(data) && (data[i] == '-' || (data[i] >= '0' && data[i] <= '9')) {
		i++
	}
	if i < len(data) && data[i] == ' ' {
		return word, i
	}
	return word, i - 1
}

func isRTFAlpha(b byte) bool {
	return (b >= 'a' && b <= 'z') || (b >= 'A' && b <= 'Z')
}

func stripHTMLTags(s string) string {
	var out strings.Builder
	inTag := false
	for i := 0; i < len(s) && out.Len() < doc.MaxText; i++ {
		if s[i] == '<' {
			inTag = true
			out.WriteByte(' ')
		} else if s[i] == '>' {
			inTag = false
		} else if !inTag {
			out.WriteByte(s[i])
		}
	}
	return strings.Join(strings.Fields(html.UnescapeString(out.String())), " ")
}
