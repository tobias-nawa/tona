// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package documents

import (
	"html"
	"strconv"
	"strings"
)

// Granite Docling V2 outputs 0..512 quantized page coordinates in <location value="N"/> or <loc_N> tags
// (engine/models/granite_docling/doclang.cpp).
const docLangCoordMax = 512.0

// DocBBox holds normalized [0, 1] page bounding-box coordinates from Granite Docling V2.
type DocBBox struct {
	X0, Y0, X1, Y1 float64
	HasBBox        bool
}

// DocTableCell is one resolved cell inside an OTSL table (<fcel>, <ched>, <rhed>, <srow>, <ecel>).
type DocTableCell struct {
	Text        string
	Row, Col    int
	RowSpan     int
	ColSpan     int
	IsColHeader bool
	IsRowHeader bool
	IsSection   bool
}

// DocBlock is one structured layout element emitted by Granite Docling V2.
type DocBlock struct {
	Kind    string
	Text    string
	Level   int
	BBox    DocBBox
	Rows    [][]DocTableCell
	NumCols int
}

// DocPage is the parsed result of one Granite Docling V2 page output.
type DocPage struct {
	Blocks   []DocBlock
	Warnings []string
}

// ParseDocLang parses Granite Docling V2 DocLang XML and OTSL table markup into structured blocks.
// It recovers cleanly from truncated model output and plain-text responses without DocLang tags.
func ParseDocLang(raw string) DocPage {
	var page DocPage
	body, truncated := unwrapDocLangRoot(strings.TrimSpace(raw))
	if truncated {
		page.Warnings = append(page.Warnings, "truncated doclang output")
	}
	if body == "" {
		return page
	}
	parseDocBlocks(body, &page)
	if len(page.Blocks) == 0 {
		plain := strings.TrimSpace(cleanInlineText(body))
		if plain != "" {
			page.Blocks = append(page.Blocks, DocBlock{Kind: "text", Text: plain})
		}
	}
	return page
}

func unwrapDocLangRoot(s string) (string, bool) {
	for _, root := range []string{"doclang", "doctag"} {
		openTag := "<" + root
		idx := strings.Index(s, openTag)
		if idx < 0 {
			continue
		}
		gt := strings.IndexByte(s[idx:], '>')
		if gt < 0 {
			continue
		}
		start := idx + gt + 1
		closeTag := "</" + root + ">"
		end := strings.LastIndex(s[start:], closeTag)
		if end < 0 {
			return strings.TrimSpace(s[start:]), true
		}
		return strings.TrimSpace(s[start : start+end]), false
	}
	return s, false
}

type xmlTag struct {
	name      string
	attrs     string
	closing   bool
	selfClose bool
	endPos    int
}

func readTag(s string, pos int) (xmlTag, bool) {
	if pos >= len(s) || s[pos] != '<' {
		return xmlTag{}, false
	}
	gt := strings.IndexByte(s[pos+1:], '>')
	if gt < 0 {
		return xmlTag{}, false
	}
	raw := strings.TrimSpace(s[pos+1 : pos+1+gt])
	endPos := pos + gt + 2
	if raw == "" || raw[0] == '?' || raw[0] == '!' {
		return xmlTag{endPos: endPos}, true
	}
	tag := xmlTag{endPos: endPos}
	if strings.HasPrefix(raw, "/") {
		tag.closing = true
		raw = strings.TrimSpace(raw[1:])
	} else if strings.HasSuffix(raw, "/") {
		tag.selfClose = true
		raw = strings.TrimSpace(raw[:len(raw)-1])
	}
	if sp := strings.IndexAny(raw, " \t\r\n"); sp >= 0 {
		tag.name = strings.ToLower(raw[:sp])
		tag.attrs = strings.TrimSpace(raw[sp+1:])
	} else {
		tag.name = strings.ToLower(raw)
	}
	return tag, true
}

func parseDocBlocks(s string, page *DocPage) {
	pos := 0
	for pos < len(s) {
		lt := strings.IndexByte(s[pos:], '<')
		if lt < 0 {
			break
		}
		pos += lt
		tag, ok := readTag(s, pos)
		if !ok {
			break
		}
		if tag.name == "" || tag.closing || tag.selfClose || isContainerTag(tag.name) {
			pos = tag.endPos
			continue
		}
		kind, level, isBlock := classifyBlockTag(tag.name, tag.attrs)
		if !isBlock {
			pos = tag.endPos
			continue
		}
		inner, nextPos, closed := findClosingTag(s, tag.endPos, tag.name)
		if !closed {
			page.Warnings = append(page.Warnings, "unclosed <"+tag.name+">")
		}
		pos = nextPos
		if blk, ok := buildBlock(kind, level, inner); ok {
			page.Blocks = append(page.Blocks, blk)
		}
	}
}

func isContainerTag(name string) bool {
	switch name {
	case "doclang", "doctag", "ordered_list", "unordered_list", "list", "floating_group",
		"key_value_region", "form", "page", "body":
		return true
	}
	return false
}

func classifyBlockTag(name, attrs string) (kind string, level int, ok bool) {
	switch name {
	case "heading":
		lvl := parseIntAttr(attrs, "level", 1)
		return "heading", clampInt(lvl, 1, 6), true
	case "title":
		return "heading", 1, true
	case "text", "paragraph", "form_text", "field_item", "key_value", "caption",
		"description", "footnote", "page_header", "page_footer", "handwriting", "formula", "code":
		return name, 0, true
	case "list_text", "list_item":
		return "list_item", 0, true
	case "table", "otsl", "tabular":
		return "table", 0, true
	}
	if strings.HasPrefix(name, "section_header_level_") {
		n, _ := strconv.Atoi(strings.TrimPrefix(name, "section_header_level_"))
		return "heading", clampInt(n, 1, 6), true
	}
	return "", 0, false
}

func findClosingTag(s string, start int, name string) (string, int, bool) {
	depth := 1
	pos := start
	for pos < len(s) {
		lt := strings.IndexByte(s[pos:], '<')
		if lt < 0 {
			return s[start:], len(s), false
		}
		tagPos := pos + lt
		tag, ok := readTag(s, tagPos)
		if !ok {
			return s[start:], len(s), false
		}
		if tag.name == name {
			if tag.closing {
				depth--
				if depth == 0 {
					return s[start:tagPos], tag.endPos, true
				}
			} else if !tag.selfClose {
				depth++
			}
		}
		pos = tag.endPos
	}
	return s[start:], len(s), false
}

func buildBlock(kind string, level int, inner string) (DocBlock, bool) {
	bbox, rest := extractBlockBBox(inner)
	blk := DocBlock{Kind: kind, Level: level, BBox: bbox}
	if kind == "table" {
		rows, cols := parseOTSLTable(rest)
		if len(rows) == 0 {
			return DocBlock{}, false
		}
		blk.Rows = rows
		blk.NumCols = cols
		return blk, true
	}
	text := cleanInlineText(rest)
	if text == "" {
		return DocBlock{}, false
	}
	blk.Text = text
	return blk, true
}

func extractBlockBBox(s string) (DocBBox, string) {
	var coords []float64
	var out strings.Builder
	pos := 0
	for pos < len(s) {
		lt := strings.IndexByte(s[pos:], '<')
		if lt < 0 {
			out.WriteString(s[pos:])
			break
		}
		out.WriteString(s[pos : pos+lt])
		tagPos := pos + lt
		tag, ok := readTag(s, tagPos)
		if !ok {
			out.WriteString(s[tagPos:])
			break
		}
		if v, isLoc := parseLocTag(tag); isLoc {
			coords = append(coords, v)
		} else {
			out.WriteString(s[tagPos:tag.endPos])
		}
		pos = tag.endPos
	}
	var bb DocBBox
	if len(coords) >= 4 {
		bb = DocBBox{X0: coords[0], Y0: coords[1], X1: coords[2], Y1: coords[3], HasBBox: true}
	}
	return bb, out.String()
}

func parseLocTag(tag xmlTag) (float64, bool) {
	if tag.closing {
		return 0, false
	}
	if tag.name == "location" {
		v := parseIntAttr(tag.attrs, "value", -1)
		if v >= 0 {
			return clampCoord(v), true
		}
		return 0, false
	}
	if strings.HasPrefix(tag.name, "loc_") {
		v, err := strconv.Atoi(strings.TrimPrefix(tag.name, "loc_"))
		if err == nil && v >= 0 {
			return clampCoord(v), true
		}
	}
	return 0, false
}

func clampCoord(v int) float64 {
	if v < 0 {
		return 0
	}
	if float64(v) > docLangCoordMax {
		return 1.0
	}
	return float64(v) / docLangCoordMax
}

func parseIntAttr(attrs, key string, def int) int {
	needle := strings.ToLower(key) + "="
	lower := strings.ToLower(attrs)
	idx := strings.Index(lower, needle)
	if idx < 0 {
		return def
	}
	rest := strings.TrimSpace(lower[idx+len(needle):])
	if len(rest) == 0 {
		return def
	}
	quote := byte(0)
	if rest[0] == '"' || rest[0] == '\'' {
		quote = rest[0]
		rest = rest[1:]
	}
	end := 0
	for end < len(rest) {
		ch := rest[end]
		if (quote != 0 && ch == quote) || (quote == 0 && (ch == ' ' || ch == '\t' || ch == '/')) {
			break
		}
		end++
	}
	n, err := strconv.Atoi(strings.TrimSpace(rest[:end]))
	if err != nil {
		return def
	}
	return n
}

func cleanInlineText(s string) string {
	var sb strings.Builder
	pos := 0
	for pos < len(s) {
		lt := strings.IndexByte(s[pos:], '<')
		if lt < 0 {
			sb.WriteString(html.UnescapeString(s[pos:]))
			break
		}
		sb.WriteString(html.UnescapeString(s[pos : pos+lt]))
		tag, ok := readTag(s, pos+lt)
		if !ok {
			break
		}
		switch tag.name {
		case "br":
			sb.WriteByte('\n')
		case "checkbox":
			if !tag.closing {
				if strings.Contains(strings.ToLower(tag.attrs), "true") {
					sb.WriteString("[x] ")
				} else {
					sb.WriteString("[ ] ")
				}
			}
		}
		pos = tag.endPos
	}
	lines := strings.Split(sb.String(), "\n")
	for i, l := range lines {
		lines[i] = strings.Join(strings.Fields(l), " ")
	}
	return strings.TrimSpace(strings.Join(lines, "\n"))
}

func clampInt(v, lo, hi int) int {
	return max(lo, min(v, hi))
}
