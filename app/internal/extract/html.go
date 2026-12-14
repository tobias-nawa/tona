// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package extract

import (
	"html"
	"strings"
)

var htmlSkipTags = map[string]bool{
	"script": true, "style": true, "noscript": true, "template": true, "svg": true,
}

var htmlBlockTags = map[string]bool{
	"p": true, "div": true, "section": true, "article": true, "main": true,
	"header": true, "footer": true, "nav": true, "aside": true, "blockquote": true,
	"pre": true, "ul": true, "ol": true, "dl": true, "dt": true, "dd": true,
	"table": true, "tr": true, "hr": true, "br": true, "title": true,
	"h1": true, "h2": true, "h3": true, "h4": true, "h5": true, "h6": true,
}

// htmlBytesToText decodes HTML/XHTML bytes (UTF-8, UTF-16 BOM, or Win-1252) and strips markup to readable text.
func htmlBytesToText(data []byte) string {
	return htmlToText(DecodeTextBytes(data))
}

// htmlToText strips scripts, styles, comments, and tags from HTML/XHTML into clean readable text.
func htmlToText(src string) string {
	var out strings.Builder
	skipTag := ""
	i := 0
	for i < len(src) && out.Len() < maxExtractedText {
		if src[i] != '<' {
			next := strings.IndexByte(src[i:], '<')
			var chunk string
			if next < 0 {
				chunk = src[i:]
				i = len(src)
			} else {
				chunk = src[i : i+next]
				i += next
			}
			if skipTag == "" {
				writeHTMLText(&out, chunk)
			}
			continue
		}
		if strings.HasPrefix(src[i:], "<!--") {
			if end := strings.Index(src[i+4:], "-->"); end >= 0 {
				i += 4 + end + 3
				continue
			}
			break
		}
		end := findTagEnd(src, i+1)
		if end < 0 {
			break
		}
		tagRaw := src[i+1 : end]
		i = end + 1
		skipTag = handleHTMLTag(tagRaw, skipTag, &out)
	}
	return collapseBlankLines(out.String())
}

func findTagEnd(s string, start int) int {
	quote := byte(0)
	for i := start; i < len(s); i++ {
		c := s[i]
		if quote != 0 {
			if c == quote {
				quote = 0
			}
			continue
		}
		if c == '"' || c == '\'' {
			quote = c
			continue
		}
		if c == '>' {
			return i
		}
	}
	return -1
}

func handleHTMLTag(raw, skipTag string, out *strings.Builder) string {
	trimmed := strings.TrimSpace(raw)
	if trimmed == "" || trimmed[0] == '!' || trimmed[0] == '?' {
		return skipTag
	}
	closing := strings.HasPrefix(trimmed, "/")
	if closing {
		trimmed = strings.TrimSpace(trimmed[1:])
	}
	name := parseTagName(trimmed)
	if skipTag != "" {
		if closing && name == skipTag {
			return ""
		}
		return skipTag
	}
	if !closing && htmlSkipTags[name] && !strings.HasSuffix(trimmed, "/") {
		return name
	}
	emitHTMLTagBreak(name, closing, out)
	return ""
}

func emitHTMLTagBreak(name string, closing bool, out *strings.Builder) {
	switch {
	case name == "li" && !closing:
		ensureNewline(out)
		out.WriteString("- ")
	case (name == "td" || name == "th") && closing:
		out.WriteString(" | ")
	case name == "br" || name == "hr":
		out.WriteByte('\n')
	case len(name) == 2 && name[0] == 'h' && name[1] >= '1' && name[1] <= '6' && !closing:
		ensureBlankLine(out)
		out.WriteString(strings.Repeat("#", int(name[1]-'0')) + " ")
	case htmlBlockTags[name]:
		ensureNewline(out)
	}
}

func parseTagName(s string) string {
	end := 0
	for end < len(s) {
		c := s[end]
		if (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '-' || c == ':' {
			end++
		} else {
			break
		}
	}
	name := strings.ToLower(s[:end])
	if idx := strings.LastIndexByte(name, ':'); idx >= 0 {
		name = name[idx+1:]
	}
	return name
}

func writeHTMLText(out *strings.Builder, chunk string) {
	if out.Len() >= maxExtractedText {
		return
	}
	decoded := html.UnescapeString(chunk)
	space := false
	for _, r := range decoded {
		if out.Len() >= maxExtractedText {
			return
		}
		if r == ' ' || r == '\t' || r == '\r' || r == '\n' {
			space = true
			continue
		}
		if space {
			appendHTMLSpace(out)
			space = false
		}
		out.WriteRune(r)
	}
	if space {
		appendHTMLSpace(out)
	}
}

func appendHTMLSpace(out *strings.Builder) {
	if out.Len() == 0 || out.Len() >= maxExtractedText {
		return
	}
	last := out.String()[out.Len()-1]
	if last != '\n' && last != ' ' {
		out.WriteByte(' ')
	}
}

func ensureNewline(out *strings.Builder) {
	if out.Len() == 0 {
		return
	}
	if out.String()[out.Len()-1] != '\n' {
		out.WriteByte('\n')
	}
}

func ensureBlankLine(out *strings.Builder) {
	if out.Len() == 0 {
		return
	}
	s := out.String()
	if strings.HasSuffix(s, "\n\n") {
		return
	}
	if strings.HasSuffix(s, "\n") {
		out.WriteByte('\n')
		return
	}
	out.WriteString("\n\n")
}
