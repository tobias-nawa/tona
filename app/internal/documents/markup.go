// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package documents

import (
	"html"
	"strconv"
	"strings"
)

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
