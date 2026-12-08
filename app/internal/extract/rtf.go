// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package extract

import (
	"strconv"
	"strings"
)

type rtfGroup struct {
	skip bool
	uc   int
}

var rtfSkipDest = map[string]bool{
	"fonttbl": true, "colortbl": true, "stylesheet": true, "info": true,
	"pict": true, "object": true, "header": true, "footer": true,
	"headerl": true, "headerr": true, "headerf": true,
	"footerl": true, "footerr": true, "footerf": true,
	"listtable": true, "listoverridetable": true, "revtbl": true,
	"rsidtbl": true, "generator": true, "themedata": true, "colorschememapping": true,
	"datastore": true, "xmlnstbl": true, "latentstyles": true, "fldinst": true,
}

func extractRTF(data []byte) (*Result, error) {
	raw := stripRTF(data)
	parts := strings.Split(raw, "\f")
	pages := make([]Page, 0, len(parts))
	for _, part := range parts {
		txt := strings.TrimSpace(part)
		if txt != "" {
			pages = append(pages, Page{N: len(pages) + 1, Text: txt})
		}
	}
	if len(pages) == 0 {
		pages = []Page{{N: 1, Text: ""}}
	}
	return &Result{
		Category: CategoryOffice,
		Mime:     MimeOf(".rtf"),
		Pages:    pages,
	}, nil
}

func stripRTF(data []byte) string {
	stack := []rtfGroup{{skip: false, uc: 1}}
	var out strings.Builder
	i := 0
	for i < len(data) && out.Len() < maxExtractedText {
		b := data[i]
		switch b {
		case '{':
			top := stack[len(stack)-1]
			stack = append(stack, rtfGroup{skip: top.skip, uc: top.uc})
			i++
		case '}':
			if len(stack) > 1 {
				stack = stack[:len(stack)-1]
			}
			i++
		case '\r', '\n':
			i++
		case '\\':
			i = handleRTFEscape(data, i+1, &stack, &out)
		default:
			if !stack[len(stack)-1].skip && b >= 0x20 {
				out.WriteByte(b)
			}
			i++
		}
	}
	return collapseBlankLines(out.String())
}

func handleRTFEscape(data []byte, i int, stack *[]rtfGroup, out *strings.Builder) int {
	if i >= len(data) {
		return i
	}
	top := &(*stack)[len(*stack)-1]
	c := data[i]
	if !isASCIIAlpha(c) {
		return handleRTFSymbol(data, i, top, out)
	}
	word, param, hasParam, nextIdx := readRTFWord(data, i)
	if rtfSkipDest[word] {
		top.skip = true
		return nextIdx
	}
	if word == "uc" && hasParam && param >= 0 && param <= 16 {
		top.uc = param
		return nextIdx
	}
	if top.skip {
		return nextIdx
	}
	if word == "u" && hasParam {
		r := rune(param)
		if param < 0 {
			r = rune(param + 65536)
		}
		out.WriteRune(r)
		return skipRTFReplacement(data, nextIdx, top.uc)
	}
	writeRTFControlText(word, out)
	return nextIdx
}

func handleRTFSymbol(data []byte, i int, top *rtfGroup, out *strings.Builder) int {
	c := data[i]
	if c == '*' {
		top.skip = true
		return i + 1
	}
	if c == '\'' && i+2 < len(data) {
		if v, err := strconv.ParseUint(string(data[i+1:i+3]), 16, 8); err == nil {
			if !top.skip {
				out.WriteRune(decodeWin1252Byte(byte(v)))
			}
			return i + 3
		}
	}
	if !top.skip {
		switch c {
		case '\\', '{', '}':
			out.WriteByte(c)
		case '~':
			out.WriteByte(' ')
		case '_':
			out.WriteByte('-')
		case '\n', '\r':
			out.WriteByte('\n')
		}
	}
	return i + 1
}

func readRTFWord(data []byte, i int) (word string, param int, hasParam bool, next int) {
	start := i
	for i < len(data) && isASCIIAlpha(data[i]) {
		i++
	}
	word = string(data[start:i])
	pStart := i
	if i < len(data) && data[i] == '-' {
		i++
	}
	for i < len(data) && data[i] >= '0' && data[i] <= '9' {
		i++
	}
	if i > pStart && !(i == pStart+1 && data[pStart] == '-') {
		if n, err := strconv.Atoi(string(data[pStart:i])); err == nil {
			param, hasParam = n, true
		}
	}
	if i < len(data) && data[i] == ' ' {
		i++
	}
	return word, param, hasParam, i
}

func skipRTFReplacement(data []byte, i, count int) int {
	for skipped := 0; skipped < count && i < len(data); skipped++ {
		if data[i] == '{' || data[i] == '}' {
			break
		}
		if data[i] == '\\' && i+3 < len(data) && data[i+1] == '\'' {
			i += 4
			continue
		}
		i++
	}
	return i
}

func writeRTFControlText(word string, out *strings.Builder) {
	switch word {
	case "par", "line", "row":
		out.WriteByte('\n')
	case "tab", "cell":
		out.WriteByte('\t')
	case "page":
		out.WriteByte('\f')
	case "emdash":
		out.WriteString("--")
	case "endash":
		out.WriteByte('-')
	case "lquote", "rquote":
		out.WriteByte('\'')
	case "ldblquote", "rdblquote":
		out.WriteByte('"')
	case "bullet":
		out.WriteString("* ")
	}
}

func isASCIIAlpha(b byte) bool {
	return (b >= 'a' && b <= 'z') || (b >= 'A' && b <= 'Z')
}

var win1252Table = [32]rune{
	0x20AC, 0x0081, 0x201A, 0x0192, 0x201E, 0x2026, 0x2020, 0x2021,
	0x02C6, 0x2030, 0x0160, 0x2039, 0x0152, 0x008D, 0x017D, 0x008F,
	0x0090, 0x2018, 0x2019, 0x201C, 0x201D, 0x2022, 0x2013, 0x2014,
	0x02DC, 0x2122, 0x0161, 0x203A, 0x0153, 0x009D, 0x017E, 0x0178,
}

func decodeWin1252Byte(b byte) rune {
	if b >= 0x80 && b <= 0x9F {
		return win1252Table[b-0x80]
	}
	return rune(b)
}

func collapseBlankLines(s string) string {
	lines := strings.Split(strings.ReplaceAll(s, "\r\n", "\n"), "\n")
	var out []string
	blank := 0
	for _, ln := range lines {
		t := strings.TrimRight(ln, " \t")
		if strings.TrimSpace(t) == "" {
			blank++
			if blank <= 1 && len(out) > 0 {
				out = append(out, "")
			}
			continue
		}
		blank = 0
		out = append(out, t)
	}
	return strings.TrimSpace(strings.Join(out, "\n"))
}
