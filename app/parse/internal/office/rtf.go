// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package office

import (
	"strconv"
	"strings"

	"github.com/tobias-nawa/tona/parse/internal/doc"
)

// The RTF reader mirrors app/internal/extract/rtf.go; the shared corpus in data/contracts/extract-parity keeps the
// two in step. Legacy bytes (\'xx and plain high bytes) are Windows-1252, \uN is Unicode with \ucN fallback bytes.

type rtfGroup struct {
	skip bool
	uc   int
}

// rtfSkipDest lists destinations whose content is not document text (tables, binary blobs, headers, metadata).
var rtfSkipDest = map[string]bool{
	"fonttbl": true, "colortbl": true, "stylesheet": true, "info": true,
	"pict": true, "object": true, "header": true, "footer": true,
	"headerl": true, "headerr": true, "headerf": true,
	"footerl": true, "footerr": true, "footerf": true,
	"listtable": true, "listoverridetable": true, "revtbl": true,
	"rsidtbl": true, "generator": true, "themedata": true, "colorschememapping": true,
	"datastore": true, "xmlnstbl": true, "latentstyles": true, "fldinst": true,
}

// maxRTFGroupDepth bounds the group stack so a file of "{" bytes cannot grow it without limit.
const maxRTFGroupDepth = 1024

func stripRTF(data []byte) string {
	stack := []rtfGroup{{uc: 1}}
	overflow := 0
	var out strings.Builder
	for i := 0; i < len(data) && out.Len() < doc.MaxText; {
		b := data[i]
		switch b {
		case '{':
			if len(stack) < maxRTFGroupDepth {
				stack = append(stack, stack[len(stack)-1])
			} else {
				overflow++
			}
			i++
		case '}':
			if overflow > 0 {
				overflow--
			} else if len(stack) > 1 {
				stack = stack[:len(stack)-1]
			}
			i++
		case '\r', '\n':
			i++
		case '\\':
			i = rtfEscape(data, i+1, &stack[len(stack)-1], &out)
		default:
			if !stack[len(stack)-1].skip && b >= 0x20 {
				out.WriteRune(doc.Win1252Rune(b))
			}
			i++
		}
	}
	return collapseRTFBlankLines(out.String())
}

func rtfEscape(data []byte, i int, top *rtfGroup, out *strings.Builder) int {
	if i >= len(data) {
		return i
	}
	if !isRTFAlpha(data[i]) {
		return rtfSymbol(data, i, top, out)
	}
	word, param, hasParam, next := readRTFWord(data, i)
	switch {
	case word == "bin" && hasParam && param > 0:
		// \binN is followed by N raw bytes that can contain braces and backslashes.
		return skipRTFBin(data, next, param)
	case rtfSkipDest[word]:
		top.skip = true
	case word == "uc" && hasParam && param >= 0 && param <= 16:
		top.uc = param
	case top.skip:
	case word == "u" && hasParam:
		r := rune(param)
		if param < 0 {
			r = rune(param + 65536)
		}
		out.WriteRune(r)
		return skipRTFReplacement(data, next, top.uc)
	default:
		writeRTFControlText(word, out)
	}
	return next
}

func rtfSymbol(data []byte, i int, top *rtfGroup, out *strings.Builder) int {
	c := data[i]
	if c == '*' {
		top.skip = true
		return i + 1
	}
	if c == '\'' && i+2 < len(data) {
		if v, err := strconv.ParseUint(string(data[i+1:i+3]), 16, 8); err == nil {
			if !top.skip {
				out.WriteRune(doc.Win1252Rune(byte(v)))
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
	for i < len(data) && isRTFAlpha(data[i]) {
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
		if n, err := strconv.ParseInt(string(data[pStart:i]), 10, 32); err == nil {
			param, hasParam = int(n), true
		}
	}
	if i < len(data) && data[i] == ' ' {
		i++
	}
	return word, param, hasParam, i
}

// skipRTFReplacement drops the \ucN fallback characters that follow a \uN escape.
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

func isRTFAlpha(b byte) bool {
	return (b >= 'a' && b <= 'z') || (b >= 'A' && b <= 'Z')
}

// collapseRTFBlankLines trims trailing blanks per line and keeps at most one empty line between paragraphs.
func collapseRTFBlankLines(s string) string {
	var out strings.Builder
	blank := 0
	wrote := false
	for _, ln := range strings.Split(strings.ReplaceAll(s, "\r\n", "\n"), "\n") {
		t := strings.TrimRight(ln, " \t")
		if strings.TrimSpace(t) == "" {
			blank++
			continue
		}
		if wrote {
			out.WriteByte('\n')
			if blank > 0 {
				out.WriteByte('\n')
			}
		}
		blank = 0
		wrote = true
		out.WriteString(t)
	}
	return strings.TrimSpace(out.String())
}

// skipRTFBin returns the index after n raw bytes that start at i. The comparison uses the remaining
// length so a huge n cannot wrap the index negative.
func skipRTFBin(data []byte, i, n int) int {
	if n > len(data)-i {
		return len(data)
	}
	return i + n
}
