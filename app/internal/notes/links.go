// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package notes

import (
	"net/url"
	"sort"
	"strings"
)

// Links between pages are relative Markdown links: [text](../Other/Page.md#part). The scanner finds the destination
// of each inline link; it skips fenced code and code spans, and a link text holds no brackets (escape them with a
// backslash). The browser's renderer follows the same rules.
const (
	maxLinkText = 800
	maxDest     = 2048
)

// Link is the destination of one inline link: text[Start:End].
type Link struct{ Start, End int }

// ScanLinks returns the links of text in order. Spans never overlap.
func ScanLinks(text string) []Link {
	mask := codeMask(text)
	var out []Link
	for i := 0; i < len(text); {
		switch {
		case mask[i]:
			i++
		case text[i] == '\\':
			i += 2
		case text[i] == '[':
			if l, end, ok := linkAt(text, mask, i); ok {
				out = append(out, l)
				i = end
			} else {
				i++
			}
		default:
			i++
		}
	}
	return out
}

// linkAt parses [label](dest "title") at text[i] == '['; end is the index after the closing parenthesis.
func linkAt(text string, mask []bool, i int) (l Link, end int, ok bool) {
	j := i + 1
	for ; j < len(text) && j-i <= maxLinkText; j++ {
		if mask[j] { // a code span in the text: its brackets are plain characters
			continue
		}
		if text[j] == '[' {
			return Link{}, 0, false
		}
		if text[j] == '\\' {
			j++
			continue
		}
		if text[j] == ']' {
			break
		}
	}
	if j+1 >= len(text) || text[j] != ']' || text[j+1] != '(' || mask[j+1] {
		return Link{}, 0, false
	}
	return destAt(text, mask, j+2)
}

func skipBlanks(text string, i int) int {
	for i < len(text) && (text[i] == ' ' || text[i] == '\t') {
		i++
	}
	return i
}

func destAt(text string, mask []bool, i int) (Link, int, bool) {
	i = skipBlanks(text, i)
	var start, stop int
	var ok bool
	if i < len(text) && text[i] == '<' {
		start, stop, ok = angleDest(text, i+1)
		i = stop + 1
	} else {
		start, stop, ok = plainDest(text, mask, i)
		i = stop
	}
	if !ok {
		return Link{}, 0, false
	}
	end, ok := titleAndClose(text, i)
	return Link{start, stop}, end, ok
}

// angleDest reads <destination> after the "<" at start-1; blanks are allowed inside.
func angleDest(text string, start int) (int, int, bool) {
	stop := start
	for stop < len(text) && stop-start <= maxDest && text[stop] != '>' && text[stop] != '\n' && text[stop] != '<' {
		stop++
	}
	ok := stop < len(text) && text[stop] == '>' && strings.TrimSpace(text[start:stop]) != ""
	return start, stop, ok
}

// plainDest reads a run without blanks and with balanced parentheses.
func plainDest(text string, mask []bool, start int) (int, int, bool) {
	depth, stop := 0, start
	for stop < len(text) && stop-start <= maxDest && !mask[stop] {
		c := text[stop]
		if c <= ' ' || c == 0x7f || (c == ')' && depth == 0) {
			break
		}
		switch c {
		case '(':
			depth++
		case ')':
			depth--
		case '\\':
			if stop+1 < len(text) && text[stop+1] > ' ' {
				stop++
			}
		}
		stop++
	}
	return start, stop, stop > start && stop-start <= maxDest
}

// titleAndClose accepts blanks, an optional "title", 'title' or (title), and the closing parenthesis.
func titleAndClose(text string, i int) (int, bool) {
	i = skipBlanks(text, i)
	if i < len(text) && (text[i] == '"' || text[i] == '\'' || text[i] == '(') {
		closer := byte(')')
		if text[i] != '(' {
			closer = text[i]
		}
		j := i + 1
		for j < len(text) && j-i <= maxDest && text[j] != closer {
			if text[j] == '\\' {
				j++
			}
			j++
		}
		if j >= len(text) || text[j] != closer {
			return 0, false
		}
		i = skipBlanks(text, j+1)
	}
	if i < len(text) && text[i] == ')' {
		return i + 1, true
	}
	return 0, false
}

// RewriteLinks replaces the destination of every link for which fn returns a new one. The rest of text stays byte
// for byte as it was.
func RewriteLinks(text string, fn func(dest string) (string, bool)) string {
	var b strings.Builder
	last := 0
	for _, l := range ScanLinks(text) {
		if nd, ok := fn(text[l.Start:l.End]); ok {
			b.WriteString(text[last:l.Start])
			b.WriteString(nd)
			last = l.End
		}
	}
	if last == 0 {
		return text
	}
	b.WriteString(text[last:])
	return b.String()
}

type run struct{ start, n, para int }

// codeMask marks the bytes inside fenced code blocks and code spans.
func codeMask(text string) []bool {
	mask := make([]bool, len(text))
	maskFences(text, mask)
	runs := backtickRuns(text, mask)
	next := make([]int, len(runs)) // the next run of the same length in the same paragraph, or -1
	last := map[[2]int]int{}
	for k := len(runs) - 1; k >= 0; k-- {
		key := [2]int{runs[k].n, runs[k].para}
		if j, ok := last[key]; ok {
			next[k] = j
		} else {
			next[k] = -1
		}
		last[key] = k
	}
	for k := 0; k < len(runs); k++ {
		if next[k] < 0 {
			continue
		}
		from, to := runs[k].start, runs[next[k]].start+runs[k].n
		for p := from; p < to; p++ {
			mask[p] = true
		}
		for k+1 < len(runs) && runs[k+1].start < to {
			k++
		}
	}
	return mask
}

func maskFences(text string, mask []bool) {
	open, ch, size := false, byte(0), 0
	for pos := 0; pos < len(text); {
		end := strings.IndexByte(text[pos:], '\n')
		if end < 0 {
			end = len(text)
		} else {
			end += pos
		}
		c, n, fence := fenceLine(text[pos:end])
		switch {
		case !open && fence:
			open, ch, size = true, c, n
			markRange(mask, pos, end)
		case open:
			markRange(mask, pos, end)
			if fence && c == ch && n >= size && strings.TrimSpace(strings.TrimLeft(text[pos:end], " ")[n:]) == "" {
				open = false
			}
		}
		pos = end + 1
	}
}

func markRange(mask []bool, from, to int) {
	for i := from; i < to && i < len(mask); i++ {
		mask[i] = true
	}
}

// fenceLine reports a line that starts with at least three backticks or tildes after up to three spaces.
func fenceLine(line string) (ch byte, n int, ok bool) {
	i := 0
	for i < len(line) && i < 4 && line[i] == ' ' {
		i++
	}
	if i > 3 || i >= len(line) || (line[i] != '`' && line[i] != '~') {
		return 0, 0, false
	}
	ch = line[i]
	for i+n < len(line) && line[i+n] == ch {
		n++
	}
	if n < 3 || (ch == '`' && strings.IndexByte(line[i+n:], '`') >= 0) {
		return 0, 0, false
	}
	return ch, n, true
}

// backtickRuns lists the runs of backticks outside fenced code; para counts the blank lines before a run, so that a
// span never reaches over a paragraph break.
func backtickRuns(text string, mask []bool) []run {
	var runs []run
	para, prev := 0, 0
	for i := 0; i < len(text); {
		if mask[i] || text[i] != '`' {
			i++
			continue
		}
		j := i
		for j < len(text) && text[j] == '`' {
			j++
		}
		para += blankLines(text[prev:i])
		runs = append(runs, run{i, j - i, para})
		prev, i = j, j
	}
	return runs
}

func blankLines(s string) int {
	n := 0
	for {
		k := strings.IndexByte(s, '\n')
		if k < 0 {
			return n
		}
		s = s[k+1:]
		rest := strings.TrimLeft(s, " \t")
		if strings.HasPrefix(rest, "\n") {
			n++
		}
	}
}

// Resolve turns a link destination found in page from into the page path it points to. It refuses anything that is
// not a relative link to a .md file below the notes folder.
func Resolve(from []string, dest string) (target string, ok bool) {
	p, _ := splitSuffix(dest)
	if p == "" || strings.HasPrefix(p, "/") || strings.ContainsAny(p, "\\:") || strings.ContainsRune(p, 0) {
		return "", false
	}
	if !strings.HasSuffix(p, ".md") {
		return "", false
	}
	segs := append([]string(nil), from[:len(from)-1]...)
	for _, raw := range strings.Split(strings.TrimSuffix(p, ".md"), "/") {
		s, err := url.PathUnescape(raw) // per segment: an encoded slash never becomes a separator
		if err != nil || strings.ContainsAny(s, "/\\\x00") {
			return "", false
		}
		switch s {
		case ".":
		case "..":
			if len(segs) == 0 {
				return "", false
			}
			segs = segs[:len(segs)-1]
		default:
			segs = append(segs, s)
		}
	}
	out := strings.Join(segs, "/")
	if _, err := ParsePage(out); err != nil {
		return "", false
	}
	return out, true
}

// splitSuffix separates "#part" and "?query" from the path of a destination.
func splitSuffix(dest string) (path, suffix string) {
	if i := strings.IndexAny(dest, "#?"); i >= 0 {
		return dest[:i], dest[i:]
	}
	return dest, ""
}

// Relative is the link destination from page from to page to (both page paths, from has at least one name).
func Relative(from, to []string) string {
	dir := from[:len(from)-1]
	common := 0
	for common < len(dir) && common < len(to)-1 && dir[common] == to[common] {
		common++
	}
	var parts []string
	for i := common; i < len(dir); i++ {
		parts = append(parts, "..")
	}
	for _, s := range to[common:] {
		parts = append(parts, url.PathEscape(s))
	}
	return strings.Join(parts, "/") + ".md"
}

// Refs is the list of page paths a text links to, each once, sorted.
func Refs(from []string, text string) []string {
	seen := map[string]bool{}
	for _, l := range ScanLinks(text) {
		if t, ok := Resolve(from, text[l.Start:l.End]); ok {
			seen[t] = true
		}
	}
	out := make([]string, 0, len(seen))
	for t := range seen {
		out = append(out, t)
	}
	sort.Strings(out)
	return out
}

// IsValidSourceID reports whether id is a 32-character lowercase hex source identifier.
func IsValidSourceID(id string) bool {
	if len(id) != 32 {
		return false
	}
	for i := 0; i < len(id); i++ {
		c := id[i]
		if !((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f')) {
			return false
		}
	}
	return true
}

// AppendSourceLink appends a portable Markdown link to a stored source original under an Attachments section.
// It is idempotent: if the source link is already present in text, it returns text unchanged and false.
func AppendSourceLink(text, name, sourceID string) (string, bool) {
	if !IsValidSourceID(sourceID) {
		return text, false
	}
	dest := "/api/sources/" + sourceID + "/original"
	if strings.Contains(text, dest) {
		return text, false
	}
	label := strings.TrimSpace(strings.NewReplacer("[", "(", "]", ")", "\r", " ", "\n", " ").Replace(name))
	if label == "" {
		label = "attachment"
	}
	bullet := "- [" + label + "](" + dest + ")"
	trimmed := strings.TrimRight(text, "\r\n")
	if trimmed == "" {
		return "## Attachments\n\n" + bullet + "\n", true
	}
	if endsInAttachmentsSection(trimmed) {
		sep := "\n"
		if strings.HasSuffix(trimmed, "## Attachments") {
			sep = "\n\n"
		}
		return trimmed + sep + bullet + "\n", true
	}
	return trimmed + "\n\n## Attachments\n\n" + bullet + "\n", true
}

func endsInAttachmentsSection(trimmed string) bool {
	lastH2 := ""
	for _, line := range strings.Split(trimmed, "\n") {
		t := strings.TrimSpace(line)
		if strings.HasPrefix(t, "## ") {
			lastH2 = t
		}
	}
	return lastH2 == "## Attachments"
}
