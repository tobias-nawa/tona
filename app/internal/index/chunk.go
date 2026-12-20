// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package index

import (
	"fmt"
	"strings"
	"unicode"
	"unicode/utf8"
)

const (
	// maxChunkRunes: about 400 tokens, the size the later embedders take; one heading block or one turn per chunk
	// unless it is longer.
	maxChunkRunes = 1500
	// maxChunks caps one source, so a hostile or huge chat cannot grow the index without bound.
	maxChunks = 2000
)

// NoteChunks splits a Markdown page into one chunk per heading block (a heading inside a code fence does not start
// one). A page without text still gets one empty chunk, so its name is searchable.
func NoteChunks(text string) []Chunk {
	var out []Chunk
	loc := ""
	var block []string
	fence := false
	flush := func() {
		out = append(out, windows(loc, strings.Join(block, "\n"))...)
		block = block[:0]
	}
	for _, line := range strings.Split(text, "\n") {
		trimmed := strings.TrimSpace(line)
		if strings.HasPrefix(trimmed, "```") || strings.HasPrefix(trimmed, "~~~") {
			fence = !fence
		}
		if h, ok := heading(line); ok && !fence {
			flush()
			loc = h
		}
		block = append(block, line)
	}
	flush()
	return atLeastOne(out)
}

func heading(line string) (string, bool) {
	n := 0
	for n < len(line) && line[n] == '#' {
		n++
	}
	if n == 0 || n > 6 || n >= len(line) || line[n] != ' ' {
		return "", false
	}
	return strings.TrimSpace(strings.TrimRight(line[n:], "# ")), true
}

// ChatChunks makes one chunk per message, split into windows when it is long; Loc names the speaker.
func ChatChunks(roles, contents []string) []Chunk {
	var out []Chunk
	for i, c := range contents {
		out = append(out, windows(roles[i], c)...)
		if len(out) >= maxChunks {
			break
		}
	}
	return atLeastOne(out)
}

// PageChunks makes one or more chunks per document page; Loc records "Page N" (1-based) so search hits jump to the page.
func PageChunks(pages []string) []Chunk {
	out, _ := pageChunks(pages)
	return atLeastOne(out)
}

// MayHitChunkCap is a cheap test for whether pages holding totalBytes of text could reach the chunk cap: a page makes
// at least one chunk, and a chunk holds at least half of maxChunkRunes runes unless it is the last of its page.
func MayHitChunkCap(pages, totalBytes int) bool {
	const extraPages = 2 // file name and structured data, which the document sync appends
	return pages+extraPages+totalBytes/(maxChunkRunes/2) >= maxChunks
}

// PageSearchLimit reports whether the index holds only the start of the pages' text (the maxChunks cap) and how many
// bytes of text it holds, so the page can say so.
func PageSearchLimit(pages []string) (kept int, limited bool) {
	out, cut := pageChunks(pages)
	if !cut {
		return 0, false
	}
	for _, c := range out {
		kept += len(c.Body)
	}
	return kept, true
}

func pageChunks(pages []string) (out []Chunk, cut bool) {
	for i, text := range pages {
		if len(out) >= maxChunks {
			return out[:maxChunks], strings.TrimSpace(text) != "" || cut
		}
		loc := fmt.Sprintf("Page %d", i+1)
		w, more := windowsLimit(loc, text, maxChunks-len(out))
		out = append(out, w...)
		cut = cut || more
	}
	return out, cut
}

func atLeastOne(c []Chunk) []Chunk {
	if len(c) == 0 {
		return []Chunk{{}}
	}
	if len(c) > maxChunks {
		c = c[:maxChunks]
	}
	return c
}

// windows cuts text into chunks of at most maxChunkRunes, at a blank line when there is one, else at a space.
func windows(loc, text string) []Chunk {
	out, _ := windowsLimit(loc, text, maxChunks)
	return out
}

// windowsLimit is windows with room for at most room chunks; more reports that text was left over. It walks one rune
// slice by offset (copying the rest of the text per chunk made a 28 MB single line take minutes) and converts only
// the part that can fit: room chunks of maxChunkRunes runes of at most UTFMax bytes each.
func windowsLimit(loc, text string, room int) (out []Chunk, more bool) {
	text = strings.TrimSpace(text)
	if text == "" {
		return nil, false
	}
	if limit := room * maxChunkRunes * utf8.UTFMax; len(text) > limit {
		text, more = text[:limit], true
		for i := 0; i < utf8.UTFMax && !utf8.ValidString(text); i++ {
			text = text[:len(text)-1]
		}
	}
	r := []rune(text)
	for len(r) > maxChunkRunes && len(out) < room {
		cut := cutPoint(r)
		out = append(out, Chunk{Loc: loc, Body: strings.TrimSpace(string(r[:cut]))})
		r = r[cut:]
		skip := 0
		for skip < len(r) && unicode.IsSpace(r[skip]) {
			skip++
		}
		r = r[skip:]
	}
	if len(r) > maxChunkRunes {
		return out, true
	}
	if len(r) > 0 && len(out) < room {
		out = append(out, Chunk{Loc: loc, Body: string(r)})
	} else if len(r) > 0 {
		more = true
	}
	return out, more
}

func cutPoint(r []rune) int {
	best := -1
	for i := maxChunkRunes; i > maxChunkRunes/2; i-- {
		if r[i] == '\n' && r[i-1] == '\n' {
			return i
		}
		if best < 0 && unicode.IsSpace(r[i]) {
			best = i
		}
	}
	if best > 0 {
		return best
	}
	return maxChunkRunes
}
