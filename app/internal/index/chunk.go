// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package index

import (
	"fmt"
	"strings"
	"unicode"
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
	var out []Chunk
	for i, text := range pages {
		loc := fmt.Sprintf("Page %d", i+1)
		out = append(out, windows(loc, text)...)
		if len(out) >= maxChunks {
			break
		}
	}
	return atLeastOne(out)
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
	text = strings.TrimSpace(text)
	if text == "" {
		return nil
	}
	r := []rune(text)
	var out []Chunk
	for len(r) > maxChunkRunes {
		cut := cutPoint(r)
		out = append(out, Chunk{Loc: loc, Body: strings.TrimSpace(string(r[:cut]))})
		r = []rune(strings.TrimLeftFunc(string(r[cut:]), unicode.IsSpace))
	}
	if len(r) > 0 {
		out = append(out, Chunk{Loc: loc, Body: string(r)})
	}
	return out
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
