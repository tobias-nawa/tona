// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Package mdplain turns Markdown into the plain words a reader sees, for the snippets of search hits: no heading
// marks, emphasis stars, code ticks, list bullets, quote marks, or link syntax.
package mdplain

import (
	"regexp"
	"strings"
)

var (
	fence      = regexp.MustCompile("(?m)^[ \t]*(```|~~~)[^\n]*$")
	tableRule  = regexp.MustCompile(`(?m)^[ \t]*\|?[ \t]*:?-{2,}:?[ \t]*(\|[ \t]*:?-{2,}:?[ \t]*)*\|?[ \t]*$`)
	linePrefix = regexp.MustCompile(`(?m)^[ \t]*(?:#{1,6}[ \t]+|>[ \t]?|(?:[-*+]|\d+[.)])[ \t]+(?:\[[ xX]\][ \t]+)?)+`)
	image      = regexp.MustCompile(`!\[([^\]\n]*)\]\([^)\n]*\)`)
	link       = regexp.MustCompile(`\[([^\]\n]+)\]\([^)\n]*\)`)
	autolink   = regexp.MustCompile(`<((?:https?|mailto):[^>\s]+)>`)
	code       = regexp.MustCompile("`+([^`\n]+)`+")
	strong     = regexp.MustCompile(`(\*\*|__)([^\n]+?)(\*\*|__)`)
	strike     = regexp.MustCompile(`~~([^\n]+?)~~`)
	// Single marks need a boundary on both sides so snake_case names and 2*3*4 stay as they are.
	starEm  = regexp.MustCompile(`(^|[^*\p{L}\p{N}])\*([^*\n]+?)\*([^*\p{L}\p{N}]|$)`)
	underEm = regexp.MustCompile(`(^|[^_\p{L}\p{N}])_([^_\n]+?)_([^_\p{L}\p{N}]|$)`)
)

// Strip removes Markdown syntax from text and keeps the words and the line breaks.
func Strip(text string) string {
	s := fence.ReplaceAllString(text, "")
	s = tableRule.ReplaceAllString(s, "")
	s = linePrefix.ReplaceAllString(s, "")
	s = image.ReplaceAllString(s, "$1")
	s = link.ReplaceAllString(s, "$1")
	s = autolink.ReplaceAllString(s, "$1")
	s = code.ReplaceAllString(s, "$1")
	s = strong.ReplaceAllString(s, "$2")
	s = strike.ReplaceAllString(s, "$1")
	s = starEm.ReplaceAllString(s, "$1$2$3")
	s = underEm.ReplaceAllString(s, "$1$2$3")
	return strings.ReplaceAll(s, "|", " ")
}
