// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package index

import (
	"errors"
	"strings"
	"unicode"
	"unicode/utf8"
)

// ErrInvalid is returned for an empty query or one that is too long.
var ErrInvalid = errors.New("invalid search query")

const (
	maxQueryRunes = 200
	maxTerms      = 12
	// minTrigram: the trigram tokenizer cannot match a word of fewer runes; those words take the contains path.
	minTrigram = 3
)

// term is one word or one quoted phrase of the query.
type term struct {
	text   string
	phrase bool
}

func (t term) long() bool { return utf8.RuneCountInString(t.text) >= minTrigram }

// parseQuery reads words and "quoted phrases". User text never reaches MATCH unquoted: every term is quoted again.
func parseQuery(q string) ([]term, error) {
	q = strings.TrimSpace(q)
	if q == "" || utf8.RuneCountInString(q) > maxQueryRunes {
		return nil, ErrInvalid
	}
	var out []term
	rs := []rune(q)
	for i := 0; i < len(rs) && len(out) < maxTerms; {
		switch {
		case unicode.IsSpace(rs[i]):
			i++
		case rs[i] == '"':
			j := i + 1
			for j < len(rs) && rs[j] != '"' {
				j++
			}
			if t := strings.Join(strings.Fields(string(rs[i+1:j])), " "); t != "" {
				out = append(out, term{text: t, phrase: true})
			}
			i = j + 1
		default:
			j := i
			for j < len(rs) && !unicode.IsSpace(rs[j]) && rs[j] != '"' {
				j++
			}
			if t := strings.TrimFunc(string(rs[i:j]), isEdgePunct); t != "" {
				out = append(out, term{text: t})
			}
			i = j
		}
	}
	if len(out) == 0 {
		return nil, ErrInvalid
	}
	return out, nil
}

// isEdgePunct drops punctuation around a word ("bank," or "(plan)") but keeps what sits inside identifiers and paths.
func isEdgePunct(r rune) bool { return !unicode.IsLetter(r) && !unicode.IsDigit(r) && r != '_' }

func quote(s string) string { return `"` + strings.ReplaceAll(s, `"`, `""`) + `"` }

func join(terms []term, op string, f func(term) string) string {
	parts := make([]string, 0, len(terms))
	for _, t := range terms {
		parts = append(parts, f(t))
	}
	return strings.Join(parts, " "+op+" ")
}

func split(terms []term) (long, short []term) {
	for _, t := range terms {
		if t.long() {
			long = append(long, t)
		} else {
			short = append(short, t)
		}
	}
	return long, short
}

// Shape is what a query looks like, which decides the arms that answer it.
type Shape int

const (
	// ShapeLookup is a name, an identifier or a phrase: the lexical arms answer it.
	ShapeLookup Shape = iota
	// ShapeQuestion is a question in words: the semantic arm joins the fusion once there is one.
	ShapeQuestion
)

var questionWords = map[string]bool{
	"what": true, "why": true, "how": true, "when": true, "where": true, "which": true, "who": true,
	"does": true, "do": true, "is": true, "are": true, "can": true, "should": true,
}

// QueryShape is the router: a leading question word or a trailing question mark makes a question. The rule is
// fitted to the questions of the yardstick (research/73-search-index.md); real queries have to confirm it.
func QueryShape(q string) Shape {
	q = strings.TrimSpace(q)
	if strings.HasSuffix(q, "?") {
		return ShapeQuestion
	}
	first, _, _ := strings.Cut(strings.ToLower(q), " ")
	if questionWords[first] && strings.Contains(q, " ") {
		return ShapeQuestion
	}
	return ShapeLookup
}
