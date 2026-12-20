// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package index

import (
	"strings"
	"unicode"
	"unicode/utf8"
)

// correctionOn is a variable so that the latency test can measure the search with and without correction.
var correctionOn = true

const (
	// minFuzzyRunes: a word shorter than this is not corrected. One edit changes at least a fifth of a five letter word, so
	// matches stay words of the same meaning; shorter words would match unrelated ones ("bank" and "band").
	minFuzzyRunes = 5
)

// correctTerms replaces each bare word of minFuzzyRunes or more that the index does not know with the word of the
// index that is one edit away (an insertion, a deletion, a substitution, or two swapped neighbours) and that is in the
// most chunks. The search then runs as if the corrected word had been typed, so its ranking is the ranking of an exact
// query. A word the index knows (as a stem or by prefix, the way the search matches it) is never changed, and an
// exact query is returned as it is.
func (ix *Index) correctTerms(terms []term) ([]term, error) {
	var out []term
	var vocab []vocabEntry
	if !correctionOn {
		return terms, nil
	}
	for i, t := range terms {
		w := strings.Map(unicode.ToLower, t.text)
		if t.phrase || utf8.RuneCountInString(w) < minFuzzyRunes || !allLetters(w) {
			continue
		}
		known, err := ix.knownWord(w)
		if err != nil {
			return nil, err
		}
		if known {
			continue
		}
		if vocab == nil {
			if vocab, err = ix.vocabulary(); err != nil {
				return nil, err
			}
		}
		if near := nearestWord(w, vocab); near != "" {
			if out == nil {
				out = append([]term(nil), terms...)
			}
			out[i] = term{text: near}
		}
	}
	if out == nil {
		return terms, nil
	}
	return out, nil
}

// knownWord reports whether the porter table has a stem that w equals or starts with (an inflected form), or a word
// that begins with w (the search as typed).
func (ix *Index) knownWord(w string) (bool, error) {
	r := []rune(w)
	args := []any{}
	for k := len(r); k >= len(r)-3 && k >= 3; k-- {
		args = append(args, string(r[:k]))
	}
	var n int
	q := "SELECT count(*) FROM (SELECT 1 FROM por_v WHERE term IN (" + placeholders(len(args)) + ") LIMIT 1)"
	if err := ix.db.QueryRow(q, args...).Scan(&n); err != nil || n > 0 {
		return n > 0, err
	}
	err := ix.db.QueryRow("SELECT count(*) FROM (SELECT 1 FROM por_v WHERE term >= ? AND term < ? LIMIT 1)", w, w+"\U0010ffff").Scan(&n)
	return n > 0, err
}

type vocabEntry struct {
	term string
	docs int
}

// vocabulary lists the stems of the porter table with the number of chunks that hold each.
func (ix *Index) vocabulary() ([]vocabEntry, error) {
	ix.vocabMu.Lock()
	defer ix.vocabMu.Unlock()
	if gen := ix.gen.Load(); ix.vocab != nil && ix.vocabGen == gen {
		return ix.vocab, nil
	}
	gen := ix.gen.Load()
	v, err := ix.readVocabulary()
	if err == nil {
		ix.vocab, ix.vocabGen = v, gen
	}
	return v, err
}

func (ix *Index) readVocabulary() ([]vocabEntry, error) {
	rows, err := ix.db.Query("SELECT term, doc FROM por_v")
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	var out []vocabEntry
	for rows.Next() {
		var e vocabEntry
		if err := rows.Scan(&e.term, &e.docs); err != nil {
			return nil, err
		}
		out = append(out, e)
	}
	return out, rows.Err()
}

// nearestWord picks, among the vocabulary words within one edit of w, the one in the most chunks (ties: alphabetical).
// Both sides are folded first (foldKey), so the sharp s and ss are one spelling and a letter with a diaeresis and its
// plain form differ by nothing. If no word is near, w is tried with the German transcriptions ae, oe, ue, which fold
// to a, o, u.
func nearestWord(w string, vocab []vocabEntry) string {
	if best := nearestFolded(foldKey(w), w, vocab); best != "" {
		return best
	}
	if c := umlautTranscription.Replace(w); c != w {
		return nearestFolded(foldKey(c), w, vocab)
	}
	return ""
}

func nearestFolded(key, w string, vocab []vocabEntry) string {
	n := utf8.RuneCountInString(key)
	best, bestDocs := "", 0
	for _, v := range vocab {
		if v.term == w {
			continue
		}
		k := foldKey(v.term)
		if m := utf8.RuneCountInString(k); m < n-1 || m > n+1 || !withinOneEdit(key, k) {
			continue
		}
		if v.docs > bestDocs || (v.docs == bestDocs && v.term < best) {
			best, bestDocs = v.term, v.docs
		}
	}
	return best
}

// umlautTranscription is how German is typed without umlauts (Mueller for the name with u-diaeresis).
var umlautTranscription = strings.NewReplacer("ae", "a", "oe", "o", "ue", "u")

// diacritics maps the letters the porter table folds (unicode61 with remove_diacritics 2) and the sharp s, which it keeps.
var diacritics = strings.NewReplacer(
	"\u00df", "ss", "\u00e4", "a", "\u00f6", "o", "\u00fc", "u", "\u00e9", "e", "\u00e8", "e", "\u00ea", "e", "\u00e1", "a", "\u00e0", "a", "\u00e2", "a",
	"\u00ed", "i", "\u00f3", "o", "\u00f4", "o", "\u00fa", "u", "\u00e7", "c", "\u00f1", "n")

// foldKey is the form in which two spellings of one German or French word compare equal.
func foldKey(s string) string { return diacritics.Replace(strings.ToLower(s)) }

// withinOneEdit reports whether a and b differ by at most one insertion, deletion, substitution, or swap of neighbours.
func withinOneEdit(a, b string) bool {
	x, y := []rune(a), []rune(b)
	if len(x) > len(y) {
		x, y = y, x
	}
	if len(y)-len(x) > 1 {
		return false
	}
	i := 0
	for i < len(x) && x[i] == y[i] {
		i++
	}
	if i == len(x) {
		return true // equal, or y has one more rune at the end
	}
	switch {
	case len(x) == len(y):
		if string(x[i+1:]) == string(y[i+1:]) {
			return true // substitution
		}
		return i+1 < len(x) && x[i] == y[i+1] && x[i+1] == y[i] && string(x[i+2:]) == string(y[i+2:])
	default:
		return string(x[i:]) == string(y[i+1:]) // one rune inserted in y
	}
}

// allLetters: identifiers, paths, versions, and numbers are looked up exactly, never corrected.
func allLetters(w string) bool {
	for _, r := range w {
		if !unicode.IsLetter(r) {
			return false
		}
	}
	return true
}
