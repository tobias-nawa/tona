// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package index

import (
	"fmt"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"unicode"
)

const (
	rrfK       = 60  // as in bench/retrieval
	candidates = 100 // per arm before the fusion
)

// maxTriTerms: a query of more long words than this is a pasted sentence; only the porter arm answers it. Ranking the
// trigram match sets of a sentence took 150 to 190 ms at 18,000 chunks, the porter arm 15 ms, and the ranking stays within
// -0.0035 MRR@10 (research/measurements/2026-11-30-search-lexical-latency.md). A variable so that the yardstick test can vary it.
var maxTriTerms = 6

// Arm is a list of chunk ids, best first, for a query. The two lexical arms are built in; the semantic arm of the
// next stage registers through SetSemantic.
type Arm interface {
	Name() string
	Rank(query string, kinds []string, limit int) ([]int64, error)
}

// SetSemantic adds an arm that joins the fusion for questions (the router, QueryShape).
func (ix *Index) SetSemantic(a Arm) {
	ix.mu.Lock()
	defer ix.mu.Unlock()
	ix.semantic = append(ix.semantic, a)
}

// Options narrow a search. Limit is per kind, so many notes cannot push every chat out of the list.
type Options struct {
	Kinds []string // none: all
	Limit int      // hits per kind, default 5
}

// Hit is the best chunk of one source.
type Hit struct {
	Kind    string  `json:"kind"`
	Src     string  `json:"src"`
	Title   string  `json:"title"`
	Loc     string  `json:"loc,omitempty"`
	Page    int     `json:"page,omitempty"`
	Snippet string  `json:"snippet"`
	Body    string  `json:"-"` // full chunk body for in-process callers (e.g. PrivacyGuard); omitted from JSON API
	Score   float64 `json:"score"`
}

const snippetRunes = 160

// headingMark: the # of a Markdown heading is syntax, not text to read in a hit.
var headingMark = regexp.MustCompile(`(?m)^#{1,6}[ \t]+`)

// Search fuses the trigram list and the porter list by reciprocal rank and shows each source once, with its best chunk.
func (ix *Index) Search(query string, opt Options) ([]Hit, error) {
	terms, err := parseQuery(query)
	if err != nil {
		return nil, err
	}
	if opt.Limit <= 0 {
		opt.Limit = 5
	}
	lists := [][]int64{}
	for _, f := range []func([]term, []string) ([]int64, error){ix.triArm, ix.porArm} {
		ids, err := f(terms, opt.Kinds)
		if err != nil {
			return nil, err
		}
		lists = append(lists, ids)
	}
	if QueryShape(query) == ShapeQuestion {
		ix.mu.Lock()
		arms := append([]Arm(nil), ix.semantic...)
		ix.mu.Unlock()
		for _, a := range arms {
			ids, err := a.Rank(query, opt.Kinds, candidates)
			if err != nil {
				return nil, fmt.Errorf("%s arm: %w", a.Name(), err)
			}
			lists = append(lists, ids)
		}
	}
	return ix.fuse(lists, terms, opt)
}

func fusedOrder(lists [][]int64) ([]int64, map[int64]float64) {
	score := map[int64]float64{}
	for _, l := range lists {
		for rank, id := range l {
			score[id] += 1 / float64(rrfK+rank+1)
		}
	}
	ids := make([]int64, 0, len(score))
	for id := range score {
		ids = append(ids, id)
	}
	sort.Slice(ids, func(i, j int) bool {
		if score[ids[i]] != score[ids[j]] {
			return score[ids[i]] > score[ids[j]]
		}
		return ids[i] < ids[j]
	})
	return ids, score
}

func (ix *Index) fuse(lists [][]int64, terms []term, opt Options) ([]Hit, error) {
	ids, score := fusedOrder(lists)
	if len(ids) == 0 {
		return nil, nil
	}
	args := make([]any, len(ids))
	for i, id := range ids {
		args[i] = id
	}
	rows, err := ix.db.Query("SELECT id, kind, src, loc, title, body FROM chunks WHERE id IN ("+placeholders(len(ids))+")", args...)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	byID := map[int64]Hit{}
	for rows.Next() {
		var id int64
		var h Hit
		var body string
		if err := rows.Scan(&id, &h.Kind, &h.Src, &h.Loc, &h.Title, &body); err != nil {
			return nil, err
		}
		h.Score = score[id]
		h.Body = body
		h.Snippet = snippet(body, h.Loc, terms)
		if h.Kind == KindDocument {
			h.Page = parsePageLoc(h.Loc)
		}
		byID[id] = h
	}
	if err := rows.Err(); err != nil {
		return nil, err
	}
	seen := map[[2]string]bool{}
	perKind := map[string]int{}
	var out []Hit
	for _, id := range ids {
		h, ok := byID[id]
		key := [2]string{h.Kind, h.Src}
		if !ok || seen[key] || perKind[h.Kind] >= opt.Limit {
			continue
		}
		seen[key] = true
		perKind[h.Kind]++
		out = append(out, h)
	}
	return out, nil
}

// triArm lists the chunks that contain every long term as a substring (best bm25 first), then those that contain
// some of them. Words under three runes cannot be matched by trigrams and filter on the text itself.
func (ix *Index) triArm(terms []term, kinds []string) ([]int64, error) {
	long, short := split(terms)
	if len(long) == 0 {
		return ix.scan(short, kinds)
	}
	if len(long) > maxTriTerms {
		return nil, nil // a pasted sentence: the porter arm answers it
	}
	and, err := ix.fts("tri", join(long, "AND", func(t term) string { return quote(t.text) }), short, kinds)
	if err != nil || len(long) == 1 {
		return and, err
	}
	or, err := ix.fts("tri", join(long, "OR", func(t term) string { return quote(t.text) }), short, kinds)
	return appendNew(and, or), err
}

// porArm matches whole words after stemming; the last bare word also matches as a prefix, for the search as typed.
func (ix *Index) porArm(terms []term, kinds []string) ([]int64, error) {
	parts := make([]string, len(terms))
	for i, t := range terms {
		parts[i] = quote(t.text)
		if i == len(terms)-1 && !t.phrase {
			parts[i] += "*"
		}
	}
	and, err := ix.fts("por", strings.Join(parts, " AND "), nil, kinds)
	if err != nil || len(terms) == 1 {
		return and, err
	}
	or, err := ix.fts("por", strings.Join(parts, " OR "), nil, kinds)
	return appendNew(and, or), err
}

func appendNew(first, more []int64) []int64 {
	seen := make(map[int64]bool, len(first))
	for _, id := range first {
		seen[id] = true
	}
	for _, id := range more {
		if !seen[id] {
			first = append(first, id)
		}
	}
	return first
}

func kindFilter(kinds []string, args *[]any) string {
	if len(kinds) == 0 {
		return ""
	}
	for _, k := range kinds {
		*args = append(*args, k)
	}
	return " AND c.kind IN (" + placeholders(len(kinds)) + ")"
}

func containsFilter(short []term, args *[]any) string {
	var b strings.Builder
	for _, t := range short {
		b.WriteString(" AND instr(ulower(c.title || ' ' || c.body), ?) > 0")
		*args = append(*args, strings.Map(unicode.ToLower, t.text))
	}
	return b.String()
}

// fts runs one MATCH. table is a constant of this package; the match string is built from quoted terms only.
func (ix *Index) fts(table, match string, short []term, kinds []string) ([]int64, error) {
	args := []any{match}
	q := "SELECT " + table + ".rowid FROM " + table + " JOIN chunks c ON c.id = " + table + ".rowid WHERE " + table + " MATCH ?" +
		containsFilter(short, &args) + kindFilter(kinds, &args) +
		" ORDER BY bm25(" + table + ", 4.0, 1.0) LIMIT ?"
	args = append(args, candidates)
	return ix.ids(q, args)
}

// scan answers a query of short words only: no trigram exists, so the text is read.
func (ix *Index) scan(short []term, kinds []string) ([]int64, error) {
	var args []any
	q := "SELECT c.id FROM chunks c WHERE 1" + containsFilter(short, &args) + kindFilter(kinds, &args) + " ORDER BY c.id LIMIT ?"
	args = append(args, candidates)
	return ix.ids(q, args)
}

func (ix *Index) ids(q string, args []any) ([]int64, error) {
	rows, err := ix.db.Query(q, args...)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	var out []int64
	for rows.Next() {
		var id int64
		if err := rows.Scan(&id); err != nil {
			return nil, err
		}
		out = append(out, id)
	}
	return out, rows.Err()
}

// snippet shows about snippetRunes runes of body around the first term it contains, on one line.
func snippet(body, loc string, terms []term) string {
	r := []rune(headingMark.ReplaceAllString(dropHeading(body, loc), ""))
	low := make([]rune, len(r))
	for i, c := range r {
		low[i] = unicode.ToLower(c)
	}
	at := -1
	for _, t := range terms {
		if i := indexRunes(low, []rune(strings.Map(unicode.ToLower, t.text))); i >= 0 && (at < 0 || i < at) {
			at = i
		}
	}
	start := 0
	if at > snippetRunes/4 {
		start = at - snippetRunes/4
	}
	end := min(len(r), start+snippetRunes)
	s := strings.Join(strings.Fields(string(r[start:end])), " ")
	if start > 0 {
		s = "…" + s
	}
	if end < len(r) {
		s += "…"
	}
	return s
}

func indexRunes(hay, needle []rune) int {
	if len(needle) == 0 {
		return -1
	}
	for i := 0; i+len(needle) <= len(hay); i++ {
		j := 0
		for j < len(needle) && hay[i+j] == needle[j] {
			j++
		}
		if j == len(needle) {
			return i
		}
	}
	return -1
}

// dropHeading removes a first line that is the heading the hit already names, so the hit does not say it twice
// ("Keller" as the title and "Keller" again at the start of the text). A body that is only the heading stays.
func dropHeading(body, loc string) string {
	first, rest, ok := strings.Cut(body, "\n")
	if h, isHeading := heading(first); ok && isHeading && h == loc && strings.TrimSpace(rest) != "" {
		return rest
	}
	return body
}

func parsePageLoc(loc string) int {
	if !strings.HasPrefix(loc, "Page ") {
		return 0
	}
	n, err := strconv.Atoi(strings.TrimPrefix(loc, "Page "))
	if err != nil || n < 1 {
		return 0
	}
	return n
}
