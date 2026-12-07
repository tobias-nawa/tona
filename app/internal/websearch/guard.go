// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package websearch

import (
	"fmt"
	"net/url"
	"regexp"
	"strings"
	"unicode"
)

// LocalHit is one candidate match from the user's local notes or documents index.
type LocalHit struct {
	Kind    string // "note" or "document"
	Src     string
	Title   string
	Text    string // full chunk text or snippet
	Snippet string
}

// LocalSearcher searches the user's local notes and documents index for potential private data overlap.
type LocalSearcher interface {
	SearchLocal(query string, limit int) ([]LocalHit, error)
}

// LeakMatch describes one local note or document whose text overlapped an outgoing query or URL.
type LeakMatch struct {
	Kind    string `json:"kind"`
	Title   string `json:"title"`
	Matched string `json:"matched"`
}

// GuardResult reports whether the automatic privacy guard requires user approval before sending a request.
type GuardResult struct {
	Triggered bool        `json:"triggered"`
	Reason    string      `json:"reason,omitempty"`
	Matches   []LeakMatch `json:"matches,omitempty"`
}

// PrivacyGuard checks outgoing queries and URLs against the user's local notes and documents.
// Even when "always skip this step" is enabled, a triggered guard forces an explicit approval prompt.
type PrivacyGuard struct {
	Local LocalSearcher
}

var (
	encodedBlobRe = regexp.MustCompile(`^[A-Za-z0-9+/=_-]{28,}$`)
	stopWords     = map[string]bool{
		"about": true, "after": true, "again": true, "against": true, "because": true, "before": true,
		"between": true, "could": true, "during": true, "every": true, "first": true, "found": true,
		"from": true, "have": true, "https": true, "into": true, "latest": true, "notes": true,
		"other": true, "please": true, "search": true, "should": true, "since": true, "some": true,
		"their": true, "there": true, "these": true, "thing": true, "think": true, "those": true,
		"through": true, "under": true, "using": true, "what": true, "when": true, "where": true,
		"which": true, "while": true, "with": true, "would": true, "your": true,
	}
)

// CheckQueries inspects a list of proposed search queries for distinctive local document/note overlap or encoded blobs.
func (g *PrivacyGuard) CheckQueries(queries []string) GuardResult {
	var all []LeakMatch
	seen := map[string]bool{}
	var encoded string
	for _, q := range queries {
		if blob := findEncodedBlob(q); blob != "" && encoded == "" {
			encoded = blob
		}
		for _, m := range g.checkText(q) {
			key := m.Kind + "|" + m.Title + "|" + m.Matched
			if !seen[key] {
				seen[key] = true
				all = append(all, m)
			}
		}
	}
	return summarizeGuard(all, encoded)
}

// CheckURL inspects an outgoing URL (host, path, and query string) for local document/note overlap or encoded blobs.
func (g *PrivacyGuard) CheckURL(rawURL string) GuardResult {
	u, err := url.Parse(rawURL)
	if err != nil {
		return GuardResult{}
	}
	parts := []string{u.Hostname(), u.Path, u.RawQuery}
	combined := strings.Join(parts, " ")
	decoded, err := url.QueryUnescape(combined)
	if err == nil {
		combined = decoded
	}
	blob := findEncodedBlob(u.RawQuery)
	if blob == "" {
		blob = findEncodedBlob(u.Path)
	}
	return summarizeGuard(g.checkText(combined), blob)
}

func summarizeGuard(matches []LeakMatch, encoded string) GuardResult {
	if len(matches) > 0 {
		first := matches[0]
		kindLabel := "note"
		if first.Kind == "document" {
			kindLabel = "document"
		}
		reason := fmt.Sprintf("Contains text matching your %s %q (%s).", kindLabel, first.Title, first.Matched)
		return GuardResult{Triggered: true, Reason: reason, Matches: matches}
	}
	if encoded != "" {
		return GuardResult{
			Triggered: true,
			Reason:    "Contains a long encoded or high-entropy token that needs review before sending.",
		}
	}
	return GuardResult{}
}

func (g *PrivacyGuard) checkText(text string) []LeakMatch {
	if g == nil || g.Local == nil {
		return nil
	}
	clean := strings.TrimSpace(text)
	if clean == "" {
		return nil
	}
	tokens := extractTokens(clean)
	if len(tokens) == 0 {
		return nil
	}
	candidates := g.gatherCandidates(clean, tokens)
	if len(candidates) == 0 {
		return nil
	}
	phrases := extractPhrases(tokens)
	idents := extractIdentifiers(tokens)
	words := extractContentWords(tokens)
	var matches []LeakMatch
	for _, hit := range candidates {
		hay := normalizeForMatch(hit.Title + " " + hit.Text + " " + hit.Snippet)
		if hay == "" {
			continue
		}
		if matched := matchAgainstHit(hay, idents, phrases, words); matched != "" {
			matches = append(matches, LeakMatch{Kind: hit.Kind, Title: hit.Title, Matched: matched})
			if len(matches) >= 5 {
				break
			}
		}
	}
	return matches
}

func (g *PrivacyGuard) gatherCandidates(full string, tokens []string) []LocalHit {
	byKey := map[string]LocalHit{}
	add := func(q string) {
		hits, err := g.Local.SearchLocal(q, 5)
		if err != nil {
			return
		}
		for _, h := range hits {
			key := h.Kind + ":" + h.Src
			if _, exists := byKey[key]; !exists {
				byKey[key] = h
			}
		}
	}
	add(full)
	probed := 0
	for _, tok := range extractIdentifiers(tokens) {
		add(tok)
		probed++
		if probed >= 4 {
			break
		}
	}
	out := make([]LocalHit, 0, len(byKey))
	for _, h := range byKey {
		out = append(out, h)
	}
	return out
}

func matchAgainstHit(hay string, idents, phrases, words []string) string {
	for _, id := range idents {
		if containsToken(hay, id) {
			return id
		}
	}
	for _, ph := range phrases {
		if strings.Contains(hay, ph) {
			return ph
		}
	}
	var hitWords []string
	for _, w := range words {
		if containsToken(hay, w) {
			hitWords = append(hitWords, w)
			if len(hitWords) >= 2 {
				return strings.Join(hitWords, ", ")
			}
		}
	}
	return ""
}

func containsToken(hay, needle string) bool {
	if needle == "" {
		return false
	}
	idx := strings.Index(hay, needle)
	for idx >= 0 {
		beforeOK := idx == 0 || !isWordChar(rune(hay[idx-1]))
		end := idx + len(needle)
		afterOK := end == len(hay) || !isWordChar(rune(hay[end]))
		if beforeOK && afterOK {
			return true
		}
		next := strings.Index(hay[idx+1:], needle)
		if next < 0 {
			return false
		}
		idx += 1 + next
	}
	return false
}

func isWordChar(r rune) bool {
	return unicode.IsLetter(r) || unicode.IsDigit(r)
}

func normalizeForMatch(s string) string {
	var b strings.Builder
	prevSpace := true
	for _, r := range strings.ToLower(s) {
		if unicode.IsSpace(r) {
			if !prevSpace {
				b.WriteByte(' ')
				prevSpace = true
			}
			continue
		}
		b.WriteRune(r)
		prevSpace = false
	}
	return strings.TrimSpace(b.String())
}

func extractTokens(s string) []string {
	raw := strings.FieldsFunc(s, func(r rune) bool {
		return unicode.IsSpace(r) || strings.ContainsRune(`"'()[]{}<>,;!?`, r)
	})
	out := make([]string, 0, len(raw))
	for _, t := range raw {
		t = strings.Trim(strings.ToLower(t), ".:/")
		if t != "" {
			out = append(out, t)
		}
	}
	return out
}

func extractIdentifiers(tokens []string) []string {
	var out []string
	seen := map[string]bool{}
	for _, t := range tokens {
		if len(t) < 4 || seen[t] {
			continue
		}
		if isDistinctiveIdentifier(t) {
			seen[t] = true
			out = append(out, t)
		}
	}
	return out
}

func tokenClasses(t string) (hasDigit, hasLetter, hasSpecial bool) {
	for _, r := range t {
		if unicode.IsDigit(r) {
			hasDigit = true
		} else if unicode.IsLetter(r) {
			hasLetter = true
		} else if r == '@' || r == '_' || r == '-' || r == '.' {
			hasSpecial = true
		}
	}
	return hasDigit, hasLetter, hasSpecial
}

func isDistinctiveIdentifier(t string) bool {
	hasDigit, hasLetter, hasSpecial := tokenClasses(t)
	if strings.ContainsRune(t, '@') && hasLetter {
		return true
	}
	if hasDigit && (hasLetter || hasSpecial || len(t) >= 5) {
		return true
	}
	return hasSpecial && hasLetter && len(t) >= 8
}

func extractPhrases(tokens []string) []string {
	var out []string
	for i := 0; i+1 < len(tokens); i++ {
		a, b := tokens[i], tokens[i+1]
		if len(a) < 3 || len(b) < 3 {
			continue
		}
		if stopWords[a] && stopWords[b] {
			continue
		}
		ph := a + " " + b
		if len(ph) >= 8 {
			out = append(out, ph)
		}
	}
	return out
}

func extractContentWords(tokens []string) []string {
	var out []string
	seen := map[string]bool{}
	for _, t := range tokens {
		if len([]rune(t)) < 5 || stopWords[t] || seen[t] {
			continue
		}
		seen[t] = true
		out = append(out, t)
	}
	return out
}

func findEncodedBlob(s string) string {
	for _, part := range strings.FieldsFunc(s, func(r rune) bool {
		return unicode.IsSpace(r) || strings.ContainsRune(`/?&=#:;,"'`, r)
	}) {
		if !encodedBlobRe.MatchString(part) {
			continue
		}
		if hasHighDiversity(part) {
			return part
		}
	}
	return ""
}

func hasHighDiversity(s string) bool {
	var upper, lower, digit int
	uniq := map[rune]bool{}
	for _, r := range s {
		uniq[r] = true
		switch {
		case r >= 'A' && r <= 'Z':
			upper++
		case r >= 'a' && r <= 'z':
			lower++
		case r >= '0' && r <= '9':
			digit++
		}
	}
	classes := 0
	if upper > 0 {
		classes++
	}
	if lower > 0 {
		classes++
	}
	if digit > 0 {
		classes++
	}
	return classes >= 2 && len(uniq) >= 12
}
