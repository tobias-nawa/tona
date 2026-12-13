// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package websearch

import (
	"fmt"
	"net/url"
	"regexp"
	"strings"
	"unicode"
	"unicode/utf8"
)

// LocalHit is one candidate match from the user's local notes, documents, sources, or chat messages.
type LocalHit struct {
	Kind     string // "note", "document", "source", or "chat"
	Src      string
	Title    string
	Text     string // full chunk text or snippet
	Snippet  string
	Redacted bool // true when Title is a generic redacted label (excluded from text matching)
}

// LocalSearcher searches the user's local notes, documents, and sources index for potential private data overlap.
type LocalSearcher interface {
	SearchLocal(query string, limit int) ([]LocalHit, error)
}

// ChatLocalSearcher searches chat-local documents and sources scoped to chatID (excluded from the shared index).
type ChatLocalSearcher interface {
	SearchChatLocal(chatID, query string, limit int) ([]LocalHit, error)
}

// LeakMatch describes one local note, document, or source whose text overlapped an outgoing query or URL.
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

// PrivacyGuard checks outgoing queries and URLs against the user's local notes, documents, and sources.
// Even when "always skip this step" is enabled, a triggered guard forces an explicit approval prompt.
type PrivacyGuard struct {
	Local     LocalSearcher
	ChatLocal ChatLocalSearcher
}

const (
	guardWindowRunes = 180
	guardWindowWords = 10
)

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
	return g.CheckQueriesForChat("", queries)
}

// CheckQueriesForChat inspects proposed search queries against shared local data and chat-local docs/sources for chatID.
func (g *PrivacyGuard) CheckQueriesForChat(chatID string, queries []string) GuardResult {
	var all []LeakMatch
	seen := map[string]bool{}
	var encoded string
	var checkErr error
	for _, q := range queries {
		if blob := findEncodedBlob(q); blob != "" && encoded == "" {
			encoded = blob
		}
		hits, err := g.checkText(chatID, q)
		if err != nil && checkErr == nil {
			checkErr = err
		}
		for _, m := range hits {
			key := m.Kind + "|" + m.Title + "|" + m.Matched
			if !seen[key] {
				seen[key] = true
				all = append(all, m)
			}
		}
	}
	return summarizeGuard(all, encoded, checkErr)
}

// CheckURL inspects an outgoing URL (host, path, and query string) for local document/note overlap or encoded blobs.
func (g *PrivacyGuard) CheckURL(rawURL string) GuardResult {
	return g.CheckURLForChat("", rawURL)
}

// CheckURLForChat inspects an outgoing URL against shared local data and chat-local docs/sources for chatID.
func (g *PrivacyGuard) CheckURLForChat(chatID, rawURL string) GuardResult {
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
	hits, checkErr := g.checkText(chatID, combined)
	return summarizeGuard(hits, blob, checkErr)
}

func summarizeGuard(matches []LeakMatch, encoded string, checkErr error) GuardResult {
	if len(matches) > 0 {
		first := matches[0]
		kindLabel := "note"
		switch first.Kind {
		case "document":
			kindLabel = "document"
		case "source":
			kindLabel = "source"
		case "chat":
			kindLabel = "chat message"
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
	if checkErr != nil {
		return GuardResult{
			Triggered: true,
			Reason:    "Could not verify outgoing request against local notes, documents, and sources; review before sending.",
		}
	}
	return GuardResult{}
}

func (g *PrivacyGuard) checkText(chatID, text string) ([]LeakMatch, error) {
	if g == nil || (g.Local == nil && g.ChatLocal == nil) {
		return nil, nil
	}
	clean := strings.TrimSpace(text)
	if clean == "" {
		return nil, nil
	}
	tokens := extractTokens(clean)
	if len(tokens) == 0 {
		return nil, nil
	}
	candidates, err := g.gatherCandidates(chatID, tokens)
	if err != nil {
		return nil, err
	}
	if len(candidates) == 0 {
		return nil, nil
	}
	phrases := extractPhrases(tokens)
	idents := extractIdentifiers(tokens)
	words := extractContentWords(tokens)
	var matches []LeakMatch
	for _, hit := range candidates {
		raw := hit.Text + " " + hit.Snippet
		if !hit.Redacted {
			raw = hit.Title + " " + raw
		}
		hay := normalizeForMatch(raw)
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
	return matches, nil
}

func (g *PrivacyGuard) gatherCandidates(chatID string, tokens []string) ([]LocalHit, error) {
	byKey := map[string]LocalHit{}
	queried := map[string]bool{}
	probes := buildGuardProbes(tokens)
	for _, q := range probes {
		if err := g.probeLocalQuery(q, queried, byKey); err != nil {
			return nil, err
		}
	}
	if g.ChatLocal != nil {
		hits, err := g.ChatLocal.SearchChatLocal(strings.TrimSpace(chatID), strings.Join(tokens, " "), 50)
		if err != nil {
			return nil, err
		}
		mergeHits(byKey, hits)
	}
	out := make([]LocalHit, 0, len(byKey))
	for _, h := range byKey {
		out = append(out, h)
	}
	return out, nil
}

func buildGuardProbes(tokens []string) []string {
	probes := buildSearchWindows(tokens)
	for _, tok := range extractIdentifiers(tokens) {
		probes = append(probes, clipRunes(tok, guardWindowRunes))
	}
	for _, tok := range extractContentWords(tokens) {
		probes = append(probes, clipRunes(tok, guardWindowRunes))
	}
	return probes
}

func (g *PrivacyGuard) probeLocalQuery(q string, queried map[string]bool, byKey map[string]LocalHit) error {
	q = strings.TrimSpace(q)
	if g.Local == nil || q == "" || queried[q] {
		return nil
	}
	queried[q] = true
	hits, err := g.Local.SearchLocal(q, 5)
	if err != nil {
		return err
	}
	mergeHits(byKey, hits)
	return nil
}

func mergeHits(byKey map[string]LocalHit, hits []LocalHit) {
	for _, h := range hits {
		key := h.Kind + ":" + h.Src
		if _, exists := byKey[key]; !exists {
			byKey[key] = h
		}
	}
}

// buildSearchWindows splits tokens into overlapping windows <= guardWindowRunes and <= guardWindowWords so
// index.Index.Search's 200-rune / 12-term cap can never hide trailing terms.
func buildSearchWindows(tokens []string) []string {
	var out []string
	for start := 0; start < len(tokens); {
		if rs := []rune(tokens[start]); len(rs) > guardWindowRunes {
			out = append(out, splitLongToken(rs)...)
			start++
			continue
		}
		end, runeLen := start, 0
		for end < len(tokens) && end-start < guardWindowWords {
			tl := len([]rune(tokens[end]))
			sep := 0
			if end > start {
				sep = 1
			}
			if runeLen+sep+tl > guardWindowRunes {
				break
			}
			runeLen += sep + tl
			end++
		}
		if end == start {
			end = start + 1
		}
		out = append(out, strings.Join(tokens[start:end], " "))
		if end >= len(tokens) {
			break
		}
		step := max(1, (end-start)/2)
		start += step
	}
	return out
}

func splitLongToken(rs []rune) []string {
	var out []string
	step := guardWindowRunes / 2
	for i := 0; i < len(rs); i += step {
		end := min(len(rs), i+guardWindowRunes)
		out = append(out, string(rs[i:end]))
		if end == len(rs) {
			break
		}
	}
	return out
}

func clipRunes(s string, maxRunes int) string {
	rs := []rune(s)
	if len(rs) <= maxRunes {
		return s
	}
	return string(rs[:maxRunes])
}

func matchAgainstHit(hay string, idents, phrases, words []string) string {
	for _, id := range idents {
		if containsToken(hay, id) {
			return id
		}
	}
	for _, ph := range phrases {
		if containsToken(hay, ph) {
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
		prev, _ := utf8.DecodeLastRuneInString(hay[:idx])
		end := idx + len(needle)
		nextRune, _ := utf8.DecodeRuneInString(hay[end:])
		beforeOK := idx == 0 || !isWordChar(prev)
		afterOK := end == len(hay) || !isWordChar(nextRune)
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
	var mask uint8
	uniq := map[rune]bool{}
	for _, r := range s {
		uniq[r] = true
		switch {
		case r >= 'A' && r <= 'Z':
			mask |= 1
		case r >= 'a' && r <= 'z':
			mask |= 2
		case r >= '0' && r <= '9':
			mask |= 4
		}
	}
	classes := int(mask&1) + int((mask>>1)&1) + int((mask>>2)&1)
	return classes >= 2 && len(uniq) >= 12
}
