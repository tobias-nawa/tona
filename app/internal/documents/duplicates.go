// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package documents

import (
	"encoding/json"
	"errors"
	"fmt"
	"hash/fnv"
	"math/bits"
	"strconv"
	"strings"
	"time"
	"unicode"

	"github.com/tobias-nawa/tona/app/internal/parseclient"
)

// Duplicate detection match kinds and resolution actions (#283).
const (
	DuplicateExactHash = "exact_hash"
	DuplicateNearText  = "near_text"

	ResolveKeepNew      = "keep_new"
	ResolveKeepExisting = "keep_existing"
	ResolveKeepBoth     = "keep_both"

	nearDupJaccardNormal = 0.72
	nearDupJaccardShort  = 0.85
	nearDupMaxHamming    = 18
)

// DuplicateMatch describes an existing document that matches a newly ingested document by content.
type DuplicateMatch struct {
	DocID string  `json:"doc_id"`
	Kind  string  `json:"kind"`
	Score float64 `json:"score"`
}

// TextSimHash returns a 64-bit hex SimHash and normalized shingles for near-duplicate detection (#283).
func TextSimHash(text string) (string, []string) {
	tokens := contentTokens(text)
	if len(tokens) == 0 {
		return "", nil
	}
	shingles := buildShingles(tokens)
	var acc [64]int
	for _, sh := range shingles {
		h := fnv64a(sh)
		for b := 0; b < 64; b++ {
			if (h>>uint(b))&1 == 1 {
				acc[b]++
			} else {
				acc[b]--
			}
		}
	}
	var out uint64
	for b := 0; b < 64; b++ {
		if acc[b] > 0 {
			out |= 1 << uint(b)
		}
	}
	return fmt.Sprintf("%016x", out), shingles
}

// ShingleJaccard computes the Jaccard similarity |A ∩ B| / |A ∪ B| of two shingle slices.
func ShingleJaccard(a, b []string) float64 {
	if len(a) == 0 || len(b) == 0 {
		return 0
	}
	setA := make(map[string]struct{}, len(a))
	for _, s := range a {
		setA[s] = struct{}{}
	}
	setB := make(map[string]struct{}, len(b))
	for _, s := range b {
		setB[s] = struct{}{}
	}
	inter := 0
	for s := range setA {
		if _, ok := setB[s]; ok {
			inter++
		}
	}
	union := len(setA) + len(setB) - inter
	if union == 0 {
		return 0
	}
	return float64(inter) / float64(union)
}

func contentTokens(text string) []string {
	var out []string
	for _, f := range strings.Fields(strings.ToLower(text)) {
		clean := strings.TrimFunc(f, func(r rune) bool {
			return !unicode.IsLetter(r) && !unicode.IsDigit(r)
		})
		if len([]rune(clean)) >= 2 {
			out = append(out, clean)
		}
	}
	return out
}

func buildShingles(tokens []string) []string {
	if len(tokens) < 6 {
		return tokens
	}
	out := make([]string, 0, len(tokens)-2)
	for i := 0; i+3 <= len(tokens); i++ {
		out = append(out, tokens[i]+" "+tokens[i+1]+" "+tokens[i+2])
	}
	return out
}

func fnv64a(s string) uint64 {
	h := fnv.New64a()
	_, _ = h.Write([]byte(s))
	return h.Sum64()
}

func hammingHex(a, b string) int {
	va, err1 := strconv.ParseUint(a, 16, 64)
	vb, err2 := strconv.ParseUint(b, 16, 64)
	if err1 != nil || err2 != nil {
		return 64
	}
	return bits.OnesCount64(va ^ vb)
}

// findDuplicate checks exact SHA-256 content hash first, then normalized text near-duplicate similarity (#283).
func (s *Store) findDuplicate(excludeID, excludeParentID, sha256Hex, fullText string) (DuplicateMatch, bool) {
	var exactID string
	err := s.db.QueryRow(
		`SELECT id FROM documents WHERE sha256 = ? AND id != ? AND id != ? AND scope != 'local' ORDER BY created_at ASC LIMIT 1`,
		sha256Hex, excludeID, excludeParentID,
	).Scan(&exactID)
	if err == nil && exactID != "" {
		return DuplicateMatch{DocID: exactID, Kind: DuplicateExactHash, Score: 1.0}, true
	}
	tokens := contentTokens(fullText)
	if len(tokens) < 5 {
		return DuplicateMatch{}, false
	}
	simHex, shingles := TextSimHash(fullText)
	threshold := nearDupJaccardNormal
	if len(tokens) < 12 {
		threshold = nearDupJaccardShort
	}
	return s.findNearTextDuplicate(excludeID, excludeParentID, simHex, shingles, threshold)
}

func (s *Store) findNearTextDuplicate(excludeID, excludeParentID, simHex string, shingles []string, threshold float64) (DuplicateMatch, bool) {
	rows, err := s.db.Query(
		`SELECT id, text_simhash FROM documents WHERE id != ? AND id != ? AND text_simhash != '' AND scope != 'local' ORDER BY created_at ASC`,
		excludeID, excludeParentID,
	)
	if err != nil {
		return DuplicateMatch{}, false
	}
	var candidates []string
	for rows.Next() {
		var id, candHash string
		if rows.Scan(&id, &candHash) != nil {
			continue
		}
		if hammingHex(simHex, candHash) <= nearDupMaxHamming {
			candidates = append(candidates, id)
		}
	}
	_ = rows.Close()

	var best DuplicateMatch
	for _, id := range candidates {
		var pagesJSON string
		if s.db.QueryRow(
			`SELECT COALESCE(NULLIF(dp.pages_json, ''), d.pages_json, '[]')
			 FROM documents d LEFT JOIN document_pages dp ON dp.doc_id = d.id WHERE d.id = ?`, id,
		).Scan(&pagesJSON) != nil {
			continue
		}
		var pages []parseclient.Page
		_ = json.Unmarshal([]byte(pagesJSON), &pages)
		_, candShingles := TextSimHash(joinPageText(pages))
		score := ShingleJaccard(shingles, candShingles)
		if score >= threshold && score > best.Score {
			best = DuplicateMatch{DocID: id, Kind: DuplicateNearText, Score: score}
		}
	}
	return best, best.DocID != ""
}

// ResolveDuplicate lets the user decide which copy stays: keep_new, keep_existing, or keep_both (#283).
func (s *Store) ResolveDuplicate(id, action string) (Document, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	d, err := s.Get(id)
	if err != nil {
		return Document{}, err
	}
	if d.DuplicateOf == "" {
		return Document{}, errors.New("document is not marked as a duplicate")
	}
	switch action {
	case ResolveKeepExisting:
		return s.resolveDuplicateKeepExistingLocked(d)
	case ResolveKeepNew:
		return s.resolveDuplicateKeepNewLocked(d)
	case ResolveKeepBoth:
		return s.clearDuplicateFlag(d, "Kept both versions")
	default:
		return Document{}, fmt.Errorf("unknown duplicate action %q (use keep_new, keep_existing, or keep_both)", action)
	}
}

func (s *Store) resolveDuplicateKeepExistingLocked(d Document) (Document, error) {
	if d.IsLocal() {
		return Document{}, errors.New("cannot resolve duplicates across local-only scope")
	}
	existing, err := s.Get(d.DuplicateOf)
	if err != nil {
		return Document{}, err
	}
	if existing.IsLocal() {
		return Document{}, errors.New("cannot resolve duplicates across local-only scope")
	}
	if err := s.deleteLocked(d.ID); err != nil {
		return Document{}, err
	}
	return existing, nil
}

func (s *Store) resolveDuplicateKeepNewLocked(d Document) (Document, error) {
	if d.IsLocal() {
		return Document{}, errors.New("cannot resolve duplicates across local-only scope")
	}
	oldID := d.DuplicateOf
	existing, err := s.Get(oldID)
	if err != nil && !errors.Is(err, ErrNotFound) {
		return Document{}, err
	}
	if err == nil && existing.IsLocal() {
		return Document{}, errors.New("cannot resolve duplicates across local-only scope")
	}
	if err := s.deleteLocked(oldID); err != nil && !errors.Is(err, ErrNotFound) {
		return Document{}, err
	}
	return s.clearDuplicateFlag(d, "Kept new version and removed duplicate "+oldID)
}

func (s *Store) clearDuplicateFlag(d Document, summary string) (Document, error) {
	d.DuplicateOf = ""
	d.DuplicateKind = ""
	d.DuplicateScore = 0
	d.Uncertain = removeItem(d.Uncertain, "duplicate")
	if d.State == StateNeedsYou && s.shouldAutoFile(d) {
		if err := s.relocateToFolder(&d); err != nil {
			return Document{}, err
		}
	}
	d.Version++
	d.UpdatedAt = time.Now().UTC().Format(time.RFC3339)
	if err := s.saveDoc(d); err != nil {
		return Document{}, err
	}
	if err := s.recordVersion(d, "user", summary); err != nil {
		return Document{}, err
	}
	s.gen.Add(1)
	return d, nil
}

func removeItem(list []string, target string) []string {
	out := make([]string, 0, len(list))
	for _, s := range list {
		if s != target {
			out = append(out, s)
		}
	}
	return out
}
