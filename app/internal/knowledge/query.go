// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package knowledge

import (
	"context"
	"fmt"
	"sort"
	"strings"
	"time"
	"unicode"

	"github.com/tobias-nawa/tona/app/internal/engine"
)

// Completer abstracts engine.Client.Complete so Q&A can use the local engine when running and stay testable offline.
type Completer interface {
	Complete(ctx context.Context, msgs []engine.Message) (string, error)
}

// QueryContext returns grounded entities, connections, and linked sources matching query (and optional entityID).
// All data comes from knowledge.db, which strictly excludes scope == "local" items.
func (s *Store) QueryContext(query, entityID string, limit int) ([]ContextHit, error) {
	if limit <= 0 {
		limit = 5
	}
	if limit > 12 {
		limit = 12
	}
	s.mu.Lock()
	defer s.mu.Unlock()

	all, err := s.listEntitiesLocked()
	if err != nil {
		return nil, err
	}
	terms := queryTerms(query)
	type scored struct {
		ent   Entity
		score int
	}
	var ranked []scored
	var needSourceScore []Entity
	for _, e := range all {
		sc := scoreEntity(e, entityID, terms)
		if sc > 0 {
			ranked = append(ranked, scored{ent: e, score: sc})
		} else if len(terms) > 0 {
			needSourceScore = append(needSourceScore, e)
		}
	}
	if len(needSourceScore) > 0 {
		srcScores := s.scoreEntitySourcesBulkLocked(terms)
		for _, e := range needSourceScore {
			if sc := srcScores[e.ID]; sc > 0 {
				ranked = append(ranked, scored{ent: e, score: sc})
			}
		}
	}
	sort.Slice(ranked, func(i, j int) bool {
		if ranked[i].score != ranked[j].score {
			return ranked[i].score > ranked[j].score
		}
		if ranked[i].ent.SourceCount != ranked[j].ent.SourceCount {
			return ranked[i].ent.SourceCount > ranked[j].ent.SourceCount
		}
		return strings.ToLower(ranked[i].ent.Name) < strings.ToLower(ranked[j].ent.Name)
	})
	if len(ranked) > limit {
		ranked = ranked[:limit]
	}
	hits := make([]ContextHit, 0, len(ranked))
	for _, r := range ranked {
		conns, err := s.connectionsLocked(r.ent.ID)
		if err != nil {
			return nil, err
		}
		srcs, err := s.entitySourcesLocked(r.ent.ID)
		if err != nil {
			return nil, err
		}
		hits = append(hits, ContextHit{Entity: r.ent, Connections: conns, Sources: srcs})
	}
	return hits, nil
}

// QueryContextBlock returns a compact formatted context block for chat/agent retrieval (empty if no relevant entities).
func (s *Syncer) QueryContextBlock(ctx context.Context, query string, limit int) (string, error) {
	if err := s.EnsureSynced(ctx); err != nil {
		return "", err
	}
	hits, err := s.Store.QueryContext(query, "", limit)
	if err != nil || len(hits) == 0 {
		return "", err
	}
	return FormatContext(hits, 900), nil
}

// FormatContext renders grounded ContextHits into a concise plain-text block capped at maxChars.
func FormatContext(hits []ContextHit, maxChars int) string {
	if len(hits) == 0 {
		return ""
	}
	if maxChars <= 0 {
		maxChars = 1600
	}
	var b strings.Builder
	for _, h := range hits {
		line := fmt.Sprintf("- %s (%s): %s", h.Entity.Name, h.Entity.Kind, h.Entity.Summary)
		if len(h.Connections) > 0 {
			var rels []string
			for i, c := range h.Connections {
				if i >= 4 {
					break
				}
				rels = append(rels, c.Label+" "+c.Name)
			}
			line += " | Links: " + strings.Join(rels, "; ")
		}
		if len(h.Sources) > 0 {
			var labels []string
			for i, src := range h.Sources {
				if i >= 3 {
					break
				}
				labels = append(labels, fmt.Sprintf("[%s: %s]", src.SourceKind, src.SourceLabel))
			}
			line += " | Sources: " + strings.Join(labels, ", ")
		}
		if b.Len()+len(line)+1 > maxChars {
			break
		}
		if b.Len() > 0 {
			b.WriteByte('\n')
		}
		b.WriteString(line)
	}
	return b.String()
}

// Ask answers a workspace knowledge question using grounded entities and sources,
// calling the local engine when available and falling back to a deterministic grounded summary offline.
func (s *Store) Ask(ctx context.Context, eng Completer, query, entityID string) (AskResponse, error) {
	query = strings.TrimSpace(query)
	hits, err := s.QueryContext(query, entityID, 5)
	if err != nil {
		return AskResponse{}, err
	}
	entities, srcs := collectHitRefs(hits)
	if len(hits) == 0 {
		return AskResponse{
			Answer:   "No matching topics or sources were found in the workspace knowledge graph yet.",
			Mode:     "grounded",
			Entities: []Entity{},
			Sources:  []SourceRef{},
		}, nil
	}
	if eng != nil {
		if ans, ok := askWithEngine(ctx, eng, query, hits); ok {
			return AskResponse{Answer: ans, Mode: "engine", Entities: entities, Sources: srcs}, nil
		}
	}
	return AskResponse{
		Answer:   buildGroundedAnswer(hits),
		Mode:     "grounded",
		Entities: entities,
		Sources:  srcs,
	}, nil
}

const knowledgeAskSystemPrompt = "Answer concisely in plain text using only the grounded workspace knowledge context provided. " +
	"Cite the relevant source labels inline in brackets. If the context does not answer the question, say so directly."

func askWithEngine(ctx context.Context, eng Completer, query string, hits []ContextHit) (string, bool) {
	callCtx, cancel := context.WithTimeout(ctx, 20*time.Second)
	defer cancel()
	ctxBlock := FormatContext(hits, 2400)
	msgs := []engine.Message{
		{Role: "system", Content: knowledgeAskSystemPrompt},
		{Role: "user", Content: query + "\n\nWorkspace knowledge context:\n" + ctxBlock},
	}
	ans, err := eng.Complete(callCtx, msgs)
	ans = strings.TrimSpace(ans)
	if err != nil || ans == "" {
		return "", false
	}
	return ans, true
}

func buildGroundedAnswer(hits []ContextHit) string {
	var parts []string
	for i, h := range hits {
		if i >= 3 {
			break
		}
		var b strings.Builder
		b.WriteString(h.Entity.Name)
		if h.Entity.Summary != "" {
			b.WriteString(": ")
			b.WriteString(h.Entity.Summary)
		}
		if len(h.Connections) > 0 {
			var rels []string
			for j, c := range h.Connections {
				if j >= 3 {
					break
				}
				rels = append(rels, c.Label+" "+c.Name)
			}
			b.WriteString(" Connected via ")
			b.WriteString(strings.Join(rels, ", "))
			b.WriteString(".")
		}
		if len(h.Sources) > 0 {
			var cites []string
			for j, src := range h.Sources {
				if j >= 3 {
					break
				}
				cites = append(cites, src.SourceLabel)
			}
			b.WriteString(" Sources: ")
			b.WriteString(strings.Join(cites, ", "))
			b.WriteString(".")
		}
		parts = append(parts, b.String())
	}
	return strings.Join(parts, " ")
}

func collectHitRefs(hits []ContextHit) ([]Entity, []SourceRef) {
	entities := make([]Entity, 0, len(hits))
	seenSrc := map[string]bool{}
	srcs := []SourceRef{}
	for _, h := range hits {
		entities = append(entities, h.Entity)
		for _, src := range h.Sources {
			key := src.SourceKind + "\x00" + src.SourceID
			if !seenSrc[key] {
				seenSrc[key] = true
				srcs = append(srcs, src)
			}
		}
	}
	return entities, srcs
}

func scoreEntity(e Entity, entityID string, terms []string) int {
	score := 0
	if entityID != "" && (e.ID == entityID || e.Slug == entityID) {
		score += 100
	}
	lowName := strings.ToLower(e.Name)
	lowSum := strings.ToLower(e.Summary)
	for _, t := range terms {
		if strings.Contains(lowName, t) {
			score += 12
		}
		if strings.Contains(lowSum, t) {
			score += 5
		}
	}
	if len(terms) == 0 && entityID == "" {
		score = 1 + e.SourceCount
	}
	return score
}

const sourceQueryTermChunk = 64

// scoreEntitySourcesBulkLocked fetches sources matching query terms in bounded SQL queries
// instead of executing one SELECT per entity (eliminating N+1 query storms in QueryContext).
// Queries with non-ASCII terms scan candidate rows for Go Unicode case-folding because SQLite LOWER() is ASCII-only;
// pure-ASCII queries chunk terms at <= 64 per query to stay well under SQLITE_MAX_EXPR_DEPTH and variable limits.
func (s *Store) scoreEntitySourcesBulkLocked(terms []string) map[string]int {
	if len(terms) == 0 {
		return nil
	}
	scores := map[string]int{}
	seenRow := map[int64]bool{}
	if hasNonASCIITerm(terms) {
		rows, err := s.db.Query(`SELECT rowid, entity_id, source_label, excerpt FROM sources`)
		if err != nil {
			return nil
		}
		defer rows.Close()
		scoreSourceRows(rows, terms, seenRow, scores)
		return scores
	}
	for start := 0; start < len(terms); start += sourceQueryTermChunk {
		end := min(start+sourceQueryTermChunk, len(terms))
		chunk := terms[start:end]
		s.scoreSourceChunkLocked(chunk, terms, seenRow, scores)
	}
	return scores
}

func (s *Store) scoreSourceChunkLocked(chunk, allTerms []string, seenRow map[int64]bool, scores map[string]int) {
	conds := make([]string, 0, len(chunk))
	args := make([]any, 0, len(chunk)*2)
	for _, t := range chunk {
		pat := "%" + escapeLike(t) + "%"
		conds = append(conds, `(LOWER(source_label) LIKE ? ESCAPE '\' OR LOWER(excerpt) LIKE ? ESCAPE '\')`)
		args = append(args, pat, pat)
	}
	q := `SELECT rowid, entity_id, source_label, excerpt FROM sources WHERE ` + strings.Join(conds, " OR ")
	rows, err := s.db.Query(q, args...)
	if err != nil {
		return
	}
	defer rows.Close()
	scoreSourceRows(rows, allTerms, seenRow, scores)
}

func scoreSourceRows(rows interface {
	Next() bool
	Scan(...any) error
}, terms []string, seenRow map[int64]bool, scores map[string]int) {
	for rows.Next() {
		var rowID int64
		var eid, label, excerpt string
		if rows.Scan(&rowID, &eid, &label, &excerpt) != nil || seenRow[rowID] {
			continue
		}
		seenRow[rowID] = true
		low := strings.ToLower(label + " " + excerpt)
		for _, t := range terms {
			if strings.Contains(low, t) {
				scores[eid] += 4
			}
		}
	}
}

func hasNonASCIITerm(terms []string) bool {
	for _, t := range terms {
		for _, r := range t {
			if r > unicode.MaxASCII {
				return true
			}
		}
	}
	return false
}

func escapeLike(s string) string {
	r := strings.NewReplacer(`\`, `\\`, `%`, `\%`, `_`, `\_`)
	return r.Replace(s)
}

func queryTerms(q string) []string {
	raw := strings.FieldsFunc(strings.ToLower(q), func(r rune) bool {
		return !unicode.IsLetter(r) && !unicode.IsDigit(r) && r != '-'
	})
	var out []string
	seen := map[string]bool{}
	for _, t := range raw {
		t = strings.Trim(t, "-")
		if len(t) < 2 || isQueryStopWord(t) || seen[t] {
			continue
		}
		seen[t] = true
		out = append(out, t)
	}
	return out
}

func isQueryStopWord(w string) bool {
	switch w {
	case "the", "and", "for", "with", "from", "that", "this", "what", "how", "are", "who", "where", "when", "about", "does", "have":
		return true
	}
	return false
}
