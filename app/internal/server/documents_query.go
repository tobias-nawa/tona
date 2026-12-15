// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"context"
	"net/http"
	"strings"

	"github.com/tobias-nawa/tona/app/internal/documents"
	"github.com/tobias-nawa/tona/app/internal/engine"
	"github.com/tobias-nawa/tona/app/internal/index"
)

type docSearchAdapter struct{ s Searcher }

func (a docSearchAdapter) SearchDocuments(query string, limit int) ([]documents.TextHit, error) {
	if a.s == nil {
		return nil, nil
	}
	hits, err := a.s.Search(query, index.Options{Kinds: []string{index.KindDocument}, Limit: limit})
	if err != nil {
		return nil, err
	}
	out := make([]documents.TextHit, len(hits))
	for i, h := range hits {
		out[i] = documents.TextHit{DocID: h.Src, Title: h.Title, Page: h.Page, Snippet: h.Snippet}
	}
	return out, nil
}

func (s *api) getDocumentLineItems(w http.ResponseWriter, r *http.Request) {
	if !s.requireDocuments(w) {
		return
	}
	id := r.PathValue("id")
	doc, err := s.cfg.Documents.Get(id)
	if err != nil {
		writeDocError(w, err)
		return
	}
	if isPairedDeviceRequest(r) && doc.IsLocal() {
		writeDocError(w, documents.ErrNotFound)
		return
	}
	items, err := s.cfg.Documents.LineItems(id)
	if err != nil {
		writeError(w, http.StatusInternalServerError, "store_error", "Could not read line items.")
		return
	}
	sc := documents.CheckLineItemsSum(items, doc.Amount, doc.Currency)
	writeJSON(w, http.StatusOK, map[string]any{"line_items": items, "sum_check": sc})
}

// putDocumentSubroute disambiguates PUT /api/documents/rules/{id} and PUT /api/documents/{id}/line-items for ServeMux.
func (s *api) putDocumentSubroute(w http.ResponseWriter, r *http.Request) {
	seg1, seg2 := r.PathValue("seg1"), r.PathValue("seg2")
	switch {
	case seg1 == "rules":
		if isPairedDeviceRequest(r) {
			writeError(w, http.StatusForbidden, "desktop_only", "This action is only available on the host desktop.")
			return
		}
		s.updateDocumentRule(w, r, seg2)
	case seg2 == "line-items":
		s.updateDocumentLineItems(w, r, seg1)
	default:
		writeError(w, http.StatusNotFound, "not_found", "No such API route.")
	}
}

func (s *api) updateDocumentLineItems(w http.ResponseWriter, r *http.Request, id string) {
	existing, ok := s.loadVisibleDocumentByID(w, r, id)
	if !ok {
		return
	}
	var body struct {
		LineItems []documents.LineItem `json:"line_items"`
	}
	if !readJSON(w, r, &body) {
		return
	}
	doc, sc, err := s.cfg.Documents.UpdateLineItems(existing.ID, body.LineItems)
	if err != nil {
		writeDocError(w, err)
		return
	}
	items, _ := s.cfg.Documents.LineItems(doc.ID)
	writeJSON(w, http.StatusOK, map[string]any{"document": doc, "line_items": items, "sum_check": sc})
}

func (s *api) queryDocuments(w http.ResponseWriter, r *http.Request) {
	if !s.requireDocuments(w) {
		return
	}
	var body struct {
		Question string               `json:"question"`
		Plan     *documents.QueryPlan `json:"plan"`
		ChatID   string               `json:"chat_id,omitempty"`
	}
	if !readJSON(w, r, &body) {
		return
	}
	var searcher documents.TextSearcher
	if s.cfg.Search != nil {
		searcher = docSearchAdapter{s.cfg.Search}
	}
	scopeOwner := strings.TrimSpace(body.ChatID)
	if isPairedDeviceRequest(r) {
		scopeOwner = ""
	}
	var (
		res documents.QueryResult
		err error
	)
	if body.Plan != nil {
		plan := *body.Plan
		plan.Filters.ScopeOwner = scopeOwner
		plan.Filters.IncludeLocal = false
		res, err = s.cfg.Documents.ExecuteQueryPlan(plan, searcher)
	} else if strings.TrimSpace(body.Question) != "" {
		plan := documents.InferQueryPlan(body.Question)
		if s.cfg.Documents.QueryPlanner != nil {
			planCtx := s.docQuerySessionCtx(r.Context(), scopeOwner)
			if planned, perr := s.cfg.Documents.QueryPlanner.Plan(planCtx, body.Question); perr == nil && planned.Mode != "" {
				plan = planned
			}
		}
		plan.Filters.ScopeOwner = scopeOwner
		plan.Filters.IncludeLocal = false
		res, err = s.cfg.Documents.ExecuteQueryPlan(plan, searcher)
	} else {
		writeError(w, http.StatusBadRequest, "bad_request", "Provide a question or a query plan.")
		return
	}
	if err != nil {
		writeError(w, http.StatusBadRequest, "bad_request", err.Error())
		return
	}
	writeJSON(w, http.StatusOK, res)
}

func (s *api) docQuerySessionCtx(ctx context.Context, chatID string) context.Context {
	cid := strings.TrimSpace(chatID)
	if cid == "" {
		return engine.WithScopedSessionID(ctx, "tona-doc-query", false)
	}
	isLocal := false
	if s.cfg.Chats != nil {
		if c, err := s.cfg.Chats.Get(cid); err == nil && chatContainsLocal(c, s.cfg.Sources) {
			isLocal = true
		}
	}
	return engine.WithScopedSessionID(ctx, "tona-doc-"+cid, isLocal)
}
