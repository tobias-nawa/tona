// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"errors"
	"log"
	"net/http"
	"strconv"
	"strings"

	"github.com/tobias-nawa/tona/app/internal/index"
)

// Searcher is the search index as the server uses it.
type Searcher interface {
	Search(query string, opt index.Options) ([]index.Hit, error)
}

func (s *api) searchRoutes(mux *http.ServeMux) {
	mux.HandleFunc("GET /api/search", s.sessions.require(s.search))
}

// search answers the search field: hits grouped by kind, a few per group. The query travels in the URL query, never
// in the path.
func (s *api) search(w http.ResponseWriter, r *http.Request) {
	if s.cfg.Search == nil {
		writeError(w, http.StatusServiceUnavailable, "no_index", "Search is not available.")
		return
	}
	q := r.URL.Query()
	opt := index.Options{Limit: 5}
	if n, err := strconv.Atoi(q.Get("limit")); err == nil && n >= 1 && n <= 50 {
		opt.Limit = n
	}
	for _, k := range strings.Split(q.Get("kinds"), ",") {
		switch k {
		case index.KindNote, index.KindChat, index.KindDocument, index.KindSource, index.KindCode:
			opt.Kinds = append(opt.Kinds, k)
		}
	}
	hits, err := s.cfg.Search.Search(q.Get("q"), opt)
	switch {
	case errors.Is(err, index.ErrInvalid):
		writeError(w, http.StatusBadRequest, "bad_request", "Type a word or a phrase of up to 200 characters.")
	case err != nil:
		log.Printf("search: %v", err)
		writeError(w, http.StatusInternalServerError, "internal", "The search failed.")
	default:
		if hits == nil {
			hits = []index.Hit{}
		}
		writeJSON(w, http.StatusOK, map[string]any{"hits": hits})
	}
}
