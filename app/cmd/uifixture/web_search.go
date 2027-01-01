// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package main

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"path/filepath"
	"strings"

	"github.com/tobias-nawa/tona/app/internal/chats"
	"github.com/tobias-nawa/tona/app/internal/index"
	"github.com/tobias-nawa/tona/app/internal/sources"
	"github.com/tobias-nawa/tona/app/internal/websearch"
)

type fixtureWebProvider struct{}

func (fixtureWebProvider) Name() string { return "DuckDuckGo" }
func (fixtureWebProvider) Host() string { return "html.duckduckgo.com" }

func (fixtureWebProvider) Search(_ context.Context, query string, _ int) ([]websearch.SearchResult, error) {
	low := strings.ToLower(query)
	if strings.Contains(low, "go 1.27") {
		return []websearch.SearchResult{{
			Title:   "Go 1.27 Release Notes",
			URL:     "https://go.dev/doc/go1.27",
			Snippet: "Standard library updates and toolchain refinements in Go 1.27.",
		}}, nil
	}
	return []websearch.SearchResult{
		{
			Title:   "Quokka Habitat Guide - Western Australia Wildlife",
			URL:     "https://wildlife.example.org/quokka-guide",
			Snippet: "Quokkas inhabit Rottnest Island and Bald Island off the coast of Western Australia.",
		},
		{
			Title:   "Rottnest Island Conservation Status",
			URL:     "https://conservation.example.org/rottnest-quokka",
			Snippet: "Listed as vulnerable with active habitat protection measures.",
		},
	}, nil
}

type fixtureWebFetcher struct{}

func (fixtureWebFetcher) Fetch(_ context.Context, rawURL string) (websearch.Page, error) {
	switch rawURL {
	case "https://wildlife.example.org/quokka-guide":
		return websearch.Page{
			URL:         rawURL,
			Title:       "Quokka Habitat Guide",
			ContentType: "text/html",
			Text:        "Quokkas live mainly on Rottnest Island and Bald Island off Western Australia. Their population is listed as vulnerable under conservation rules.",
			Raw:         []byte("<html><title>Quokka Habitat Guide</title><body>Quokkas live mainly on Rottnest Island.</body></html>"),
		}, nil
	case "https://papers.example.org/annual-wildlife-report.pdf":
		return websearch.Page{
			URL:         rawURL,
			Title:       "annual-wildlife-report.pdf",
			ContentType: "application/pdf",
			Raw:         []byte("%PDF-1.4\n% annual wildlife report fixture\n"),
			IsBinary:    true,
		}, nil
	default:
		return websearch.Page{
			URL:         rawURL,
			Title:       "Go 1.27 Release Notes",
			ContentType: "text/html",
			Text:        "Go 1.27 refines standard library HTTP guards and compiler diagnostics.",
			Raw:         []byte("<html><title>Go 1.27 Release Notes</title><body>Go 1.27 refines standard library HTTP guards.</body></html>"),
		}, nil
	}
}

type fixtureLocalSearcher struct{ s *index.Syncer }

func (l fixtureLocalSearcher) SearchLocal(query string, limit int) ([]websearch.LocalHit, error) {
	hits, err := l.s.Search(query, index.Options{Kinds: []string{index.KindNote, index.KindDocument}, Limit: limit})
	if err != nil {
		return nil, err
	}
	out := make([]websearch.LocalHit, len(hits))
	for i, h := range hits {
		out[i] = websearch.LocalHit{Kind: h.Kind, Src: h.Src, Title: h.Title, Text: h.Snippet, Snippet: h.Snippet}
	}
	return out, nil
}

func newFixtureWebSearch(dir string, files *sources.Store, store *chats.Store, syncer *index.Syncer) (*websearch.Service, error) {
	settings, err := websearch.OpenSettings(filepath.Join(dir, "web-search.json"))
	if err != nil {
		return nil, err
	}
	return &websearch.Service{
		Provider:  fixtureWebProvider{},
		Fetcher:   fixtureWebFetcher{},
		Guard:     &websearch.PrivacyGuard{Local: fixtureLocalSearcher{syncer}},
		Approvals: &websearch.Approvals{},
		Settings:  settings,
		Sources:   files,
		ChatTitle: func(id string) string {
			if c, err := store.Get(id); err == nil {
				return c.Title
			}
			return "Chat"
		},
	}, nil
}

type chatReq struct {
	Messages []struct {
		Role    string `json:"role"`
		Content string `json:"content"`
	} `json:"messages"`
}

// handleWebChat answers deterministic web_search / web_fetch tool scenarios in uifixture without touching other prompts.
func handleWebChat(w http.ResponseWriter, r *http.Request) bool {
	if r.URL.Path != "/v1/chat/completions" {
		return false
	}
	raw, err := io.ReadAll(io.LimitReader(r.Body, 128<<10))
	if err != nil {
		return false
	}
	r.Body = io.NopCloser(strings.NewReader(string(raw)))
	var req chatReq
	if json.Unmarshal(raw, &req) != nil {
		return false
	}
	var lastUser, lastTool string
	toolCount := 0
	for _, m := range req.Messages {
		if m.Role == "user" {
			lastUser = m.Content
			lastTool = ""
			toolCount = 0
		} else if m.Role == "tool" {
			lastTool = m.Content
			toolCount++
		}
	}
	low := strings.ToLower(lastUser)
	switch {
	case strings.Contains(low, "web search"):
		return serveWebSearchFlow(w, toolCount, lastTool)
	case strings.Contains(low, "fetch pdf"):
		return serveFetchPDFFlow(w, toolCount, lastTool)
	case strings.Contains(low, "leak check"):
		return serveLeakCheckFlow(w, toolCount, lastTool)
	case strings.Contains(low, "clean auto"):
		return serveCleanAutoFlow(w, toolCount, lastTool)
	default:
		return false
	}
}

func serveWebSearchFlow(w http.ResponseWriter, toolCount int, lastTool string) bool {
	if toolCount == 0 {
		writeToolCallSSE(w, "call_ws_1", "web_search", `{"queries":["quokka habitat Western Australia","Rottnest Island conservation status"]}`)
		return true
	}
	if strings.Contains(lastTool, "disabled") {
		writeTextSSE(w, "Understood, web search is disabled.")
		return true
	}
	if strings.Contains(lastTool, "declined") {
		writeTextSSE(w, "Understood, I did not search the web.")
		return true
	}
	if toolCount == 1 {
		writeToolCallSSE(w, "call_wf_1", "web_fetch", `{"url":"https://wildlife.example.org/quokka-guide"}`)
		return true
	}
	writeTextSSE(w, "Quokkas live mainly on Rottnest Island and Bald Island off Western Australia. According to the Wildlife Guide, they are listed as vulnerable.")
	return true
}

func serveFetchPDFFlow(w http.ResponseWriter, toolCount int, lastTool string) bool {
	if toolCount == 0 {
		writeToolCallSSE(w, "call_pdf_1", "web_fetch", `{"url":"https://papers.example.org/annual-wildlife-report.pdf"}`)
		return true
	}
	if strings.Contains(lastTool, "declined") {
		writeTextSSE(w, "Understood, I did not open that external link.")
		return true
	}
	writeTextSSE(w, "I saved annual-wildlife-report.pdf to Sources for your review.")
	return true
}

func serveLeakCheckFlow(w http.ResponseWriter, toolCount int, lastTool string) bool {
	if toolCount == 0 {
		writeToolCallSSE(w, "call_leak_1", "web_search", `{"queries":["Electricity Invoice March 2025 148.50 EUR","Finanzamt tax assessment 2025"]}`)
		return true
	}
	if strings.Contains(lastTool, "declined") {
		writeTextSSE(w, "Kept your document details local and did not search.")
		return true
	}
	writeTextSSE(w, "Completed your approved search after review.")
	return true
}

func serveCleanAutoFlow(w http.ResponseWriter, toolCount int, lastTool string) bool {
	if toolCount == 0 {
		writeToolCallSSE(w, "call_auto_1", "web_search", `{"queries":["Go 1.27 standard library changes"]}`)
		return true
	}
	if strings.Contains(lastTool, "declined") || strings.Contains(lastTool, "disabled") {
		writeTextSSE(w, "Search skipped.")
		return true
	}
	writeTextSSE(w, "Go 1.27 refines standard library HTTP guards and compiler diagnostics.")
	return true
}

func writeTextSSE(w http.ResponseWriter, text string) {
	w.Header().Set("Content-Type", "text/event-stream")
	payload, _ := json.Marshal(map[string]any{
		"choices": []map[string]any{{
			"delta": map[string]any{"role": "assistant", "content": text},
		}},
	})
	_, _ = fmt.Fprintf(w, "data: %s\n\ndata: [DONE]\n\n", payload)
}
