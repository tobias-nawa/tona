// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"context"
	"net/http"
	"path/filepath"
	"testing"
	"time"

	"github.com/tobias-nawa/tona/app/internal/index"
)

func TestSearchRoute(t *testing.T) {
	f := newFixture(t, "http://127.0.0.1:1", "")
	noteCall(t, f, "GET", "/api/search?q=lantern", "", http.StatusServiceUnavailable)
	ix, err := index.Open(filepath.Join(t.TempDir(), "index.db"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = ix.Close() })
	syncer := index.NewSyncer(ix, f.notes, f.store)
	ctx, stop := context.WithCancel(context.Background())
	t.Cleanup(stop)
	go syncer.Run(ctx, time.Hour)
	f.cfg.Search = syncer
	f.h = New(f.cfg)
	f.login(t)

	noteCall(t, f, "POST", "/api/notes/pages", `{"parent":"","name":"Fest","text":"# Fest\n\nA lantern festival in May."}`, http.StatusCreated)
	got := noteCall(t, f, "GET", "/api/search?q=lanter&kinds=note", "", http.StatusOK)
	hits, _ := got["hits"].([]any)
	if len(hits) != 1 || hits[0].(map[string]any)["src"] != "Fest" {
		t.Fatalf("hits: %v", got)
	}
	noteCall(t, f, "POST", "/api/notes/delete", `{"path":"Fest","children":false}`, http.StatusOK)
	got = noteCall(t, f, "GET", "/api/search?q=lantern", "", http.StatusOK)
	if hits, _ := got["hits"].([]any); len(hits) != 0 {
		t.Fatalf("a deleted page is still found: %v", got)
	}
	noteCall(t, f, "GET", "/api/search?q=", "", http.StatusBadRequest)
	noteCall(t, f, "GET", "/api/search?q=%22%28%2A", "", http.StatusOK)
}
