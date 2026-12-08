// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/tobias-nawa/tona/app/internal/engine"
)

const sampleLedgerPayload = `{
	"api_version": "1",
	"lookback_enabled": true,
	"sessions": [
		{
			"session_id": "deadbeef12345678",
			"updated_at": 1765185300,
			"persisted": false,
			"entries": [
				{
					"id": "D1",
					"kind": "decision",
					"anchor": "engine/server/tona_v1/routes_v1.cpp",
					"anchors": ["engine/server/tona_v1/routes_v1.cpp", "X-Tona-Admin-Confirm"],
					"text": "Require X-Tona-Admin-Confirm header on /admin/switch",
					"status": "superseded",
					"valid_from": 1,
					"valid_until": 2,
					"superseded_by": "D2",
					"files": ["engine/server/tona_v1/routes_v1.cpp"],
					"section": 1,
					"scope": "server",
					"reason": "Expanded to all admin routes"
				},
				{
					"id": "D2",
					"kind": "decision",
					"text": "Require X-Tona-Admin-Confirm on all admin mutation routes",
					"status": "active",
					"valid_from": 2,
					"valid_until": null,
					"superseded_by": null,
					"files": ["engine/server/tona_v1/routes_v1.cpp", "engine/server/tona_v1/admin.cpp"],
					"section": 2,
					"scope": "server",
					"pinned": true
				},
				{
					"id": "T1",
					"kind": "open_task",
					"text": "Add negative test when X-Tona-Admin-Confirm is missing",
					"status": "active",
					"valid_from": 2,
					"valid_until": null,
					"superseded_by": null,
					"files": ["engine/server/tests/test_routes.cpp"],
					"section": 2,
					"scope": "server"
				}
			]
		},
		{
			"session_id": "cafe000011112222",
			"updated_at": 1765100000,
			"persisted": true,
			"entries": [
				{
					"id": "R1",
					"kind": "rule",
					"text": "Never use innerHTML in app/web JavaScript",
					"status": "active",
					"valid_from": 1,
					"valid_until": null,
					"superseded_by": null,
					"files": ["app/web/js/graph.js"],
					"section": 1,
					"scope": "app"
				}
			]
		}
	]
}`

func TestKnowledgeGraphEndpointBuildsHierarchyAndSupersededChains(t *testing.T) {
	engSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/tona/v1/context/ledger" {
			http.NotFound(w, r)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(sampleLedgerPayload))
	}))
	defer engSrv.Close()

	h := newTestAppWithEngine(t, engSrv.URL)
	cookie := loginTestApp(t, h)
	rec := getAPI(h, cookie, "/api/knowledge/graph")
	if rec.Code != http.StatusOK {
		t.Fatalf("status=%d body=%s", rec.Code, rec.Body.String())
	}
	var got KnowledgeGraph
	if err := json.Unmarshal(rec.Body.Bytes(), &got); err != nil {
		t.Fatal(err)
	}
	assertKnowledgeGraphCounts(t, got)
	assertKnowledgeGraphEdges(t, got.Edges)
	var sawPinned bool
	for _, n := range got.Nodes {
		if n.ID == "entry:deadbeef12345678:D2" && n.Pinned {
			sawPinned = true
		}
	}
	if !sawPinned {
		t.Fatalf("expected entry D2 to carry pinned=true in graph response")
	}
}

func TestKnowledgeLedgerItemMutationEndpoint(t *testing.T) {
	var lastAction string
	engSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost || r.URL.Path != "/tona/v1/context/ledger/item" {
			http.NotFound(w, r)
			return
		}
		var req map[string]string
		_ = json.NewDecoder(r.Body).Decode(&req)
		lastAction = req["action"]
		if req["id"] == "MISSING" {
			http.Error(w, `{"error":"item_not_found"}`, http.StatusNotFound)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"api_version":"1","status":"ok","session":"` + req["session"] + `","action":"` + req["action"] + `","entry":{"id":"` + req["id"] + `","status":"active","pinned":true}}`))
	}))
	defer engSrv.Close()

	h := newTestAppWithEngine(t, engSrv.URL)
	cookie := loginTestApp(t, h)

	rec := postAPI(h, cookie, "/api/knowledge/ledger/item", `{"session":"deadbeef12345678","id":"D2","action":"pin"}`)
	if rec.Code != http.StatusOK || lastAction != "pin" {
		t.Fatalf("pin status=%d action=%q body=%s", rec.Code, lastAction, rec.Body.String())
	}
	if bad := postAPI(h, cookie, "/api/knowledge/ledger/item", `{"session":"deadbeef12345678","id":"D2","action":"drop"}`); bad.Code != http.StatusBadRequest {
		t.Fatalf("expected 400 for invalid action, got %d", bad.Code)
	}
	if miss := postAPI(h, cookie, "/api/knowledge/ledger/item", `{"session":"deadbeef12345678","id":"MISSING","action":"forget"}`); miss.Code != http.StatusNotFound {
		t.Fatalf("expected 404 propagation, got %d", miss.Code)
	}
	hOffline := newTestAppWithEngine(t, "")
	cOffline := loginTestApp(t, hOffline)
	if off := postAPI(hOffline, cOffline, "/api/knowledge/ledger/item", `{"session":"deadbeef12345678","id":"D2","action":"pin"}`); off.Code != http.StatusServiceUnavailable {
		t.Fatalf("expected 503 when engine nil, got %d", off.Code)
	}
}

func assertKnowledgeGraphCounts(t *testing.T, got KnowledgeGraph) {
	t.Helper()
	if !got.Available || !got.LookbackEnabled {
		t.Fatalf("expected available+lookback_enabled, got %+v", got)
	}
	if got.Stats.Products != 2 || got.Stats.Modules != 4 || got.Stats.Entries != 4 {
		t.Fatalf("unexpected counts: %+v", got.Stats)
	}
	if got.Stats.Active != 3 || got.Stats.Superseded != 1 || got.Stats.Sessions != 2 {
		t.Fatalf("unexpected status counts: %+v", got.Stats)
	}
}

func assertKnowledgeGraphEdges(t *testing.T, edges []KnowledgeEdge) {
	t.Helper()
	hasSuperseded := hasEdge(edges, "superseded_by", "entry:deadbeef12345678:D1", "entry:deadbeef12345678:D2")
	hasRef := hasEdge(edges, "references", "module:engine/server/tona_v1/admin.cpp", "entry:deadbeef12345678:D2")
	if !hasSuperseded || !hasRef {
		t.Fatalf("missing expected edges: superseded=%v ref=%v edges=%+v", hasSuperseded, hasRef, edges)
	}
}

func hasEdge(edges []KnowledgeEdge, kind, src, dst string) bool {
	for _, e := range edges {
		if e.Kind == kind && e.Source == src && e.Target == dst {
			return true
		}
	}
	return false
}

func TestKnowledgeGraphGracefulFallbackWhenEngineOfflineOrOlder(t *testing.T) {
	t.Run("older_engine_404", func(t *testing.T) {
		engSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
			http.NotFound(w, nil)
		}))
		defer engSrv.Close()
		h := newTestAppWithEngine(t, engSrv.URL)
		cookie := loginTestApp(t, h)
		rec := getAPI(h, cookie, "/api/knowledge/graph")
		if rec.Code != http.StatusOK {
			t.Fatalf("expected 200 graceful fallback on 404, got %d: %s", rec.Code, rec.Body.String())
		}
		var got KnowledgeGraph
		if err := json.Unmarshal(rec.Body.Bytes(), &got); err != nil {
			t.Fatal(err)
		}
		if got.Available || got.LookbackEnabled || len(got.Sessions) != 0 {
			t.Fatalf("expected empty unavailable graph, got %+v", got)
		}
	})

	t.Run("nil_engine", func(t *testing.T) {
		h := newTestAppWithEngine(t, "")
		cookie := loginTestApp(t, h)
		rec := getAPI(h, cookie, "/api/knowledge/graph")
		if rec.Code != http.StatusOK {
			t.Fatalf("expected 200 graceful fallback on nil engine, got %d", rec.Code)
		}
		var got KnowledgeGraph
		if err := json.Unmarshal(rec.Body.Bytes(), &got); err != nil {
			t.Fatal(err)
		}
		if got.Available || len(got.Nodes) != 0 {
			t.Fatalf("expected unavailable empty graph, got %+v", got)
		}
	})
}

func newTestAppWithEngine(t *testing.T, engURL string) http.Handler {
	t.Helper()
	var eng *engine.Client
	if engURL != "" {
		var err error
		eng, err = engine.New(engURL, "")
		if err != nil {
			t.Fatal(err)
		}
	}
	return New(Config{
		Port:   DefaultPort,
		Token:  testToken,
		Engine: eng,
	})
}

func loginTestApp(t *testing.T, h http.Handler) *http.Cookie {
	t.Helper()
	req := httptest.NewRequest(http.MethodPost, "http://127.0.0.1:"+DefaultPort+"/api/session",
		strings.NewReader(`{"token":"`+testToken+`"}`))
	req.Host = "127.0.0.1:" + DefaultPort
	req.Header.Set("Origin", "http://127.0.0.1:"+DefaultPort)
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("X-Tona-App", "1")
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, req)
	if rec.Code != http.StatusNoContent {
		t.Fatalf("login failed: %d %s", rec.Code, rec.Body.String())
	}
	cookies := rec.Result().Cookies()
	if len(cookies) == 0 {
		t.Fatal("missing session cookie")
	}
	return cookies[0]
}

func getAPI(h http.Handler, cookie *http.Cookie, path string) *httptest.ResponseRecorder {
	req := httptest.NewRequest(http.MethodGet, "http://127.0.0.1:"+DefaultPort+path, nil)
	req.Host = "127.0.0.1:" + DefaultPort
	req.Header.Set("Origin", "http://127.0.0.1:"+DefaultPort)
	req.Header.Set("X-Tona-App", "1")
	if cookie != nil {
		req.AddCookie(cookie)
	}
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, req)
	return rec
}

func postAPI(h http.Handler, cookie *http.Cookie, path, body string) *httptest.ResponseRecorder {
	req := httptest.NewRequest(http.MethodPost, "http://127.0.0.1:"+DefaultPort+path, strings.NewReader(body))
	req.Host = "127.0.0.1:" + DefaultPort
	req.Header.Set("Origin", "http://127.0.0.1:"+DefaultPort)
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("X-Tona-App", "1")
	if cookie != nil {
		req.AddCookie(cookie)
	}
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, req)
	return rec
}
