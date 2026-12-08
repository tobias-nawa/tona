// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package engine

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"testing"
)

func TestClientLedgerParsesLiveAndPersistedSessions(t *testing.T) {
	var gotQuery string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/tona/v1/context/ledger" {
			http.NotFound(w, r)
			return
		}
		gotQuery = r.URL.RawQuery
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{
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
							"text": "Require X-Tona-Admin-Confirm in engine/server/tona_v1/routes_v1.cpp",
							"status": "superseded",
							"valid_from": 1,
							"valid_until": 2,
							"superseded_by": "D2",
							"files": ["engine/server/tona_v1/routes_v1.cpp"],
							"section": 1,
							"scope": "server",
							"reason": "Tightened confirmation check"
						},
						{
							"id": "D2",
							"kind": "decision",
							"text": "Require X-Tona-Admin-Confirm on all admin routes",
							"status": "active",
							"valid_from": 2,
							"valid_until": null,
							"superseded_by": null,
							"files": ["engine/server/tona_v1/routes_v1.cpp"],
							"section": 2,
							"scope": "server",
							"pinned": true
						}
					]
				}
			]
		}`))
	}))
	defer srv.Close()

	c, err := New(srv.URL, "")
	if err != nil {
		t.Fatal(err)
	}
	res, err := c.Ledger(context.Background(), true)
	if err != nil {
		t.Fatalf("Ledger failed: %v", err)
	}
	if gotQuery != "include_persisted=1" {
		t.Fatalf("query = %q, want include_persisted=1", gotQuery)
	}
	if !res.LookbackEnabled || len(res.Sessions) != 1 || len(res.Sessions[0].Entries) != 2 {
		t.Fatalf("unexpected ledger response: %+v", res)
	}
	e0 := res.Sessions[0].Entries[0]
	if e0.SupersededBy == nil || *e0.SupersededBy != "D2" || e0.ValidUntil == nil || *e0.ValidUntil != 2 {
		t.Fatalf("unexpected superseded fields: %+v", e0)
	}
	e1 := res.Sessions[0].Entries[1]
	if e1.SupersededBy != nil || e1.ValidUntil != nil || !e1.Pinned {
		t.Fatalf("active entry should be pinned and have nil superseded_by/valid_until: %+v", e1)
	}
}

func TestClientMutateLedgerItem(t *testing.T) {
	var gotBody map[string]string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost || r.URL.Path != "/tona/v1/context/ledger/item" {
			http.NotFound(w, r)
			return
		}
		if err := json.NewDecoder(r.Body).Decode(&gotBody); err != nil {
			http.Error(w, "bad body", http.StatusBadRequest)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"api_version":"1","status":"ok","session":"deadbeef12345678","action":"pin","entry":{"id":"D2","status":"active","pinned":true}}`))
	}))
	defer srv.Close()

	c, err := New(srv.URL, "")
	if err != nil {
		t.Fatal(err)
	}
	res, err := c.MutateLedgerItem(context.Background(), "deadbeef12345678", "D2", "pin")
	if err != nil {
		t.Fatalf("MutateLedgerItem failed: %v", err)
	}
	if gotBody["session"] != "deadbeef12345678" || gotBody["id"] != "D2" || gotBody["action"] != "pin" {
		t.Fatalf("unexpected request payload: %+v", gotBody)
	}
	if res.Status != "ok" || !res.Entry.Pinned || res.Entry.ID != "D2" {
		t.Fatalf("unexpected response: %+v", res)
	}
}

func TestClientLedgerErrors(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		http.Error(w, `{"error":{"message":"not found"}}`, http.StatusNotFound)
	}))
	defer srv.Close()
	c, err := New(srv.URL, "")
	if err != nil {
		t.Fatal(err)
	}
	_, err = c.Ledger(context.Background(), false)
	var he *HTTPError
	if !errors.As(err, &he) || he.Status != http.StatusNotFound {
		t.Fatalf("expected 404 HTTPError, got %v", err)
	}
}
