// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package main

import "net/http"

const fixtureLedgerJSON = `{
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
          "reason": "Expanded confirmation header to all admin mutation routes"
        },
        {
          "id": "D2",
          "kind": "decision",
          "anchor": "engine/server/tona_v1/routes_v1.cpp",
          "anchors": ["engine/server/tona_v1/routes_v1.cpp", "X-Tona-Admin-Confirm"],
          "text": "Require X-Tona-Admin-Confirm on all admin mutation routes",
          "status": "active",
          "valid_from": 2,
          "valid_until": null,
          "superseded_by": null,
          "files": ["engine/server/tona_v1/routes_v1.cpp", "engine/server/tona_v1/admin.cpp"],
          "section": 2,
          "scope": "server"
        },
        {
          "id": "R1",
          "kind": "rule",
          "anchor": "engine/server/tona_v1/routes_v1.cpp",
          "text": "Never return raw prompt text from /tona/v1/context/ledger",
          "status": "active",
          "valid_from": 1,
          "valid_until": null,
          "superseded_by": null,
          "files": ["engine/server/tona_v1/routes_v1.cpp"],
          "section": 1,
          "scope": "server"
        },
        {
          "id": "G1",
          "kind": "goal",
          "anchor": "engine/server/tona_v1/admin.cpp",
          "text": "Keep admin control routes loopback-only with explicit confirmation",
          "status": "active",
          "valid_from": 1,
          "valid_until": null,
          "superseded_by": null,
          "files": ["engine/server/tona_v1/admin.cpp"],
          "section": 1,
          "scope": "server"
        },
        {
          "id": "T1",
          "kind": "open_task",
          "anchor": "engine/server/tests/test_routes.cpp",
          "text": "Add negative test when X-Tona-Admin-Confirm is missing",
          "status": "active",
          "valid_from": 3,
          "valid_until": null,
          "superseded_by": null,
          "files": ["engine/server/tests/test_routes.cpp"],
          "section": 3,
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
          "id": "D3",
          "kind": "decision",
          "anchor": "app/web/js/graph.js",
          "text": "Lay out graph nodes with iterative spring force simulation",
          "status": "superseded",
          "valid_from": 1,
          "valid_until": 2,
          "superseded_by": "D4",
          "files": ["app/web/js/graph.js"],
          "section": 1,
          "scope": "app",
          "reason": "Replaced force layout with deterministic radial sectors to avoid jitter"
        },
        {
          "id": "D4",
          "kind": "decision",
          "anchor": "app/web/js/graph.js",
          "text": "Use deterministic concentric radial sectors for scopes, files, and entries",
          "status": "active",
          "valid_from": 2,
          "valid_until": null,
          "superseded_by": null,
          "files": ["app/web/js/graph.js", "app/web/js/graph-layout.js"],
          "section": 2,
          "scope": "app"
        },
        {
          "id": "R2",
          "kind": "rule",
          "anchor": "app/web/js/graph.js",
          "text": "Strict CSP: construct all SVG and DOM nodes without innerHTML",
          "status": "active",
          "valid_from": 1,
          "valid_until": null,
          "superseded_by": null,
          "files": ["app/web/js/graph.js"],
          "section": 1,
          "scope": "app"
        },
        {
          "id": "F1",
          "kind": "fact",
          "anchor": "app/internal/server/ledger.go",
          "text": "Graph endpoint degrades cleanly when the engine is stopped",
          "status": "active",
          "valid_from": 2,
          "valid_until": null,
          "superseded_by": null,
          "files": ["app/internal/server/ledger.go"],
          "section": 2,
          "scope": "app"
        }
      ]
    }
  ]
}`

func (e *fakeEngine) handleLedger(w http.ResponseWriter, state string) {
	w.Header().Set("Content-Type", "application/json")
	if state == "ledger-empty" {
		_, _ = w.Write([]byte(`{"api_version":"1","lookback_enabled":true,"sessions":[]}`))
		return
	}
	_, _ = w.Write([]byte(fixtureLedgerJSON))
}
