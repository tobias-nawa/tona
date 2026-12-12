// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package agentd

import (
	"bytes"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func TestHandlePauseNotificationsReturns409OnFuturePolicyVersion(t *testing.T) {
	base := time.Date(2026, 12, 8, 12, 0, 0, 0, time.UTC)
	d, _, _, _ := newTestDaemon(t, base)
	h := d.Handler()

	policyPath := filepath.Join(d.cfg.DataDir, "notify-policy.json")
	futurePayload := []byte("{\n  \"version\": 99,\n  \"quiet_hours\": {\"enabled\": true, \"start\": \"22:00\", \"end\": \"07:00\"}\n}\n")
	if err := os.WriteFile(policyPath, futurePayload, 0o600); err != nil {
		t.Fatalf("write future policy: %v", err)
	}
	before := d.cfg.Policy.Snapshot()

	for _, body := range []string{
		`{"minutes":60}`,
		`{"resume":true}`,
		`{"quiet_hours":{"enabled":true,"start":"21:00","end":"06:00"}}`,
	} {
		req := httptest.NewRequest(http.MethodPost, "http://127.0.0.1:8668/agent/v1/notifications/pause", bytes.NewBufferString(body))
		req.Host = "127.0.0.1:8668"
		req.Header.Set("Authorization", "Bearer "+d.cfg.Token)
		req.Header.Set("Content-Type", "application/json")
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, req)
		if rec.Code != http.StatusConflict || !strings.Contains(rec.Body.String(), "unsupported_policy_version") {
			t.Fatalf("POST /agent/v1/notifications/pause (%s) status = %d body = %s, want 409 unsupported_policy_version",
				body, rec.Code, rec.Body.String())
		}
	}

	if got := d.cfg.Policy.Snapshot(); got != before {
		t.Fatalf("in-memory policy mutated on 409 conflict: got=%+v want=%+v", got, before)
	}
	after, err := os.ReadFile(policyPath)
	if err != nil || !bytes.Equal(after, futurePayload) {
		t.Fatalf("future notify-policy.json was altered: err=%v got=%q", err, string(after))
	}
}
