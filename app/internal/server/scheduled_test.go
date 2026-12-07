// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"context"
	"encoding/json"
	"net/http"
	"path/filepath"
	"testing"
	"time"

	"github.com/tobias-nawa/tona/app/internal/schedule"
)

func newScheduledFixture(t *testing.T) (*fixture, *schedule.Store, *schedule.Clock) {
	t.Helper()
	f := newFixture(t, "http://127.0.0.1:"+closedPort(t), "")
	sched, err := schedule.Open(filepath.Join(t.TempDir(), "scheduled.db"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = sched.Close() })
	clk := schedule.NewClock(sched, nil)
	f.cfg.Schedule = sched
	f.cfg.Clock = clk
	f.h = New(f.cfg)
	f.login(t)
	return f, sched, clk
}

func mustStatus(t *testing.T, f *fixture, method, path, body string, want int) []byte {
	t.Helper()
	res := f.do(t, f.api(method, path, body))
	if res.Code != want {
		t.Fatalf("%s %s: %d %s (want %d)", method, path, res.Code, res.Body, want)
	}
	return res.Body.Bytes()
}

func TestScheduledParseAndCRUD(t *testing.T) {
	f, _, _ := newScheduledFixture(t)

	raw := mustStatus(t, f, http.MethodPost, "/api/scheduled/parse", `{"text":"every first Monday 9:00"}`, http.StatusOK)
	var parsed struct {
		OK    bool   `json:"ok"`
		RRule string `json:"rrule"`
	}
	if err := json.Unmarshal(raw, &parsed); err != nil || !parsed.OK || parsed.RRule != "FREQ=MONTHLY;BYDAY=1MO" {
		t.Fatalf("parse body: %s", raw)
	}

	raw = mustStatus(t, f, http.MethodPost, "/api/scheduled",
		`{"title":"Send invoices","when":"every first Monday 9:00","missed_policy":"catch_up"}`, http.StatusCreated)
	var created scheduledItemDTO
	if err := json.Unmarshal(raw, &created); err != nil || created.ID == "" || created.CreatorLabel != "you" {
		t.Fatalf("created: %+v", created)
	}

	mustStatus(t, f, http.MethodPost, "/api/scheduled/"+created.ID+"/pause", `{"paused":true}`, http.StatusOK)
	mustStatus(t, f, http.MethodPatch, "/api/scheduled/"+created.ID, `{"title":"Send monthly invoices","paused":false}`, http.StatusOK)

	raw = mustStatus(t, f, http.MethodGet, "/api/scheduled", "", http.StatusOK)
	var listed struct {
		Items       []scheduledItemDTO `json:"items"`
		ActiveCount int                `json:"active_count"`
	}
	if err := json.Unmarshal(raw, &listed); err != nil || listed.ActiveCount != 1 || listed.Items[0].Title != "Send monthly invoices" {
		t.Fatalf("list: %s", raw)
	}

	mustStatus(t, f, http.MethodDelete, "/api/scheduled/"+created.ID, "", http.StatusNoContent)
}

func TestScheduledDueLaterDoneAndCatchUp(t *testing.T) {
	f, sched, clk := newScheduledFixture(t)
	past := time.Now().Add(-30 * time.Minute)
	rem, err := sched.Create(schedule.CreateInput{Title: "Pay tax", DueAt: past})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := clk.CatchUp(context.Background()); err != nil {
		t.Fatal(err)
	}

	// List reports both due item and startup catch-up summary.
	res := f.do(t, f.api(http.MethodGet, "/api/scheduled", ""))
	var listed struct {
		DueCount int                      `json:"due_count"`
		CatchUp  *schedule.CatchUpSummary `json:"catch_up"`
	}
	if err := json.Unmarshal(res.Body.Bytes(), &listed); err != nil || listed.DueCount != 1 || listed.CatchUp == nil {
		t.Fatalf("expected due + catch-up: %s", res.Body)
	}

	// Snooze hides it from due list.
	res = f.do(t, f.api(http.MethodPost, "/api/scheduled/"+rem.ID+"/later", `{"minutes":60}`))
	if res.Code != http.StatusOK {
		t.Fatalf("later: %d %s", res.Code, res.Body)
	}
	res = f.do(t, f.api(http.MethodGet, "/api/scheduled", ""))
	listed.DueCount = -1
	if err := json.Unmarshal(res.Body.Bytes(), &listed); err != nil || listed.DueCount != 0 {
		t.Fatalf("expected due_count=0 after snooze: %s", res.Body)
	}

	// Dismiss catch-up banner.
	res = f.do(t, f.api(http.MethodPost, "/api/scheduled/catch-up/dismiss", `{}`))
	if res.Code != http.StatusNoContent {
		t.Fatalf("dismiss: %d %s", res.Code, res.Body)
	}
	res = f.do(t, f.api(http.MethodGet, "/api/scheduled", ""))
	listed.CatchUp = &schedule.CatchUpSummary{}
	if err := json.Unmarshal(res.Body.Bytes(), &listed); err != nil || listed.CatchUp != nil {
		t.Fatalf("expected nil catch-up after dismiss: %s", res.Body)
	}

	// Mark done removes one-off entry from active list.
	res = f.do(t, f.api(http.MethodPost, "/api/scheduled/"+rem.ID+"/done", `{}`))
	if res.Code != http.StatusOK {
		t.Fatalf("done: %d %s", res.Code, res.Body)
	}
}
