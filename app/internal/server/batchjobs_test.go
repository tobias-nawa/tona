// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"context"
	"encoding/json"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/tobias-nawa/tona/app/internal/batchjobs"
)

func newBatchFixture(t *testing.T) (*fixture, *batchjobs.Store, *batchjobs.Runner, string) {
	t.Helper()
	f := newFixture(t, "http://127.0.0.1:"+closedPort(t), "")
	st, err := batchjobs.Open(filepath.Join(t.TempDir(), "batch-jobs.db"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = st.Close() })
	proc := &batchjobs.Processor{}
	var busy atomic.Int32
	runner := batchjobs.NewRunner(st, proc, nil, func(context.Context) (bool, string) {
		return busy.Load() > 0, "Paused while you chat"
	})
	f.cfg.BatchJobs = st
	f.cfg.BatchProcessor = proc
	f.cfg.BatchRunner = runner
	f.cfg.ForegroundBusy = &busy
	f.h = New(f.cfg)
	f.login(t)

	folder := t.TempDir()
	samples := map[string]string{
		"a-clean.txt":    "From: Alpha Corp\nDate: 2026-11-01\nTotal: 95.00 EUR\n",
		"b-mismatch.txt": "From: Beta Corp\nDate: 2026-11-02\nItem 1  20.00\nItem 2  30.00\nTotal: 80.00 EUR\n",
		"c-nototal.txt":  "From: Gamma Notes\nDate: 2026-11-03\nMemo without invoice amount.\n",
		"d-clean.txt":    "From: Delta GmbH\nDate: 2026-11-04\nTotal: 40.00 EUR\n",
	}
	for name, body := range samples {
		if err := os.WriteFile(filepath.Join(folder, name), []byte(body), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	return f, st, runner, folder
}

func TestBatchJobsPreviewCreateFilterAndLifecycle(t *testing.T) {
	f, _, runner, folder := newBatchFixture(t)

	previewBody, _ := json.Marshal(map[string]any{"folder": folder, "task": "extract_invoices"})
	raw := mustStatus(t, f, http.MethodPost, "/api/batch-jobs/preview", string(previewBody), http.StatusOK)
	var prev batchjobs.PreviewResult
	if err := json.Unmarshal(raw, &prev); err != nil {
		t.Fatalf("decode preview: %v", err)
	}
	if prev.TotalMatched != 4 || prev.SampledCount != 3 || prev.NeedsReviewCount != 2 {
		t.Fatalf("unexpected preview: %+v", prev)
	}

	// Preview must not persist a job.
	raw = mustStatus(t, f, http.MethodGet, "/api/batch-jobs", "", http.StatusOK)
	var listed struct {
		Jobs []batchjobs.Job `json:"jobs"`
	}
	if err := json.Unmarshal(raw, &listed); err != nil || len(listed.Jobs) != 0 {
		t.Fatalf("preview persisted unexpected jobs: %s", raw)
	}

	createBody, _ := json.Marshal(map[string]any{
		"folder":        folder,
		"task":          "extract_invoices",
		"schedule_mode": "now",
	})
	raw = mustStatus(t, f, http.MethodPost, "/api/batch-jobs", string(createBody), http.StatusCreated)
	var created struct {
		Job batchjobs.Job `json:"job"`
	}
	if err := json.Unmarshal(raw, &created); err != nil || created.Job.ID == "" || created.Job.TotalFiles != 4 {
		t.Fatalf("unexpected created job: %s", raw)
	}

	for range 10 {
		if !runner.Step(context.Background()) {
			break
		}
	}
	raw = mustStatus(t, f, http.MethodGet, "/api/batch-jobs/"+created.Job.ID+"?status=needs_review", "", http.StatusOK)
	var detail struct {
		Job   batchjobs.Job    `json:"job"`
		Items []batchjobs.Item `json:"items"`
	}
	if err := json.Unmarshal(raw, &detail); err != nil {
		t.Fatalf("decode detail: %v", err)
	}
	if detail.Job.State != batchjobs.StateDone || len(detail.Items) != 2 {
		t.Fatalf("unexpected detail: job=%+v items=%d", detail.Job, len(detail.Items))
	}

	mustStatus(t, f, http.MethodPost, "/api/batch-jobs/"+created.Job.ID+"/retry", `{}`, http.StatusOK)
	mustStatus(t, f, http.MethodPost, "/api/batch-jobs/"+created.Job.ID+"/pause", `{}`, http.StatusOK)
	mustStatus(t, f, http.MethodPost, "/api/batch-jobs/"+created.Job.ID+"/resume", `{}`, http.StatusOK)
	mustStatus(t, f, http.MethodPost, "/api/batch-jobs/"+created.Job.ID+"/cancel", `{}`, http.StatusOK)
	mustStatus(t, f, http.MethodDelete, "/api/batch-jobs/"+created.Job.ID, "", http.StatusNoContent)
}

func TestBatchJobsSecurityGuardsAndValidation(t *testing.T) {
	f, _, _, folder := newBatchFixture(t)

	// Path traversal rejected with 400.
	mustStatus(t, f, http.MethodPost, "/api/batch-jobs/preview", `{"folder":"/tmp/../etc","task":"extract_invoices"}`, http.StatusBadRequest)
	mustStatus(t, f, http.MethodPost, "/api/batch-jobs", `{"folder":"../etc","task":"extract_invoices"}`, http.StatusBadRequest)

	// Missing X-Tona-App header rejected by guard.
	req := f.api(http.MethodPost, "/api/batch-jobs/preview", `{"folder":"`+strings.ReplaceAll(folder, `\`, `\\`)+`","task":"extract_invoices"}`)
	req.Header.Del("X-Tona-App")
	if res := f.do(t, req); res.Code != http.StatusForbidden {
		t.Fatalf("missing X-Tona-App want 403, got %d", res.Code)
	}

	// Foreign Origin rejected by guard.
	req = f.api(http.MethodPost, "/api/batch-jobs", `{"folder":"`+strings.ReplaceAll(folder, `\`, `\\`)+`","task":"extract_invoices"}`)
	req.Header.Set("Origin", "https://evil.example")
	if res := f.do(t, req); res.Code != http.StatusForbidden {
		t.Fatalf("foreign Origin want 403, got %d", res.Code)
	}

	// Unauthenticated request rejected with 401.
	req = f.api(http.MethodGet, "/api/batch-jobs", "")
	req.Header.Del("Cookie")
	if res := f.do(t, req); res.Code != http.StatusUnauthorized {
		t.Fatalf("unauthenticated GET want 401, got %d", res.Code)
	}
}
