// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package batchjobs

import (
	"context"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"sync/atomic"
	"testing"

	"github.com/tobias-nawa/tona/app/internal/engine"
)

func TestRunnerStepIdleMakesZeroEngineHTTPRequests(t *testing.T) {
	var hits atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		hits.Add(1)
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte(`{"running":true}`))
	}))
	defer srv.Close()

	st, err := Open(filepath.Join(t.TempDir(), "batch.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer st.Close()

	eng, err := engine.New(srv.URL, "")
	if err != nil {
		t.Fatal(err)
	}
	busyCalls := 0
	runner := NewRunner(st, &Processor{}, eng, func(context.Context) (bool, string) {
		busyCalls++
		return false, ""
	})
	if ran := runner.Step(context.Background()); ran {
		t.Fatal("expected Step to return false when no jobs exist")
	}
	if hits.Load() != 0 || busyCalls != 0 {
		t.Fatalf("idle Step queried engine/busy: httpHits=%d busyCalls=%d; want 0", hits.Load(), busyCalls)
	}
}
