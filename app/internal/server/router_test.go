// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/tobias-nawa/tona/app/internal/httpx"
)

type writeDeadlineSpy struct {
	*httptest.ResponseRecorder
	deadlines []time.Time
}

func (s *writeDeadlineSpy) SetWriteDeadline(t time.Time) error {
	s.deadlines = append(s.deadlines, t)
	return nil
}

func TestRouteModulesDeclareAllStreamingEndpoints(t *testing.T) {
	fe := newFakeEngine(t, "")
	f := newFixture(t, fe.URL, "")
	s, _ := newServer(f.cfg)

	gotStreaming := map[string]bool{}
	for _, rm := range s.routes {
		if rm.Streaming {
			gotStreaming[rm.Pattern] = true
		}
	}
	wantStreaming := []string{
		"POST /api/chats/{id}/messages",
		"POST /api/chats/{id}/compact",
		"POST /api/audio/transcriptions",
		"POST /api/notes/chat",
		"POST /api/documents/query",
		"POST /api/documents/reorganize/propose",
		"POST /api/todos/ask",
		"POST /api/todos/{id}/ask",
		"POST /api/knowledge/ask",
		"POST /api/scheduled/{id}/run",
	}
	for _, pat := range wantStreaming {
		if !gotStreaming[pat] {
			t.Errorf("streaming route %q missing declarative HandleStream registration", pat)
		}
	}
	if len(gotStreaming) != len(wantStreaming) {
		t.Errorf("streaming route count = %d, want %d (got %v)", len(gotStreaming), len(wantStreaming), gotStreaming)
	}
}

func TestStreamGuardBypassesWriteDeadlineAndBodyLimit(t *testing.T) {
	s := &api{}
	mux := http.NewServeMux()
	rb := newRouteBuilder(s, mux)
	rb.writeDeadline = 2 * time.Second
	rb.nonStreamMaxBody = 16

	streamMod := routeModule{
		name: "test-mod",
		register: func(r RouteRegistrar) {
			r.Register("POST /api/test/standard", func(w http.ResponseWriter, req *http.Request) {
				if _, err := io.ReadAll(req.Body); httpx.IsBodyTooLarge(err) {
					httpx.WriteError(w, http.StatusRequestEntityTooLarge, "too_large", "Body too large.")
					return
				}
				w.WriteHeader(http.StatusOK)
			}, RouteOpts{Public: true})

			r.Register("POST /api/test/stream", func(w http.ResponseWriter, req *http.Request) {
				data, err := io.ReadAll(req.Body)
				if err != nil {
					t.Errorf("stream body read failed: %v", err)
					w.WriteHeader(http.StatusInternalServerError)
					return
				}
				if s.beginRestore() {
					t.Error("beginRestore must fail while a streamGuard request is active")
					s.endRestore()
				}
				w.WriteHeader(http.StatusOK)
				_, _ = w.Write(data)
			}, RouteOpts{Public: true, Streaming: true})
		},
	}
	streamMod.RegisterRoutes(rb)

	bigBody := strings.Repeat("x", 64)

	// 1. Non-streaming route enforces write deadline (set + cleared) and non-streaming body cap.
	stdSpy := &writeDeadlineSpy{ResponseRecorder: httptest.NewRecorder()}
	mux.ServeHTTP(stdSpy, httptest.NewRequest(http.MethodPost, "/api/test/standard", strings.NewReader(bigBody)))
	if stdSpy.Code != http.StatusRequestEntityTooLarge {
		t.Fatalf("standard oversized request = %d, want 413", stdSpy.Code)
	}
	if len(stdSpy.deadlines) != 2 || stdSpy.deadlines[0].IsZero() || !stdSpy.deadlines[1].IsZero() {
		t.Fatalf("standard route write deadlines = %v, want [non-zero, zero]", stdSpy.deadlines)
	}

	// 2. Streaming route clears write deadline, bypasses non-streaming body cap, and tracks activeStreams.
	streamSpy := &writeDeadlineSpy{ResponseRecorder: httptest.NewRecorder()}
	mux.ServeHTTP(streamSpy, httptest.NewRequest(http.MethodPost, "/api/test/stream", strings.NewReader(bigBody)))
	if streamSpy.Code != http.StatusOK || streamSpy.Body.String() != bigBody {
		t.Fatalf("stream request = %d len=%d, want 200 len=%d", streamSpy.Code, streamSpy.Body.Len(), len(bigBody))
	}
	if len(streamSpy.deadlines) != 1 || !streamSpy.deadlines[0].IsZero() {
		t.Fatalf("streaming route write deadlines = %v, want single zero clear", streamSpy.deadlines)
	}

	// 3. After the streaming request completes, activeStreams drops to 0 and restore succeeds.
	if !s.beginRestore() {
		t.Fatal("expected beginRestore to succeed after stream completed")
	}

	// 4. While restore is active, new streaming requests fail fast with 409 restore_in_progress.
	conflictRec := httptest.NewRecorder()
	mux.ServeHTTP(conflictRec, httptest.NewRequest(http.MethodPost, "/api/test/stream", strings.NewReader("hi")))
	if conflictRec.Code != http.StatusConflict || !strings.Contains(conflictRec.Body.String(), "restore_in_progress") {
		t.Fatalf("stream during restore = %d %s, want 409 restore_in_progress", conflictRec.Code, conflictRec.Body.String())
	}
	s.endRestore()
}
