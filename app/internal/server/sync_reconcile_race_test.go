// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"encoding/base64"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"sync"
	"sync/atomic"
	"testing"
)

func TestSyncConcurrentReconciliationNoSpuriousTombstones(t *testing.T) {
	eng := newTodoStreamEngine(t)
	f, _, _ := newTodoFixture(t, eng.URL)

	const numEntities = 20
	var doneWriters atomic.Bool
	errCh := make(chan string, 64)
	recordErr := func(msg string) {
		select {
		case errCh <- msg:
		default:
		}
	}

	var pullWG sync.WaitGroup
	for p := range 4 {
		pullWG.Add(1)
		go runSyncPuller(&pullWG, f, p, &doneWriters, recordErr)
	}

	var writeWG sync.WaitGroup
	writeWG.Add(3)
	go runRaceNoteWriter(&writeWG, f, numEntities, recordErr)
	go runRaceDocWriter(&writeWG, f, numEntities, recordErr)
	go runRaceChatWriter(&writeWG, f, numEntities, recordErr)

	writeWG.Wait()
	doneWriters.Store(true)
	pullWG.Wait()
	close(errCh)
	for msg := range errCh {
		t.Fatal(msg)
	}

	final := doSyncPull(t, f, 0)
	if len(final.Notes) != numEntities {
		t.Fatalf("final sync notes = %d, want %d", len(final.Notes), numEntities)
	}
	if len(final.Documents) != numEntities {
		t.Fatalf("final sync documents = %d, want %d", len(final.Documents), numEntities)
	}
	if len(final.Chats) != numEntities {
		t.Fatalf("final sync chats = %d, want %d", len(final.Chats), numEntities)
	}
}

func runSyncPuller(wg *sync.WaitGroup, f *fixture, worker int, done *atomic.Bool, fail func(string)) {
	defer wg.Done()
	var cursor int64
	for !done.Load() {
		resp, ok := trySyncPull(f, cursor)
		if !ok {
			fail(fmt.Sprintf("puller %d: non-200 sync pull", worker))
			return
		}
		assertNoSpuriousTombstones(resp, fail)
		if resp.Cursor > cursor {
			cursor = resp.Cursor
		}
	}
	if resp, ok := trySyncPull(f, cursor); ok {
		assertNoSpuriousTombstones(resp, fail)
	}
}

func runRaceNoteWriter(wg *sync.WaitGroup, f *fixture, n int, fail func(string)) {
	defer wg.Done()
	for i := range n {
		body, _ := json.Marshal(map[string]string{
			"name": fmt.Sprintf("RaceNote-%02d", i),
			"text": fmt.Sprintf("# Note %d\n- [ ] Check task %d\n", i, i),
		})
		rec := doRawRequest(f, f.api(http.MethodPost, "/api/notes/pages", string(body)))
		if rec.Code != http.StatusCreated {
			fail(fmt.Sprintf("POST /api/notes/pages #%d = %d %s", i, rec.Code, rec.Body))
		}
	}
}

func runRaceDocWriter(wg *sync.WaitGroup, f *fixture, n int, fail func(string)) {
	defer wg.Done()
	for i := range n {
		raw := fmt.Sprintf("Invoice #%d\nDue date: 2026-12-%02d\nAmount: %d.00 EUR\n", i, (i%28)+1, i+10)
		body, _ := json.Marshal(map[string]string{
			"filename":       fmt.Sprintf("race-doc-%02d.txt", i),
			"content_base64": base64.StdEncoding.EncodeToString([]byte(raw)),
		})
		rec := doRawRequest(f, f.api(http.MethodPost, "/api/documents", string(body)))
		if rec.Code != http.StatusCreated {
			fail(fmt.Sprintf("POST /api/documents #%d = %d %s", i, rec.Code, rec.Body))
		}
	}
}

func runRaceChatWriter(wg *sync.WaitGroup, f *fixture, n int, fail func(string)) {
	defer wg.Done()
	for i := range n {
		body, _ := json.Marshal(map[string]string{"title": fmt.Sprintf("RaceChat-%02d", i)})
		rec := doRawRequest(f, f.api(http.MethodPost, "/api/chats", string(body)))
		if rec.Code != http.StatusCreated && rec.Code != http.StatusOK {
			fail(fmt.Sprintf("POST /api/chats #%d = %d %s", i, rec.Code, rec.Body))
		}
	}
}

func doRawRequest(f *fixture, req *http.Request) *httptest.ResponseRecorder {
	rec := httptest.NewRecorder()
	f.h.ServeHTTP(rec, req)
	return rec
}

func trySyncPull(f *fixture, since int64) (pullRespDecoded, bool) {
	path := fmt.Sprintf("/api/sync?since=%d", since)
	rec := doRawRequest(f, f.api(http.MethodGet, path, ""))
	if rec.Code != http.StatusOK {
		return pullRespDecoded{}, false
	}
	var out pullRespDecoded
	if err := json.Unmarshal(rec.Body.Bytes(), &out); err != nil {
		return pullRespDecoded{}, false
	}
	return out, true
}

func assertNoSpuriousTombstones(resp pullRespDecoded, fail func(string)) {
	for _, n := range resp.Notes {
		if n.Deleted {
			fail(fmt.Sprintf("spurious note tombstone for live note %q", n.Path))
		}
	}
	for _, d := range resp.Documents {
		if d.Deleted {
			fail(fmt.Sprintf("spurious document tombstone for live document %q", d.ID))
		}
	}
	for _, c := range resp.Chats {
		if c.Deleted {
			fail(fmt.Sprintf("spurious chat tombstone for live chat %q", c.ID))
		}
	}
	for _, td := range resp.Todos {
		if td.DeletedAt != "" {
			fail(fmt.Sprintf("spurious todo tombstone for live todo %q", td.ID))
		}
	}
}
