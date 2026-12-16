// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"encoding/json"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tobias-nawa/tona/app/internal/notes"
	syncpkg "github.com/tobias-nawa/tona/app/internal/sync"
	"github.com/tobias-nawa/tona/app/internal/syncstore"
)

type pushStatusVectors struct {
	MaxNoteBytes         int    `json:"max_note_bytes"`
	NoteNotWritableError string `json:"note_not_writable_error"`
	Statuses             []struct {
		Status              string `json:"status"`
		KeepInOutbox        bool   `json:"keep_in_outbox"`
		IdempotencyRecorded bool   `json:"idempotency_recorded"`
	} `json:"statuses"`
	Scenarios []struct {
		Name   string `json:"name"`
		Status string `json:"status"`
		Error  string `json:"error"`
	} `json:"scenarios"`
}

func loadPushStatusVectors(t *testing.T) pushStatusVectors {
	t.Helper()
	path := filepath.Join(filepath.Dir(liveContractVectorPath(t)), "sync_push_status_vectors.json")
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	var v pushStatusVectors
	if err := json.Unmarshal(raw, &v); err != nil {
		t.Fatal(err)
	}
	return v
}

func pushNote(t *testing.T, f *fixture, opID, path, text string, baseRev int64) syncpkg.OpResult {
	t.Helper()
	payload, _ := json.Marshal(map[string]string{"text": text})
	res := doSyncPush(t, f, syncpkg.PushRequest{ClientID: "vec", Ops: []syncpkg.PushOp{{
		OpID: opID, Kind: syncpkg.OpNoteSave, EntityID: path, BaseRev: baseRev, Payload: payload,
	}}})
	if len(res.Results) != 1 {
		t.Fatalf("results = %+v", res.Results)
	}
	return res.Results[0]
}

func TestSyncPushStatusVectors(t *testing.T) {
	vec := loadPushStatusVectors(t)
	if vec.MaxNoteBytes != notes.MaxNoteBytes {
		t.Fatalf("vector max_note_bytes = %d, server MaxNoteBytes = %d", vec.MaxNoteBytes, notes.MaxNoteBytes)
	}
	if vec.NoteNotWritableError != msgNoteNotWritable {
		t.Fatalf("vector note_not_writable_error = %q, server = %q", vec.NoteNotWritableError, msgNoteNotWritable)
	}
	recorded := map[string]bool{}
	for _, st := range vec.Statuses {
		recorded[st.Status] = st.IdempotencyRecorded
	}
	for _, s := range []string{syncpkg.StatusApplied, syncpkg.StatusDuplicate, syncpkg.StatusConflictCopy, syncpkg.StatusRejected, syncpkg.StatusRetry} {
		if _, ok := recorded[s]; !ok {
			t.Errorf("vector lacks status %q", s)
		}
	}
	eng := newTodoStreamEngine(t)
	f, _, _ := newTodoFixture(t, eng.URL)
	run := pushStatusDrivers(t, f, vec.MaxNoteBytes)
	for _, sc := range vec.Scenarios {
		fn, ok := run[sc.Name]
		if !ok {
			t.Fatalf("scenario %q has no server driver", sc.Name)
		}
		got := fn()
		if got.Status != sc.Status || (sc.Error != "" && got.Error != sc.Error) {
			t.Errorf("scenario %s = %+v, want status %q error %q", sc.Name, got, sc.Status, sc.Error)
		}
		_, found, err := f.cfg.Sync.LookupIdempotency(got.OpID)
		if err != nil {
			t.Fatal(err)
		}
		if sc.Status != syncpkg.StatusDuplicate && found != recorded[sc.Status] {
			t.Errorf("scenario %s: idempotency recorded = %v, vector says %v", sc.Name, found, recorded[sc.Status])
		}
	}
}

func pushStatusDrivers(t *testing.T, f *fixture, maxBytes int) map[string]func() syncpkg.OpResult {
	t.Helper()
	if _, err := f.notes.Create("", "Private", "# p\n"); err != nil {
		t.Fatal(err)
	}
	if _, err := f.notes.SetScope("Private", notes.ScopeLocal); err != nil {
		t.Fatal(err)
	}
	if _, err := f.notes.Create("", "Base", "# base\n"); err != nil {
		t.Fatal(err)
	}
	return map[string]func() syncpkg.OpResult{
		"new_note":             func() syncpkg.OpResult { return pushNote(t, f, "op-new", "Fresh", "# fresh\n", 0) },
		"resend_after_applied": func() syncpkg.OpResult { return pushNote(t, f, "op-new", "Fresh", "# fresh\n", 0) },
		"stale_base_rev":       func() syncpkg.OpResult { return pushNote(t, f, "op-stale", "Base", "# other\n", 999) },
		"text_over_max_note_bytes": func() syncpkg.OpResult {
			return pushNote(t, f, "op-big", "Big", strings.Repeat("a", maxBytes+1), 0)
		},
		"local_only_path": func() syncpkg.OpResult { return pushNote(t, f, "op-local", "Private/Sub", "# s\n", 0) },
		"notes_store_failure": func() syncpkg.OpResult {
			if err := f.notes.Close(); err != nil {
				t.Fatal(err)
			}
			return pushNote(t, f, "op-fail", "Fresh2", "# x\n", 0)
		},
	}
}

// TestSyncPushLocalAndUnwritablePathsAnswerIdentically keeps a push from telling a local page from a missing one,
// and matches the paired HTTP answers, which are 404 (or 403 desktop_only for local text).
func TestSyncPushLocalAndUnwritablePathsAnswerIdentically(t *testing.T) {
	f, _, dev, _ := newPairedPrivacyFixture(t)
	ss, err := syncstore.Open(filepath.Join(t.TempDir(), "sync.db"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = ss.Close() })
	f.cfg.Sync = ss
	f.h = New(f.cfg)
	f.login(t)
	for _, c := range []struct{ name, text string }{
		{"Vault", "# v\n"}, {"FrontVault", "---\nscope: local\n---\n# f\n"},
	} {
		if _, err := f.notes.Create("", c.name, c.text); err != nil {
			t.Fatal(err)
		}
	}
	if _, err := f.notes.SetScope("Vault", notes.ScopeLocal); err != nil {
		t.Fatal(err)
	}
	paths := []string{"Vault", "Vault/Child", "FrontVault", "FrontVault/Child"}
	for i, p := range paths {
		res := pushNote(t, f, "op-id-"+string(rune('a'+i)), p, "# x\n", 0)
		if res.Status != syncpkg.StatusRejected || res.Error != msgNoteNotWritable {
			t.Errorf("sync push to local path %q = %+v, want rejected %q", p, res, msgNoteNotWritable)
		}
	}
	res := pushNote(t, f, "op-fm", "Anywhere", "---\nscope: local\n---\nx", 0)
	if res.Status != syncpkg.StatusRejected || res.Error != msgNoteNotWritable {
		t.Errorf("sync push of local frontmatter text = %+v, want rejected %q", res, msgNoteNotWritable)
	}
	for _, p := range paths[:2] {
		body := `{"path":"` + p + `","text":"# x\n"}`
		got := f.do(t, lanBearerRequest(http.MethodPut, "/api/notes/page", body, dev.DeviceToken))
		if got.Code != http.StatusNotFound {
			t.Errorf("paired PUT local path %q = %d, want 404", p, got.Code)
		}
	}
}
