// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package server

import (
	"encoding/json"
	"errors"
	"strings"
	"testing"
	"time"

	"github.com/tobias-nawa/tona/app/internal/chats"
	"github.com/tobias-nawa/tona/app/internal/notes"
	syncpkg "github.com/tobias-nawa/tona/app/internal/sync"
)

func assertRejectedAndCleanLedger(t *testing.T, f *fixture, results []syncpkg.OpResult, absentPaths []string) {
	t.Helper()
	for i, r := range results {
		if r.Status != syncpkg.StatusRejected {
			t.Fatalf("op[%d] (%s) = %+v, want rejected", i, r.OpID, r)
		}
	}
	for _, p := range absentPaths {
		if _, err := f.notes.Page(p); !errors.Is(err, notes.ErrNotFound) {
			t.Fatalf("rejected note %q exists on disk: err=%v", p, err)
		}
	}
	liveNotes, err := f.cfg.Sync.LiveEntityRevs("note")
	if err != nil {
		t.Fatal(err)
	}
	for path := range liveNotes {
		if strings.HasPrefix(path, "Private") || strings.HasPrefix(path, "FrontPrivate") ||
			path == "Projects/NewLocal" || strings.Contains(path, "Offline conflict") {
			t.Fatalf("local-only or rejected note %q recorded as live in sync_ledger", path)
		}
	}
}

func TestSyncPushRejectsCreateInLocalFolderAndFrontmatterScopeLocal(t *testing.T) {
	eng := newTodoStreamEngine(t)
	f, _, _ := newTodoFixture(t, eng.URL)
	roadmapRev := seedSyncNotes(t, f)

	if _, err := f.notes.Create("", "Private", "# Private folder\n"); err != nil {
		t.Fatal(err)
	}
	if _, err := f.notes.SetScope("Private", notes.ScopeLocal); err != nil {
		t.Fatal(err)
	}
	if _, err := f.notes.Create("", "FrontPrivate", "---\nscope: local\n---\n# Private\n"); err != nil {
		t.Fatal(err)
	}

	localPayload, _ := json.Marshal(map[string]string{"text": "---\nscope: local\n---\n# Secret\n"})
	res := doSyncPush(t, f, syncpkg.PushRequest{
		ClientID: "ios-local-test",
		Ops: []syncpkg.PushOp{
			{
				OpID: "op-create-in-sidecar-local", Kind: syncpkg.OpNoteSave, EntityID: "Private/Sub",
				Payload: json.RawMessage(`{"text":"# Sub under local folder\n"}`),
			},
			{
				OpID: "op-create-in-frontmatter-local", Kind: syncpkg.OpNoteSave, EntityID: "FrontPrivate/Sub",
				Payload: json.RawMessage(`{"text":"# Sub under frontmatter local\n"}`),
			},
			{
				OpID: "op-create-frontmatter-local", Kind: syncpkg.OpNoteSave, EntityID: "Projects/NewLocal",
				Payload: localPayload,
			},
			{
				OpID: "op-update-frontmatter-local", Kind: syncpkg.OpNoteSave, EntityID: "Projects/Roadmap",
				BaseRev: roadmapRev, Payload: localPayload,
			},
			{
				OpID: "op-conflict-frontmatter-local", Kind: syncpkg.OpNoteSave, EntityID: "Projects/Roadmap",
				BaseRev: 999, Payload: localPayload,
			},
		},
	})

	assertRejectedAndCleanLedger(t, f, res.Results, []string{"Private/Sub", "FrontPrivate/Sub", "Projects/NewLocal"})
	pg, err := f.notes.Page("Projects/Roadmap")
	if err != nil || pg.Text != "# Roadmap v1\n" {
		t.Fatalf("Projects/Roadmap was modified: err=%v text=%q", err, pg.Text)
	}
}

func TestSyncNoteHelpersNeverRecordLocalInLedger(t *testing.T) {
	eng := newTodoStreamEngine(t)
	f, _, _ := newTodoFixture(t, eng.URL)
	if _, err := f.notes.Create("", "LocalOnly", "---\nscope: local\n---\n# Secret\n"); err != nil {
		t.Fatal(err)
	}
	a := &api{cfg: f.cfg, sync: newSyncState()}
	now := time.Now().UTC()

	fin := a.finishSyncedNoteSave(f.cfg.Sync, "op-fin-local", "LocalOnly", now)
	if fin.Status != syncpkg.StatusRejected {
		t.Fatalf("finishSyncedNoteSave(local) = %+v, want rejected", fin)
	}
	cc := a.saveNoteConflictCopy(f.cfg.Sync, noteConflictReq{
		opID:     "op-cc-local",
		actor:    notes.Actor{By: "user", Label: "Offline sync"},
		segs:     []string{"LocalOnly"},
		origPath: "LocalOnly",
		text:     "# Copy\n",
		curRev:   1,
		now:      now,
	})
	if cc.Status != syncpkg.StatusRejected {
		t.Fatalf("saveNoteConflictCopy(local) = %+v, want rejected", cc)
	}
	liveNotes, err := f.cfg.Sync.LiveEntityRevs("note")
	if err != nil {
		t.Fatal(err)
	}
	if len(liveNotes) != 0 {
		t.Fatalf("sync_ledger recorded local note(s) as live: %+v", liveNotes)
	}
}

func seedLocalChat(t *testing.T, f *fixture, title string, msgs ...chats.Message) string {
	t.Helper()
	c, err := f.store.Create(title)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := f.store.Append(c.ID, msgs...); err != nil {
		t.Fatal(err)
	}
	return c.ID
}

func indexChatsByID(items []syncpkg.ChatSyncItem) map[string]syncpkg.ChatSyncItem {
	out := make(map[string]syncpkg.ChatSyncItem, len(items))
	for _, ch := range items {
		out[ch.ID] = ch
	}
	return out
}

func assertChatTombstoned(t *testing.T, f *fixture, cursor int64, id string) {
	t.Helper()
	delta := doSyncPull(t, f, cursor)
	tombstoned := false
	for _, ch := range delta.Chats {
		if ch.ID == id && ch.Deleted {
			tombstoned = true
		}
	}
	if !tombstoned {
		t.Fatalf("chat %s transitioned to all-local was not tombstoned: %+v", id, delta.Chats)
	}
	if ch, ok := indexChatsByID(doSyncPull(t, f, 0).Chats)[id]; ok {
		t.Fatalf("all-local chat still present in since=0 snapshot: %+v", ch)
	}
}

func TestSyncPullExcludesAllLocalChatsAndSanitizesLocalFirstMessageTitles(t *testing.T) {
	eng := newTodoStreamEngine(t)
	f, _, _ := newTodoFixture(t, eng.URL)
	now := time.Now().UTC()

	allLocalID := seedLocalChat(t, f, "",
		chats.Message{Role: "user", Content: "Salary negotiation secret ALPHA-991", Scope: chats.ScopeLocal, Time: now},
		chats.Message{Role: "assistant", Content: "Private reply", Scope: chats.ScopeLocal, Time: now},
	)
	if _, err := f.store.InsertCompact(allLocalID, 2, "summary", 2); err != nil {
		t.Fatal(err)
	}
	mixedAutoID := seedLocalChat(t, f, "",
		chats.Message{Role: "user", Content: "Secret diagnosis MED-8821", Scope: chats.ScopeLocal, Time: now},
		chats.Message{Role: "assistant", Content: "General wellness advice", Time: now},
	)
	mixedCustomID := seedLocalChat(t, f, "Weekly Check-in",
		chats.Message{Role: "user", Content: "Private note SECRET-551", Scope: chats.ScopeLocal, Time: now},
		chats.Message{Role: "assistant", Content: "Shared summary", Time: now},
	)
	becomesLocalID := seedLocalChat(t, f, "",
		chats.Message{Role: "user", Content: "Initial shared prompt", Time: now},
	)

	snap := doSyncPull(t, f, 0)
	byID := indexChatsByID(snap.Chats)
	if ch, leaked := byID[allLocalID]; leaked {
		t.Fatalf("all-local chat leaked into GET /api/sync: %+v", ch)
	}
	if got := byID[mixedAutoID]; got.ID == "" || strings.Contains(got.Title, "MED-8821") || got.Title != chats.DefaultTitle {
		t.Fatalf("mixed chat leaked local first-message auto-title: %+v", got)
	}
	if got := byID[mixedCustomID]; got.Title != "Weekly Check-in" {
		t.Fatalf("custom title chat = %+v, want Weekly Check-in", got)
	}
	if _, ok := byID[becomesLocalID]; !ok {
		t.Fatalf("shared chat missing before scope transition")
	}

	if _, err := f.store.SetMessageScope(becomesLocalID, 0, chats.ScopeLocal); err != nil {
		t.Fatal(err)
	}
	assertChatTombstoned(t, f, snap.Cursor, becomesLocalID)
}
