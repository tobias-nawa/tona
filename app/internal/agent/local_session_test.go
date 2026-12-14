// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package agent

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"io"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/tobias-nawa/tona/app/internal/canvas"
	"github.com/tobias-nawa/tona/app/internal/engine"
	"github.com/tobias-nawa/tona/app/internal/notes"
	"github.com/tobias-nawa/tona/app/internal/sources"
)

type headerRecordingEngine struct {
	*httptest.Server
	mu       sync.Mutex
	script   []string
	sessions []string
}

func newHeaderRecordingEngine(t *testing.T, script ...string) *headerRecordingEngine {
	t.Helper()
	rec := &headerRecordingEngine{script: script}
	rec.Server = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.ReadAll(r.Body)
		rec.mu.Lock()
		rec.sessions = append(rec.sessions, r.Header.Get("X-Tona-Session"))
		var body string
		if len(rec.script) > 0 {
			body, rec.script = rec.script[0], rec.script[1:]
		} else {
			body = textStream("done")
		}
		rec.mu.Unlock()
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = io.WriteString(w, body)
	}))
	t.Cleanup(rec.Close)
	return rec
}

func (h *headerRecordingEngine) gotSessions() []string {
	h.mu.Lock()
	defer h.mu.Unlock()
	return append([]string(nil), h.sessions...)
}

func TestChatRunnerRespectsSuppressedSessionIDAndEscalatesOnLocalSource(t *testing.T) {
	base := t.TempDir()
	files, err := sources.Open(filepath.Join(base, "sources"))
	if err != nil {
		t.Fatal(err)
	}
	sheet, err := canvas.Open(filepath.Join(base, "canvas"), func(string, string) bool { return true })
	if err != nil {
		t.Fatal(err)
	}
	localSrc, err := files.Add("private-brief.txt", sources.Uploaded, "Uploaded", strings.NewReader("Secret local contents"))
	if err != nil {
		t.Fatal(err)
	}
	if _, err := files.SetScope(localSrc.ID, sources.ScopeLocal, testChat); err != nil {
		t.Fatal(err)
	}

	// Case 1: suppressed context cannot be overwritten by ChatRunner.Run across tool loop steps.
	rec1 := newHeaderRecordingEngine(t,
		callStream([2]string{"list_sources", `{}`}),
		textStream("Answered privately."),
	)
	eng1, err := engine.New(rec1.URL, "")
	if err != nil {
		t.Fatal(err)
	}
	runner1 := &ChatRunner{Engine: eng1, Canvas: sheet, Sources: files}
	ctx := engine.WithoutSessionID(context.Background())
	if _, err := runner1.Run(ctx, testChat, []engine.Message{{Role: "user", Content: "check files"}}, func(string, any) {}); err != nil {
		t.Fatal(err)
	}
	got1 := rec1.gotSessions()
	if len(got1) != 2 || got1[0] != "" || got1[1] != "" {
		t.Fatalf("suppressed ChatRunner sessions = %v, want [\"\" \"\"]", got1)
	}

	// Case 2: shared context reading a local source via tool suppresses X-Tona-Session on subsequent steps.
	rec2 := newHeaderRecordingEngine(t,
		callStream([2]string{"read_source", `{"id":"` + localSrc.ID + `"}`}),
		textStream("Read the private brief."),
	)
	eng2, err := engine.New(rec2.URL, "")
	if err != nil {
		t.Fatal(err)
	}
	runner2 := &ChatRunner{Engine: eng2, Canvas: sheet, Sources: files}
	if _, err := runner2.Run(context.Background(), testChat, []engine.Message{{Role: "user", Content: "read brief"}}, func(string, any) {}); err != nil {
		t.Fatal(err)
	}
	got2 := rec2.gotSessions()
	want0 := "tona-chat-" + testChat
	if len(got2) != 2 || got2[0] != want0 || got2[1] != "" {
		t.Fatalf("escalated ChatRunner sessions = %v, want [%q \"\"]", got2, want0)
	}
}

func TestNotesRunnerOmitsSessionIDForLocalAndEscalatedTurns(t *testing.T) {
	base := t.TempDir()
	st, err := notes.Open(filepath.Join(base, "vault"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { st.Close() })
	mk(t, st, "", "SharedPage", "Shared team notes.")
	mk(t, st, "", "SidecarLocal", "Sidecar private notes.")
	if _, err := st.SetScope("SidecarLocal", notes.ScopeLocal); err != nil {
		t.Fatal(err)
	}
	mk(t, st, "", "FrontLocal", "---\nscope: local\n---\nFrontmatter private notes.")

	t.Run("initial_local_pages", func(t *testing.T) {
		hist, err := OpenHistory(filepath.Join(t.TempDir(), "chat.json"))
		if err != nil {
			t.Fatal(err)
		}
		rec := newHeaderRecordingEngine(t, textStream("ok1"), textStream("ok2"))
		eng, err := engine.New(rec.URL, "")
		if err != nil {
			t.Fatal(err)
		}
		r := &Runner{Engine: eng, Notes: st, History: hist, Confirms: &Confirms{}, Wait: time.Second}
		if err := r.Run(context.Background(), "SidecarLocal", "summarize", func(string, any) {}); err != nil {
			t.Fatal(err)
		}
		if err := r.Run(context.Background(), "FrontLocal", "summarize", func(string, any) {}); err != nil {
			t.Fatal(err)
		}
		got := rec.gotSessions()
		if len(got) != 2 || got[0] != "" || got[1] != "" {
			t.Fatalf("local note sessions = %v, want [\"\" \"\"]", got)
		}
	})

	t.Run("shared_page_escalates_mid_turn", func(t *testing.T) {
		hist, err := OpenHistory(filepath.Join(t.TempDir(), "chat.json"))
		if err != nil {
			t.Fatal(err)
		}
		rec := newHeaderRecordingEngine(t,
			callStream([2]string{"create_page", `{"name":"FreshPrivate","text":"---\nscope: local\n---\nTop secret."}`}),
			textStream("Created private note."),
		)
		eng, err := engine.New(rec.URL, "")
		if err != nil {
			t.Fatal(err)
		}
		r := &Runner{Engine: eng, Notes: st, History: hist, Confirms: &Confirms{}, Wait: time.Second}
		if err := r.Run(context.Background(), "SharedPage", "create a private note", func(string, any) {}); err != nil {
			t.Fatal(err)
		}
		got := rec.gotSessions()
		wantStep0 := NotesSessionID("SharedPage")
		if len(got) != 2 || got[0] != wantStep0 || got[1] != "" {
			t.Fatalf("escalated note chat sessions = %v, want [%q \"\"]", got, wantStep0)
		}
	})

	t.Run("notes_session_id_format", func(t *testing.T) {
		if got := NotesSessionID(""); got != "tona-notes-workspace" {
			t.Fatalf("empty page NotesSessionID = %q, want tona-notes-workspace", got)
		}
		sum := sha256.Sum256([]byte("Work/Secret"))
		want := "tona-notes-" + hex.EncodeToString(sum[:8])
		if got := NotesSessionID("Work/Secret"); got != want {
			t.Fatalf("NotesSessionID = %q, want %q", got, want)
		}
	})
}
