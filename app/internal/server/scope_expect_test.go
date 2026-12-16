// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"encoding/json"
	"net/http"
	"strings"
	"testing"
	"time"

	"github.com/tobias-nawa/tona/app/internal/chats"
)

func patchScope(t *testing.T, f *fixture, chatID string, idx int, body string) int {
	t.Helper()
	path := "/api/chats/" + chatID + "/messages/" + string(rune('0'+idx)) + "/scope"
	res := f.do(t, f.api(http.MethodPatch, path, body))
	if res.Code == http.StatusConflict && !strings.Contains(res.Body.String(), "message_changed") {
		t.Fatalf("409 without message_changed: %s", res.Body)
	}
	return res.Code
}

func expectBody(m chats.Message, scope string) string {
	b, _ := json.Marshal(map[string]any{
		"scope":  scope,
		"expect": map[string]string{"role": m.Role, "time": m.Time.Format(time.RFC3339Nano)},
	})
	return string(b)
}

// The WebUI computes indexes from a message count. A turn appended by a paired device in the meantime moves the
// assistant message; the stale index must not mark the paired device's message instead.
func TestMessageScopeExpectStaleIndexAfterPairedAppend(t *testing.T) {
	f := newFixture(t, "http://127.0.0.1:"+closedPort(t), "")
	c := createChat(t, f)
	base := time.Now().UTC()
	user := chats.Message{Role: "user", Content: "mine", Time: base}
	asst := chats.Message{Role: "assistant", Content: "answer", Time: base.Add(time.Second)}
	if _, err := f.store.Append(c.ID, user); err != nil {
		t.Fatal(err)
	}
	paired := chats.Message{Role: "user", Content: "from phone", Time: base.Add(500 * time.Millisecond)}
	if _, err := f.store.Append(c.ID, paired, asst); err != nil {
		t.Fatal(err)
	}
	// The browser believes the assistant message sits at index 1.
	if code := patchScope(t, f, c.ID, 1, expectBody(asst, "local")); code != http.StatusConflict {
		t.Fatalf("stale index: %d, want 409", code)
	}
	got, _ := f.store.Get(c.ID)
	if got.Messages[1].IsLocal() || got.Messages[2].IsLocal() {
		t.Fatalf("a mismatched PATCH changed a message: %+v", got.Messages)
	}
	if code := patchScope(t, f, c.ID, 2, expectBody(asst, "local")); code != http.StatusOK {
		t.Fatalf("matching expect: %d, want 200", code)
	}
	got, _ = f.store.Get(c.ID)
	if !got.Messages[2].IsLocal() || got.Messages[1].IsLocal() {
		t.Fatalf("wrong message marked local: %+v", got.Messages)
	}
}

func TestMessageScopeExpectAfterCompaction(t *testing.T) {
	f := newFixture(t, "http://127.0.0.1:"+closedPort(t), "")
	c := createChat(t, f)
	base := time.Now().UTC()
	a := chats.Message{Role: "user", Content: "q1", Time: base}
	b := chats.Message{Role: "assistant", Content: "a1", Time: base.Add(time.Second)}
	if _, err := f.store.Append(c.ID, a, b); err != nil {
		t.Fatal(err)
	}
	if _, err := f.store.InsertCompact(c.ID, 1, "summary", 1); err != nil {
		t.Fatal(err)
	}
	if code := patchScope(t, f, c.ID, 1, expectBody(b, "local")); code != http.StatusConflict {
		t.Fatalf("compaction shift: %d, want 409", code)
	}
	if code := patchScope(t, f, c.ID, 1, `{"scope":"local"}`); code != http.StatusOK {
		t.Fatalf("legacy call without expect: %d, want 200", code)
	}
}

func TestMessageScopeExpectAttachmentAndInvalid(t *testing.T) {
	f := newFixture(t, "http://127.0.0.1:"+closedPort(t), "")
	c := createChat(t, f)
	m := chats.Message{Role: "user", Content: "x", Time: time.Now().UTC(), Attachments: []chats.Attachment{{Name: "a.txt", Kind: "text", Mime: "text/plain"}}}
	if _, err := f.store.Append(c.ID, m); err != nil {
		t.Fatal(err)
	}
	wrong := m
	wrong.Time = m.Time.Add(time.Millisecond)
	body := strings.Replace(expectBody(wrong, "local"), "{", `{"attachment_index":0,`, 1)
	if code := patchScope(t, f, c.ID, 0, body); code != http.StatusConflict {
		t.Fatalf("attachment mismatch: %d", code)
	}
	body = strings.Replace(expectBody(m, "local"), "{", `{"attachment_index":0,`, 1)
	if code := patchScope(t, f, c.ID, 0, body); code != http.StatusOK {
		t.Fatalf("attachment match: %d", code)
	}
	if code := patchScope(t, f, c.ID, 0, `{"scope":"local","expect":{"role":"user","time":"nope"}}`); code != http.StatusBadRequest {
		t.Fatalf("bad time: %d", code)
	}
}

// The browser pins its scope toggles to what start and done report, so both must carry the stored index and time.
func TestStreamEventsCarryStoredIndexAndTime(t *testing.T) {
	fe := newFakeEngine(t, answerSSE)
	f := newFixture(t, fe.URL, "k")
	c := createChat(t, f)
	for turn := 0; turn < 2; turn++ {
		res := f.do(t, f.api(http.MethodPost, "/api/chats/"+c.ID+"/messages", `{"content":"hi"}`))
		var start struct {
			UserIndex int       `json:"user_index"`
			UserTime  time.Time `json:"user_time"`
		}
		var done struct {
			Index int       `json:"index"`
			Time  time.Time `json:"time"`
		}
		for _, block := range strings.Split(res.Body.String(), "\n\n") {
			if p, ok := strings.CutPrefix(block, "event: start\ndata: "); ok {
				_ = json.Unmarshal([]byte(p), &start)
			}
			if p, ok := strings.CutPrefix(block, "event: done\ndata: "); ok {
				_ = json.Unmarshal([]byte(p), &done)
			}
		}
		got, _ := f.store.Get(c.ID)
		if start.UserIndex != turn*2 || done.Index != turn*2+1 {
			t.Fatalf("turn %d: user_index %d index %d", turn, start.UserIndex, done.Index)
		}
		if !got.Messages[start.UserIndex].Time.Equal(start.UserTime) || !got.Messages[done.Index].Time.Equal(done.Time) {
			t.Fatalf("turn %d: reported times differ from stored", turn)
		}
	}
}
