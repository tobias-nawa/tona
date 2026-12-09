// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"sync"
	"testing"
	"time"

	"github.com/tobias-nawa/tona/app/internal/canvas"
	"github.com/tobias-nawa/tona/app/internal/notify"
)

type stubClockNotifier struct {
	mu   sync.Mutex
	sent []notify.Notification
}

func (s *stubClockNotifier) Send(_ context.Context, n notify.Notification) (string, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.sent = append(s.sent, n)
	return fmt.Sprintf("id-%d", len(s.sent)), nil
}

func (s *stubClockNotifier) Available() bool  { return true }
func (s *stubClockNotifier) Platform() string { return "stub" }
func (s *stubClockNotifier) Close() error     { return nil }

func (s *stubClockNotifier) list() []notify.Notification {
	s.mu.Lock()
	defer s.mu.Unlock()
	out := make([]notify.Notification, len(s.sent))
	copy(out, s.sent)
	return out
}

func newClockFixture(t *testing.T, notifier notify.Notifier) *fixture {
	t.Helper()
	f := newFixture(t, "http://127.0.0.1:1", "")
	f.cfg.Notifier = notifier
	f.h = New(f.cfg)
	f.login(t)
	return f
}

func TestCanvasClockFireEndpointStrictlyOnce(t *testing.T) {
	notifier := &stubClockNotifier{}
	f := newClockFixture(t, notifier)
	chat := newChat(t, f)
	base := "/api/chats/" + chat + "/canvas"

	targetMs := time.Now().Add(-500 * time.Millisecond).UnixMilli()
	body := fmt.Sprintf(`{"type":"clock","title":"Pasta timer","content":{"clock":{"mode":"timer","duration_sec":300,"message":"Pasta ready","running":true,"started_at":%d,"target_at":%d}}}`,
		targetMs-300_000, targetMs)
	created := noteCall(t, f, "POST", base, body, http.StatusCreated)
	id := created["id"].(string)

	// First fire triggers native notification and marks Fired=true.
	first := noteCall(t, f, "POST", base+"/"+id+"/clock/fire", `{}`, http.StatusOK)
	if first["fired"] != true || first["notified"] != true {
		t.Fatalf("first fire response: %+v", first)
	}
	sent := notifier.list()
	if len(sent) != 1 || sent[0].Title != "Pasta timer" || sent[0].Body != "Pasta ready" {
		t.Fatalf("unexpected notifications: %+v", sent)
	}

	// Second fire is idempotent and sends zero additional notifications.
	second := noteCall(t, f, "POST", base+"/"+id+"/clock/fire", `{}`, http.StatusOK)
	if second["fired"] != false || second["notified"] != false {
		t.Fatalf("second fire response: %+v", second)
	}
	if len(notifier.list()) != 1 {
		t.Fatalf("duplicate notification sent: %+v", notifier.list())
	}

	// Auth and origin guards apply to /clock/fire.
	unauth := f.api("POST", base+"/"+id+"/clock/fire", `{}`)
	unauth.Header.Del("Cookie")
	if res := f.do(t, unauth); res.Code != http.StatusUnauthorized {
		t.Errorf("unauthenticated /clock/fire: %d", res.Code)
	}
	cross := f.api("POST", base+"/"+id+"/clock/fire", `{}`)
	cross.Header.Set("Origin", "https://evil.example")
	if res := f.do(t, cross); res.Code != http.StatusForbidden {
		t.Errorf("cross-origin /clock/fire: %d", res.Code)
	}
}

func TestServerClockWatcherFiresInBackground(t *testing.T) {
	notifier := &stubClockNotifier{}
	f := newClockFixture(t, notifier)
	chat := newChat(t, f)
	now := time.Now()
	dueMs := now.Add(-1 * time.Second).UnixMilli()
	b, err := f.cfg.Canvas.Add(chat, canvas.You, canvas.Clock, "Doctor call", canvas.Content{Clock: &canvas.ClockState{
		Mode: canvas.ClockAlarm, AlarmTime: "16:30", Message: "Call with Ms. Huber",
		Running: true, StartedAt: dueMs - 60_000, TargetAt: dueMs,
	}}, "")
	if err != nil {
		t.Fatal(err)
	}

	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan struct{})
	go func() { WatchClocks(ctx, f.cfg.Canvas, notifier, 20*time.Millisecond); close(done) }()
	defer func() { cancel(); <-done }()

	deadline := time.Now().Add(2 * time.Second)
	for len(notifier.list()) == 0 && time.Now().Before(deadline) {
		time.Sleep(15 * time.Millisecond)
	}
	sent := notifier.list()
	if len(sent) != 1 || sent[0].Title != "Doctor call" || sent[0].Body != "Call with Ms. Huber" {
		t.Fatalf("watcher notifications: %+v", sent)
	}

	// Subsequent browser fire call sees Fired=true and sends no duplicate.
	res := noteCall(t, f, "POST", "/api/chats/"+chat+"/canvas/"+b.ID+"/clock/fire", `{}`, http.StatusOK)
	if res["fired"] != false {
		t.Fatalf("expected fired=false after watcher, got %+v", res)
	}
	raw, _ := json.Marshal(res["widget"])
	var wgt canvas.Widget
	if err := json.Unmarshal(raw, &wgt); err != nil || !wgt.Content.Clock.Fired || wgt.Content.Clock.Running {
		t.Fatalf("unexpected widget after watcher: %+v (%v)", wgt.Content.Clock, err)
	}
	if len(notifier.list()) != 1 {
		t.Fatalf("expected 1 total notification, got %d", len(notifier.list()))
	}
}

func TestClockNotificationDefaults(t *testing.T) {
	timerNotif := ClockNotification(canvas.Widget{
		ID:      "aaaabbbbccccdddd",
		Type:    canvas.Clock,
		Content: canvas.Content{Clock: &canvas.ClockState{Mode: canvas.ClockTimer, DurationSec: 60}},
	})
	if timerNotif.Title != "Timer finished" || timerNotif.Body != "Countdown complete" {
		t.Errorf("timer default notif: %+v", timerNotif)
	}
	alarmNotif := ClockNotification(canvas.Widget{
		ID:      "1111222233334444",
		Type:    canvas.Clock,
		Content: canvas.Content{Clock: &canvas.ClockState{Mode: canvas.ClockAlarm, AlarmTime: "07:00"}},
	})
	if alarmNotif.Title != "Alarm" || alarmNotif.Body != "Alarm at 07:00" {
		t.Errorf("alarm default notif: %+v", alarmNotif)
	}
}
