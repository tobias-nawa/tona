// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package agentd

import (
	"bytes"
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/tobias-nawa/tona/app/internal/notify"
	"github.com/tobias-nawa/tona/app/internal/schedule"
)

type stubNotifier struct {
	mu   sync.Mutex
	sent []notify.Notification
}

func (s *stubNotifier) Send(_ context.Context, n notify.Notification) (string, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.sent = append(s.sent, n)
	return "n-1", nil
}

func (s *stubNotifier) Available() bool  { return true }
func (s *stubNotifier) Platform() string { return "stub" }
func (s *stubNotifier) Close() error     { return nil }

func (s *stubNotifier) count() int {
	s.mu.Lock()
	defer s.mu.Unlock()
	return len(s.sent)
}

func (s *stubNotifier) last() notify.Notification {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.sent[len(s.sent)-1]
}

func newTestDaemon(t *testing.T, baseNow time.Time) (*Daemon, *schedule.Store, *stubNotifier, *time.Time) {
	t.Helper()
	dir := t.TempDir()
	store, err := schedule.Open(filepath.Join(dir, "scheduled.db"))
	if err != nil {
		t.Fatalf("open schedule: %v", err)
	}
	t.Cleanup(func() { _ = store.Close() })
	pol, err := notify.OpenPolicy(filepath.Join(dir, "notify-policy.json"))
	if err != nil {
		t.Fatalf("open policy: %v", err)
	}
	notif := &stubNotifier{}
	cur := baseNow
	d, err := New(Config{
		Port:            "8668",
		Token:           strings.Repeat("a", 64),
		DataDir:         dir,
		UpdateStatePath: filepath.Join(dir, "update-state.json"),
		Store:           store,
		Policy:          pol,
		Notifier:        notif,
		TickInterval:    15 * time.Second,
	})
	if err != nil {
		t.Fatalf("New daemon: %v", err)
	}
	d.now = func() time.Time { return cur }
	d.lastWall = cur.UTC().Round(0)
	d.lastMono = cur
	return d, store, notif, &cur
}

func TestDaemonSleepWakeCatchUpSkipAndCoalescing(t *testing.T) {
	base := time.Date(2026, 12, 8, 10, 0, 0, 0, time.UTC)
	d, store, notif, cur := newTestDaemon(t, base)

	_, err := store.Create(schedule.CreateInput{
		Title:        "Pay electric bill",
		Kind:         schedule.KindDocument,
		Creator:      schedule.CreatorDocument,
		DueAt:        base.Add(30 * time.Minute),
		MissedPolicy: schedule.MissedCatchUp,
	})
	if err != nil {
		t.Fatalf("create doc deadline: %v", err)
	}
	_, err = store.Create(schedule.CreateInput{
		Title:        "Call Alice",
		Kind:         schedule.KindReminder,
		DueAt:        base.Add(45 * time.Minute),
		MissedPolicy: schedule.MissedCatchUp,
	})
	if err != nil {
		t.Fatalf("create reminder: %v", err)
	}
	skipJob, err := store.Create(schedule.CreateInput{
		Title:        "Morning ticker",
		Kind:         schedule.KindReminder,
		RRule:        "FREQ=DAILY",
		DueAt:        base.Add(20 * time.Minute),
		MissedPolicy: schedule.MissedSkip,
	})
	if err != nil {
		t.Fatalf("create skip job: %v", err)
	}

	// Simulate 2-hour sleep jump
	*cur = base.Add(2 * time.Hour)
	d.Tick(context.Background())

	if h := d.Health(); h.WakeEvents != 1 {
		t.Fatalf("expected 1 wake event, got %d", h.WakeEvents)
	}
	if notif.count() != 1 {
		t.Fatalf("expected 1 coalesced notification, got %d", notif.count())
	}
	got := notif.last()
	if got.Title != "2 items due" || !strings.Contains(got.Body, "(+1 more)") {
		t.Fatalf("unexpected coalesced notification: %+v", got)
	}
	// MissedSkip job was marked skipped and advanced to next day
	updatedSkip, err := store.Get(skipJob.ID)
	if err != nil || updatedSkip.LastRunStatus != "skipped" || !updatedSkip.DueAt.After(*cur) {
		t.Fatalf("expected MissedSkip job skipped and advanced, got %+v err=%v", updatedSkip, err)
	}
	// Second tick does not re-spam already notified due items
	*cur = cur.Add(15 * time.Second)
	d.Tick(context.Background())
	if notif.count() != 1 {
		t.Fatalf("duplicate notification fired on idle tick: count=%d", notif.count())
	}
}

func TestDaemonQuietHoursAndPauseDeferNotifications(t *testing.T) {
	base := time.Date(2026, 12, 8, 23, 0, 0, 0, time.Local)
	d, store, notif, cur := newTestDaemon(t, base)
	if err := d.cfg.Policy.SetQuietHours(notify.QuietHours{Enabled: true, Start: "22:00", End: "07:00"}); err != nil {
		t.Fatalf("SetQuietHours: %v", err)
	}
	_, err := store.Create(schedule.CreateInput{Title: "Late note", DueAt: base.Add(-time.Minute)})
	if err != nil {
		t.Fatalf("create: %v", err)
	}

	d.CatchUp(context.Background())
	if notif.count() != 0 {
		t.Fatal("notification must be suppressed during quiet hours")
	}

	// Once morning arrives (07:05 local), deferred item notifies cleanly
	*cur = time.Date(2026, 12, 9, 7, 5, 0, 0, time.Local)
	d.Tick(context.Background())
	if notif.count() != 1 {
		t.Fatalf("expected notification after quiet hours ended, got %d", notif.count())
	}
}

func TestDaemonAgentJobStartsEngineAndNotifies(t *testing.T) {
	base := time.Date(2026, 12, 8, 10, 0, 0, 0, time.UTC)
	d, store, notif, cur := newTestDaemon(t, base)

	startedEngine := false
	ranJob := false
	d.cfg.EnsureEngine = func(context.Context) error {
		startedEngine = true
		return nil
	}
	d.cfg.JobRunner = func(_ context.Context, j schedule.Job) (schedule.Job, schedule.RunRecord, error) {
		ranJob = true
		return store.RecordRunHistory(j.ID, schedule.RunResult{
			StartedAt: *cur,
			At:        *cur,
			Status:    "ok",
			Summary:   "Found 2 invoices due this week.",
		})
	}

	job, err := store.Create(schedule.CreateInput{
		Title:   "Weekly invoice check",
		Kind:    schedule.KindAgent,
		Creator: schedule.CreatorAgent,
		Prompt:  "Check invoices due this week.",
		DueAt:   base.Add(-time.Minute),
	})
	if err != nil {
		t.Fatalf("create agent job: %v", err)
	}

	d.CatchUp(context.Background())
	d.WaitJobs()
	if !startedEngine || !ranJob {
		t.Fatalf("expected EnsureEngine=%v and JobRunner=%v", startedEngine, ranJob)
	}
	if notif.count() != 1 || notif.last().Title != job.Title || !strings.Contains(notif.last().Body, "2 invoices") {
		t.Fatalf("unexpected completion notification: count=%d", notif.count())
	}

	// Interactive Done & Later actions via HandleNotificationAction
	rem, _ := store.Create(schedule.CreateInput{Title: "Interactive", DueAt: base.Add(-time.Minute)})
	d.HandleNotificationAction(notify.ActionEvent{ItemIDs: []string{rem.ID}, Action: notify.ActionLater})
	afterLater, _ := store.Get(rem.ID)
	if !afterLater.SnoozedUntil.After(*cur) {
		t.Fatalf("expected Later to snooze reminder: %+v", afterLater)
	}
	d.HandleNotificationAction(notify.ActionEvent{ItemIDs: []string{rem.ID}, Action: notify.ActionDone})
	afterDone, _ := store.Get(rem.ID)
	if !afterDone.Done {
		t.Fatalf("expected Done to mark reminder done: %+v", afterDone)
	}
}

func TestDaemonHTTPGuards(t *testing.T) {
	base := time.Date(2026, 12, 8, 12, 0, 0, 0, time.UTC)
	d, _, _, _ := newTestDaemon(t, base)
	h := d.Handler()
	tok := d.cfg.Token

	// 1. Bad host rejected (DNS rebinding protection)
	req := httptest.NewRequest(http.MethodGet, "http://evil.example:8668/agent/v1/health", nil)
	req.Host = "evil.example:8668"
	req.Header.Set("Authorization", "Bearer "+tok)
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, req)
	if rec.Code != http.StatusForbidden {
		t.Fatalf("expected 403 for bad host, got %d", rec.Code)
	}

	// 2. Foreign Origin rejected
	req = httptest.NewRequest(http.MethodGet, "http://127.0.0.1:8668/agent/v1/health", nil)
	req.Host = "127.0.0.1:8668"
	req.Header.Set("Origin", "https://attacker.invalid")
	req.Header.Set("Authorization", "Bearer "+tok)
	rec = httptest.NewRecorder()
	h.ServeHTTP(rec, req)
	if rec.Code != http.StatusForbidden {
		t.Fatalf("expected 403 for foreign origin, got %d", rec.Code)
	}

	// 3. Missing token rejected
	req = httptest.NewRequest(http.MethodGet, "http://127.0.0.1:8668/agent/v1/health", nil)
	req.Host = "127.0.0.1:8668"
	rec = httptest.NewRecorder()
	h.ServeHTTP(rec, req)
	if rec.Code != http.StatusUnauthorized {
		t.Fatalf("expected 401 without token, got %d", rec.Code)
	}
}

func TestDaemonClientAndJobCRUD(t *testing.T) {
	base := time.Date(2026, 12, 8, 12, 0, 0, 0, time.UTC)
	d, _, _, _ := newTestDaemon(t, base)
	h := d.Handler()
	tok := d.cfg.Token

	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		r.Host = "127.0.0.1:8668"
		h.ServeHTTP(w, r)
	}))
	defer ts.Close()

	cli := NewClientDirect(ts.URL, tok)
	health, err := cli.Health(context.Background())
	if err != nil || !health.OK || health.RSSBytes == 0 {
		t.Fatalf("Client.Health failed: health=%+v err=%v", health, err)
	}
	mins := 60
	qh := notify.QuietHours{Enabled: true, Start: "22:30", End: "06:30"}
	if err := cli.UpdateNotifications(context.Background(), NotificationUpdate{Minutes: &mins, QuietHours: &qh}); err != nil {
		t.Fatalf("UpdateNotifications: %v", err)
	}
	health, _ = cli.Health(context.Background())
	if !health.Suppressed || health.SuppressedReason != "paused" || !health.QuietHours.Enabled {
		t.Fatalf("expected paused + quiet hours after update, got %+v", health)
	}

	// Create, action, and delete a job via API
	createBody := bytes.NewBufferString(`{"title":"Ship v1","due_at":"2026-12-09T09:00:00Z"}`)
	cReq := httptest.NewRequest(http.MethodPost, "http://127.0.0.1:8668/agent/v1/jobs", createBody)
	cReq.Host = "127.0.0.1:8668"
	cReq.Header.Set("Authorization", "Bearer "+tok)
	cReq.Header.Set("Content-Type", "application/json")
	cRec := httptest.NewRecorder()
	h.ServeHTTP(cRec, cReq)
	if cRec.Code != http.StatusCreated {
		t.Fatalf("create job failed: %d %s", cRec.Code, cRec.Body.String())
	}
	var created schedule.Job
	_ = json.Unmarshal(cRec.Body.Bytes(), &created)

	actReq := httptest.NewRequest(http.MethodPost, "http://127.0.0.1:8668/agent/v1/jobs/"+created.ID+"/action",
		bytes.NewBufferString(`{"action":"later","minutes":30}`))
	actReq.Host = "127.0.0.1:8668"
	actReq.Header.Set("Authorization", "Bearer "+tok)
	actReq.Header.Set("Content-Type", "application/json")
	actRec := httptest.NewRecorder()
	h.ServeHTTP(actRec, actReq)
	if actRec.Code != http.StatusOK {
		t.Fatalf("action later failed: %d %s", actRec.Code, actRec.Body.String())
	}

	delReq := httptest.NewRequest(http.MethodDelete, "http://127.0.0.1:8668/agent/v1/jobs/"+created.ID, nil)
	delReq.Host = "127.0.0.1:8668"
	delReq.Header.Set("Authorization", "Bearer "+tok)
	delRec := httptest.NewRecorder()
	h.ServeHTTP(delRec, delReq)
	if delRec.Code != http.StatusNoContent {
		t.Fatalf("delete failed: %d", delRec.Code)
	}
}

func writeUpdateState(t *testing.T, path, body string) {
	t.Helper()
	if err := os.WriteFile(path, []byte(body), 0o600); err != nil {
		t.Fatalf("write update state: %v", err)
	}
}

func TestDaemonUpdateNoticePolicyAndSuppression(t *testing.T) {
	base := time.Date(2026, 12, 8, 23, 0, 0, 0, time.Local)
	d, _, notif, cur := newTestDaemon(t, base)
	statePath := d.cfg.UpdateStatePath

	// Silent when state.json is missing or checks are disabled
	d.Tick(context.Background())
	writeUpdateState(t, statePath, `{"seq":5,"checks":false,"available_version":"0.6.0"}`)
	*cur = cur.Add(15 * time.Second)
	d.Tick(context.Background())
	if notif.count() != 0 {
		t.Fatalf("expected no notification when missing or disabled, got %d", notif.count())
	}

	// Suppressed during quiet hours
	if err := d.cfg.Policy.SetQuietHours(notify.QuietHours{Enabled: true, Start: "22:00", End: "07:00"}); err != nil {
		t.Fatalf("SetQuietHours: %v", err)
	}
	writeUpdateState(t, statePath, `{"seq":5,"checks":true,"available_version":"0.6.0","available_checked_at":1765214400}`)
	*cur = cur.Add(15 * time.Second)
	d.Tick(context.Background())
	if notif.count() != 0 {
		t.Fatalf("expected update notification suppressed during quiet hours, got %d", notif.count())
	}

	// Suppressed while paused, then fires once resumed outside quiet hours
	*cur = time.Date(2026, 12, 9, 7, 5, 0, 0, time.Local)
	if err := d.cfg.Policy.PauseFor(48 * time.Hour); err != nil {
		t.Fatalf("PauseFor: %v", err)
	}
	d.Tick(context.Background())
	if notif.count() != 0 {
		t.Fatalf("expected update notification suppressed while paused, got %d", notif.count())
	}
	if err := d.cfg.Policy.Resume(); err != nil {
		t.Fatalf("Resume: %v", err)
	}
	*cur = cur.Add(15 * time.Second)
	d.Tick(context.Background())
	if notif.count() != 1 {
		t.Fatalf("expected 1 update notification after resume, got %d", notif.count())
	}
	got := notif.last()
	if got.Title != "Tona update available" ||
		got.Body != "Version v0.6.0 is ready. Run 'tona update' in your terminal." {
		t.Fatalf("unexpected update notification: %+v", got)
	}
}

func TestDaemonUpdateNoticeOneShotAcrossRestarts(t *testing.T) {
	base := time.Date(2026, 12, 9, 10, 0, 0, 0, time.Local)
	d, store, notif, cur := newTestDaemon(t, base)
	statePath := d.cfg.UpdateStatePath

	writeUpdateState(t, statePath, `{"seq":5,"checks":true,"available_version":"0.6.0","available_checked_at":1765214400}`)
	d.Tick(context.Background())
	*cur = cur.Add(15 * time.Second)
	d.Tick(context.Background())
	d.CatchUp(context.Background())
	if notif.count() != 1 {
		t.Fatalf("expected exactly 1 notification for 0.6.0, got %d", notif.count())
	}

	// Restarting the daemon preserves last_notified_version in DataDir
	d2, err := New(Config{
		Port:            "8668",
		Token:           d.cfg.Token,
		DataDir:         d.cfg.DataDir,
		UpdateStatePath: statePath,
		Store:           store,
		Policy:          d.cfg.Policy,
		Notifier:        notif,
		TickInterval:    15 * time.Second,
	})
	if err != nil {
		t.Fatalf("New restarted daemon: %v", err)
	}
	d2.now = func() time.Time { return *cur }
	d2.lastWall = cur.UTC().Round(0)
	d2.lastMono = *cur
	d2.CatchUp(context.Background())
	if notif.count() != 1 {
		t.Fatalf("restarted daemon re-notified already seen version: count=%d", notif.count())
	}

	// Newer version notifies once; version matching current symlink stays silent
	writeUpdateState(t, statePath, `{"seq":6,"checks":true,"available_version":"0.7.0","available_checked_at":1765300800}`)
	*cur = cur.Add(15 * time.Second)
	d2.Tick(context.Background())
	if notif.count() != 2 || !strings.Contains(notif.last().Body, "v0.7.0") {
		t.Fatalf("expected notification for 0.7.0, count=%d last=%+v", notif.count(), notif.last())
	}
	if err := os.Symlink("versions/0.8.0", filepath.Join(filepath.Dir(statePath), "current")); err != nil {
		t.Fatalf("symlink current: %v", err)
	}
	writeUpdateState(t, statePath, `{"seq":7,"checks":true,"available_version":"0.8.0"}`)
	*cur = cur.Add(15 * time.Second)
	d2.Tick(context.Background())
	if notif.count() != 2 {
		t.Fatalf("expected no notification when available_version matches current, got %d", notif.count())
	}
}

func TestDaemonSlowAgentJobDoesNotBlockReminderTicks(t *testing.T) {
	base := time.Date(2026, 12, 9, 10, 0, 0, 0, time.UTC)
	d, store, notif, cur := newTestDaemon(t, base)

	jobStarted := make(chan struct{})
	releaseJob := make(chan struct{})
	d.cfg.EnsureEngine = func(context.Context) error { return nil }
	d.cfg.JobRunner = func(_ context.Context, j schedule.Job) (schedule.Job, schedule.RunRecord, error) {
		close(jobStarted)
		<-releaseJob
		return store.RecordRunHistory(j.ID, schedule.RunResult{
			StartedAt: base, At: base, Status: "ok", Summary: "Done after delay.",
		})
	}
	if _, err := store.Create(schedule.CreateInput{
		Title: "Slow agent job", Kind: schedule.KindAgent, Creator: schedule.CreatorAgent,
		DueAt: base.Add(-time.Minute),
	}); err != nil {
		t.Fatal(err)
	}

	// First tick dispatches slow agent job asynchronously and returns immediately.
	start := time.Now()
	d.Tick(context.Background())
	if time.Since(start) > time.Second {
		t.Fatalf("Tick blocked on slow agent job: %v", time.Since(start))
	}
	<-jobStarted

	// While the agent job is still blocked, a new reminder tick delivers promptly.
	if _, err := store.Create(schedule.CreateInput{
		Title: "Urgent reminder", Kind: schedule.KindReminder, DueAt: base,
	}); err != nil {
		t.Fatal(err)
	}
	*cur = base.Add(15 * time.Second)
	d.Tick(context.Background())
	if notif.count() != 1 || notif.last().Title != "Urgent reminder" {
		t.Fatalf("reminder tick did not deliver while agent job ran: count=%d", notif.count())
	}

	close(releaseJob)
	d.WaitJobs()
	if notif.count() != 2 {
		t.Fatalf("expected completion notification after worker finished, got %d", notif.count())
	}
}
