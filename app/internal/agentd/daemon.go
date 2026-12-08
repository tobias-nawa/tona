// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Package agentd implements the tiny always-on tona-agent daemon (#289):
// SQLite schedule clock with sleep/wake detection, missed-run catch-up/skip,
// coalesced OS notifications (#288), on-demand engine startup for due agent jobs,
// and an owner-only local HTTP API.
package agentd

import (
	"context"
	"errors"
	"fmt"
	"log"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"sync"
	"time"

	"github.com/tobias-nawa/tona/app/internal/documents"
	"github.com/tobias-nawa/tona/app/internal/engine"
	"github.com/tobias-nawa/tona/app/internal/enginectl"
	"github.com/tobias-nawa/tona/app/internal/notes"
	"github.com/tobias-nawa/tona/app/internal/notify"
	"github.com/tobias-nawa/tona/app/internal/schedule"
)

const (
	// DefaultPort of tona-agent: next to tona-app (8667) and engine (8662), clear of client test ports (8673-8676).
	DefaultPort               = "8668"
	defaultTickInterval       = 15 * time.Second
	defaultSleepJumpThreshold = 45 * time.Second
	defaultEngineStartWait    = 90 * time.Second
)

// JobRunner executes a due scheduled agent job. Defaults to running schedule.Executor against the engine.
type JobRunner func(ctx context.Context, job schedule.Job) (schedule.Job, schedule.RunRecord, error)

// EngineStarter ensures the Tona engine is reachable before an agent job runs.
type EngineStarter func(ctx context.Context) error

// Config configures a Daemon instance.
type Config struct {
	Port               string
	Token              string
	DataDir            string
	AppURL             string
	Store              *schedule.Store
	Policy             *notify.Policy
	Notifier           notify.Notifier
	Tray               notify.Tray
	Engine             *engine.Client
	EngineControl      *enginectl.Controller
	JobRunner          JobRunner
	EnsureEngine       EngineStarter
	OpenURL            func(string) error
	TickInterval       time.Duration
	SleepJumpThreshold time.Duration
}

// HealthSnapshot reports daemon status for GET /agent/v1/health.
type HealthSnapshot struct {
	OK               bool              `json:"ok"`
	PID              int               `json:"pid"`
	RSSBytes         uint64            `json:"rss_bytes"`
	UptimeS          int64             `json:"uptime_s"`
	PausedUntil      string            `json:"paused_until,omitempty"`
	QuietHours       notify.QuietHours `json:"quiet_hours"`
	Suppressed       bool              `json:"suppressed"`
	SuppressedReason string            `json:"suppressed_reason,omitempty"`
	NextDue          string            `json:"next_due,omitempty"`
	ActiveJobs       int               `json:"active_jobs"`
	DueCount         int               `json:"due_count"`
	WakeEvents       int               `json:"wake_events"`
	NotifyAvailable  bool              `json:"notify_available"`
	NotifyPlatform   string            `json:"notify_platform"`
	TrayAvailable    bool              `json:"tray_available"`
	TrayBackend      string            `json:"tray_backend"`
}

// Daemon owns the always-on schedule clock, sleep/wake detection, notification dispatch, and local API.
type Daemon struct {
	cfg     Config
	started time.Time
	now     func() time.Time

	mu          sync.Mutex
	lastWall    time.Time
	lastMono    time.Time
	wakeEvents  int
	notifiedDue map[string]time.Time
	dispatched  map[string]time.Time
}

// New constructs a Daemon from cfg. Caller must provide Store and Policy.
func New(cfg Config) (*Daemon, error) {
	if cfg.Store == nil {
		return nil, errors.New("agentd: schedule store is required")
	}
	if cfg.Policy == nil {
		p, err := notify.OpenPolicy("")
		if err != nil {
			return nil, err
		}
		cfg.Policy = p
	}
	if cfg.Port == "" {
		cfg.Port = DefaultPort
	}
	if cfg.AppURL == "" {
		cfg.AppURL = "http://127.0.0.1:8667"
	}
	if cfg.TickInterval <= 0 {
		cfg.TickInterval = defaultTickInterval
	}
	if cfg.SleepJumpThreshold <= 0 {
		cfg.SleepJumpThreshold = defaultSleepJumpThreshold
	}
	if cfg.Tray == nil {
		cfg.Tray = notify.NoopTray{}
	}
	if cfg.OpenURL == nil {
		cfg.OpenURL = openLoopbackURL
	}
	now := time.Now()
	d := &Daemon{
		cfg:         cfg,
		started:     now.UTC(),
		now:         time.Now,
		lastWall:    now.UTC().Round(0),
		lastMono:    now,
		notifiedDue: map[string]time.Time{},
		dispatched:  map[string]time.Time{},
	}
	if d.cfg.EnsureEngine == nil {
		d.cfg.EnsureEngine = d.defaultEnsureEngine
	}
	if d.cfg.JobRunner == nil {
		d.cfg.JobRunner = d.defaultRunJob
	}
	return d, nil
}

// HandleNotificationAction applies interactive Open, Later, or Done actions from an OS notification.
func (d *Daemon) HandleNotificationAction(ev notify.ActionEvent) {
	now := d.now().UTC()
	switch ev.Action {
	case notify.ActionDone:
		for _, id := range ev.ItemIDs {
			_, _ = d.cfg.Store.MarkDone(id, now)
		}
	case notify.ActionLater:
		until := now.Add(time.Hour)
		for _, id := range ev.ItemIDs {
			_, _ = d.cfg.Store.Snooze(id, until)
		}
	case notify.ActionOpen:
		if err := d.cfg.OpenURL(d.cfg.AppURL); err != nil {
			log.Printf("agentd: open app URL: %v", err)
		}
	}
}

// Run starts the tray indicator, runs startup catch-up, and ticks until ctx is cancelled.
func (d *Daemon) Run(ctx context.Context) {
	_ = d.cfg.Tray.Start(ctx)
	defer func() { _ = d.cfg.Tray.Close() }()
	d.CatchUp(ctx)
	d.updateTray()

	ticker := time.NewTicker(d.cfg.TickInterval)
	defer ticker.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case <-ticker.C:
			d.Tick(ctx)
		}
	}
}

// DetectSleepWake reports whether wall-clock time jumped ahead of monotonic time (indicating system sleep/hibernate).
func (d *Daemon) DetectSleepWake(now time.Time) bool {
	d.mu.Lock()
	defer d.mu.Unlock()
	wallNow := now.UTC().Round(0)
	wallDelta := wallNow.Sub(d.lastWall)
	monoDelta := now.Sub(d.lastMono)
	d.lastWall = wallNow
	d.lastMono = now
	jumped := wallDelta-monoDelta > d.cfg.SleepJumpThreshold || wallDelta > d.cfg.TickInterval*3+d.cfg.SleepJumpThreshold
	if jumped {
		d.wakeEvents++
	}
	return jumped
}

// CatchUp processes all entries that became due while stopped or asleep, respecting MissedSkip vs MissedCatchUp.
func (d *Daemon) CatchUp(ctx context.Context) {
	now := d.now().UTC()
	jobs, err := d.cfg.Store.List()
	if err != nil {
		log.Printf("agentd: catch-up list failed: %v", err)
		return
	}
	var toNotify []notify.DueItem
	var toRun []schedule.Job
	for _, j := range jobs {
		if !j.IsDue(now) {
			continue
		}
		if j.MissedPolicy == schedule.MissedSkip {
			_, _ = d.cfg.Store.RecordRun(j.ID, schedule.RunResult{
				At:      now,
				Status:  "skipped",
				Summary: "Skipped while system was asleep or tona-agent was stopped.",
			})
			continue
		}
		if j.Kind == schedule.KindAgent {
			if d.claimAgentDispatch(j) {
				toRun = append(toRun, j)
			}
		} else {
			toNotify = append(toNotify, dueItemOf(j))
		}
	}
	d.deliverDueItems(ctx, toNotify, now)
	for _, j := range toRun {
		d.runAndNotifyAgentJob(ctx, j)
	}
	d.updateTray()
}

// Tick checks for sleep/wake jumps and dispatches any newly due reminders, deadlines, or agent jobs.
func (d *Daemon) Tick(ctx context.Context) {
	now := d.now()
	if d.DetectSleepWake(now) {
		log.Printf("agentd: wake from sleep detected; evaluating missed jobs")
		d.CatchUp(ctx)
		return
	}
	nowUTC := now.UTC()
	jobs, err := d.cfg.Store.List()
	if err != nil {
		return
	}
	var toNotify []notify.DueItem
	var toRun []schedule.Job
	for _, j := range jobs {
		if !j.IsDue(nowUTC) {
			continue
		}
		if j.Kind == schedule.KindAgent {
			if d.claimAgentDispatch(j) {
				toRun = append(toRun, j)
			}
		} else {
			toNotify = append(toNotify, dueItemOf(j))
		}
	}
	d.deliverDueItems(ctx, toNotify, nowUTC)
	for _, j := range toRun {
		d.runAndNotifyAgentJob(ctx, j)
	}
	d.updateTray()
}

func (d *Daemon) claimAgentDispatch(j schedule.Job) bool {
	d.mu.Lock()
	defer d.mu.Unlock()
	if prev, ok := d.dispatched[j.ID]; ok && prev.Equal(j.DueAt) {
		return false
	}
	d.dispatched[j.ID] = j.DueAt
	return true
}

func (d *Daemon) deliverDueItems(ctx context.Context, items []notify.DueItem, now time.Time) {
	if len(items) == 0 || d.cfg.Notifier == nil {
		return
	}
	if suppressed, _ := d.cfg.Policy.Suppressed(now.Local()); suppressed {
		return
	}
	d.mu.Lock()
	var fresh []notify.DueItem
	for _, it := range items {
		if prev, ok := d.notifiedDue[it.ID]; ok && prev.Equal(it.DueAt) {
			continue
		}
		fresh = append(fresh, it)
	}
	d.mu.Unlock()
	if len(fresh) == 0 {
		return
	}
	notif, ok := notify.Coalesce(fresh)
	if !ok {
		return
	}
	if _, err := d.cfg.Notifier.Send(ctx, notif); err != nil {
		if !errors.Is(err, notify.ErrUnavailable) {
			log.Printf("agentd: notification failed: %v", err)
		}
		return
	}
	d.mu.Lock()
	for _, it := range fresh {
		d.notifiedDue[it.ID] = it.DueAt
	}
	d.mu.Unlock()
}

func (d *Daemon) runAndNotifyAgentJob(ctx context.Context, job schedule.Job) {
	if err := d.cfg.EnsureEngine(ctx); err != nil {
		log.Printf("agentd: engine unavailable for job %s (%q): %v", job.ID, job.Title, err)
		_, _, _ = d.cfg.Store.RecordRunHistory(job.ID, schedule.RunResult{
			StartedAt: d.now().UTC(),
			At:        d.now().UTC(),
			Model:     job.Model,
			Status:    "error",
			Summary:   "Could not reach or start Tona engine: " + err.Error(),
		})
		return
	}
	_, rec, err := d.cfg.JobRunner(ctx, job)
	if err != nil {
		log.Printf("agentd: job %s (%q) failed: %v", job.ID, job.Title, err)
	}
	if d.cfg.Notifier == nil {
		return
	}
	now := d.now()
	if suppressed, _ := d.cfg.Policy.Suppressed(now); suppressed {
		return
	}
	summary := rec.Summary
	if summary == "" && err != nil {
		summary = err.Error()
	}
	if summary == "" {
		summary = "Completed scheduled job."
	}
	n := notify.Notification{
		Title:   job.Title,
		Body:    summary,
		Actions: notify.DefaultActions,
		ItemIDs: []string{job.ID},
		Tag:     "tona-job-" + job.ID,
	}
	_, _ = d.cfg.Notifier.Send(ctx, n)
}

func (d *Daemon) defaultEnsureEngine(ctx context.Context) error {
	if d.cfg.Engine == nil {
		return errors.New("engine client not configured")
	}
	if st := d.cfg.Engine.Health(ctx); st.Running && st.Error == "" {
		return nil
	}
	if d.cfg.EngineControl == nil {
		return engine.ErrNotRunning
	}
	if _, err := d.cfg.EngineControl.Begin("start"); err != nil && !errors.Is(err, enginectl.ErrBusy) {
		return err
	}
	waitCtx, cancel := context.WithTimeout(ctx, defaultEngineStartWait)
	defer cancel()
	ticker := time.NewTicker(1500 * time.Millisecond)
	defer ticker.Stop()
	for {
		if st := d.cfg.Engine.Health(waitCtx); st.Running && st.Error == "" {
			return nil
		}
		select {
		case <-waitCtx.Done():
			return fmt.Errorf("timed out waiting for engine to become healthy: %w", waitCtx.Err())
		case <-ticker.C:
		}
	}
}

func (d *Daemon) defaultRunJob(ctx context.Context, job schedule.Job) (schedule.Job, schedule.RunRecord, error) {
	// Open notes/documents stores on demand for the duration of this agent job so idle RSS stays minimal (#289).
	var noteStore *notes.Store
	var docStore *documents.Store
	if d.cfg.DataDir != "" {
		if ns, err := notes.Open(filepath.Join(d.cfg.DataDir, "notes")); err == nil {
			noteStore = ns
			defer ns.Close()
		}
		if ds, err := documents.Open(filepath.Join(d.cfg.DataDir, "documents")); err == nil {
			docStore = ds
			defer ds.Close()
		}
	}
	exec := &schedule.Executor{
		Store:     d.cfg.Store,
		Engine:    d.cfg.Engine,
		Notes:     noteStore,
		Documents: docStore,
	}
	return exec.RunJob(ctx, job)
}

// Health returns a point-in-time snapshot of daemon status, RSS, and next due item.
func (d *Daemon) Health() HealthSnapshot {
	now := d.now()
	nowUTC := now.UTC()
	jobs, _ := d.cfg.Store.List()
	activeCount := 0
	dueCount := 0
	var nextDue time.Time
	for _, j := range jobs {
		if !j.Paused {
			activeCount++
			if !j.DueAt.IsZero() && (nextDue.IsZero() || j.DueAt.Before(nextDue)) {
				nextDue = j.DueAt
			}
		}
		if j.IsDue(nowUTC) {
			dueCount++
		}
	}
	pol := d.cfg.Policy.Snapshot()
	sup, why := d.cfg.Policy.Suppressed(now)
	d.mu.Lock()
	wakes := d.wakeEvents
	d.mu.Unlock()
	snap := HealthSnapshot{
		OK:               true,
		PID:              os.Getpid(),
		RSSBytes:         currentRSSBytes(),
		UptimeS:          max(int64(0), int64(nowUTC.Sub(d.started).Seconds())),
		QuietHours:       pol.QuietHours,
		Suppressed:       sup,
		SuppressedReason: why,
		ActiveJobs:       activeCount,
		DueCount:         dueCount,
		WakeEvents:       wakes,
		TrayAvailable:    d.cfg.Tray.Available(),
		TrayBackend:      d.cfg.Tray.Backend(),
	}
	if d.cfg.Notifier != nil {
		snap.NotifyAvailable = d.cfg.Notifier.Available()
		snap.NotifyPlatform = d.cfg.Notifier.Platform()
	}
	if !pol.PausedUntil.IsZero() && nowUTC.Before(pol.PausedUntil) {
		snap.PausedUntil = pol.PausedUntil.UTC().Format(time.RFC3339)
	}
	if !nextDue.IsZero() {
		snap.NextDue = nextDue.UTC().Format(time.RFC3339)
	}
	return snap
}

func (d *Daemon) updateTray() {
	h := d.Health()
	d.cfg.Tray.SetStatus(notify.TrayStatus{
		Running:  true,
		DueCount: h.DueCount,
		Paused:   h.Suppressed,
	})
}

func dueItemOf(j schedule.Job) notify.DueItem {
	return notify.DueItem{
		ID:      j.ID,
		Title:   j.Title,
		Details: j.Details,
		Kind:    j.Kind,
		DueAt:   j.DueAt,
	}
}

func openLoopbackURL(raw string) error {
	if !strings.HasPrefix(raw, "http://127.0.0.1:") && !strings.HasPrefix(raw, "http://localhost:") {
		return errors.New("refusing to open non-loopback URL")
	}
	var cmd *exec.Cmd
	switch runtime.GOOS {
	case "windows":
		cmd = exec.Command("rundll32", "url.dll,FileProtocolHandler", raw)
	case "darwin":
		cmd = exec.Command("open", raw)
	default:
		cmd = exec.Command("xdg-open", raw)
	}
	if err := cmd.Start(); err != nil {
		return err
	}
	go func() { _ = cmd.Wait() }()
	return nil
}
