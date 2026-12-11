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
	"path/filepath"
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
	UpdateStatePath    string
	TickInterval       time.Duration
	SleepJumpThreshold time.Duration
	CloseStores        func() error                                    // optional hook for PauseStores (tests)
	ReopenStores       func() (*schedule.Store, *notify.Policy, error) // optional hook for ResumeStores (tests)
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
	owner   string
	started time.Time
	now     func() time.Time

	mu                  sync.Mutex
	lastWall            time.Time
	lastMono            time.Time
	wakeEvents          int
	notifiedDue         map[string]time.Time
	dispatched          map[string]time.Time
	lastNotifiedVersion string
	stateModNano        int64
	stateSize           int64
	stateChecked        bool
	stateCachedVer      string
	stateCachedOK       bool

	storeMu        sync.RWMutex
	storesPaused   bool
	storesDraining bool

	jobMu      sync.Mutex
	jobQueue   []queuedAgentJob
	jobRunning bool
	jobDone    chan struct{}
	jobWG      sync.WaitGroup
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
		cfg:                 cfg,
		owner:               schedule.NewLeaseOwner("tona-agent"),
		started:             now.UTC(),
		now:                 time.Now,
		lastWall:            now.UTC().Round(0),
		lastMono:            now,
		notifiedDue:         map[string]time.Time{},
		dispatched:          map[string]time.Time{},
		lastNotifiedVersion: loadLastNotifiedVersion(cfg.DataDir),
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
		if store, ok := d.storeForRead(); ok {
			for _, id := range ev.ItemIDs {
				_, _ = store.MarkDone(id, now)
			}
		}
	case notify.ActionLater:
		if store, ok := d.storeForRead(); ok {
			until := now.Add(time.Hour)
			for _, id := range ev.ItemIDs {
				_, _ = store.Snooze(id, until)
			}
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
	defer func() {
		d.WaitJobs()
		_ = d.cfg.Tray.Close()
	}()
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
	store, ok := d.storeForRead()
	if !ok {
		return
	}
	now := d.now().UTC()
	jobs, err := store.List()
	if err != nil {
		log.Printf("agentd: catch-up list failed: %v", err)
		return
	}
	d.pruneDedupMaps(jobs)
	var toNotify []notify.DueItem
	var toRun []schedule.Job
	for _, j := range jobs {
		if !j.IsDue(now) {
			continue
		}
		if j.MissedPolicy == schedule.MissedSkip {
			claimed, err := store.ClaimJob(j.ID, d.owner, j.DueAt, now, schedule.DefaultLeaseTTL)
			if err != nil || !claimed {
				continue
			}
			if _, err := store.RecordRun(j.ID, schedule.RunResult{
				At:      now,
				Status:  "skipped",
				Summary: "Skipped while system was asleep or tona-agent was stopped.",
			}); err != nil {
				_ = store.ReleaseJobClaim(j.ID, d.owner)
			}
			continue
		}
		if j.Kind == schedule.KindAgent {
			if d.claimAgentDispatch(j, now) {
				toRun = append(toRun, j)
			}
		} else {
			toNotify = append(toNotify, dueItemOf(j))
		}
	}
	d.deliverDueItems(ctx, toNotify, now)
	for _, j := range toRun {
		if !d.enqueueAgentJob(ctx, j) {
			d.unclaimAgentDispatch(j)
		}
	}
	d.checkCachedUpdate(ctx, now)
	d.updateTrayWithJobs(jobs, now)
}

// Tick checks for sleep/wake jumps and dispatches any newly due reminders, deadlines, or agent jobs.
func (d *Daemon) Tick(ctx context.Context) {
	now := d.now()
	if d.DetectSleepWake(now) {
		log.Printf("agentd: wake from sleep detected; evaluating missed jobs")
		d.CatchUp(ctx)
		return
	}
	store, ok := d.storeForRead()
	if !ok {
		return
	}
	nowUTC := now.UTC()
	jobs, err := store.List()
	if err != nil {
		return
	}
	d.pruneDedupMaps(jobs)
	var toNotify []notify.DueItem
	var toRun []schedule.Job
	for _, j := range jobs {
		if !j.IsDue(nowUTC) {
			continue
		}
		if j.Kind == schedule.KindAgent {
			if d.claimAgentDispatch(j, nowUTC) {
				toRun = append(toRun, j)
			}
		} else {
			toNotify = append(toNotify, dueItemOf(j))
		}
	}
	d.deliverDueItems(ctx, toNotify, nowUTC)
	for _, j := range toRun {
		if !d.enqueueAgentJob(ctx, j) {
			d.unclaimAgentDispatch(j)
		}
	}
	d.checkCachedUpdate(ctx, nowUTC)
	d.updateTrayWithJobs(jobs, nowUTC)
}

func (d *Daemon) deliverDueItems(ctx context.Context, items []notify.DueItem, now time.Time) {
	if len(items) == 0 || d.cfg.Notifier == nil {
		return
	}
	if suppressed, _ := d.policyCurrent().Suppressed(now.Local()); suppressed {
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
	store, ok := d.storeForRead()
	if !ok {
		return job, schedule.RunRecord{}, ErrStoresPaused
	}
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
		Store:     store,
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
	var jobs []schedule.Job
	if store, ok := d.storeForRead(); ok {
		jobs, _ = store.List()
	}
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
	policy := d.policyCurrent()
	pol := policy.Snapshot()
	sup, why := policy.Suppressed(now)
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
	var jobs []schedule.Job
	if store, ok := d.storeForRead(); ok {
		jobs, _ = store.List()
	}
	d.updateTrayWithJobs(jobs, d.now().UTC())
}

func (d *Daemon) updateTrayWithJobs(jobs []schedule.Job, nowUTC time.Time) {
	dueCount := 0
	for _, j := range jobs {
		if j.IsDue(nowUTC) {
			dueCount++
		}
	}
	sup, _ := d.policyCurrent().Suppressed(nowUTC.Local())
	d.cfg.Tray.SetStatus(notify.TrayStatus{
		Running:  true,
		DueCount: dueCount,
		Paused:   sup,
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
