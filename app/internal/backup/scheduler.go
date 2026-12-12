// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package backup

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"sort"
	"strings"
	"sync"
	"time"

	"github.com/tobias-nawa/tona/app/internal/notify"
)

// ConfigStore persists backup-config.json and optional backup-passphrase (mode 0600) inside dataDir.
type ConfigStore struct {
	mu      sync.Mutex
	dataDir string
}

// NewConfigStore creates a thread-safe store rooted at dataDir.
func NewConfigStore(dataDir string) *ConfigStore {
	return &ConfigStore{dataDir: dataDir}
}

func (cs *ConfigStore) configPath() string     { return filepath.Join(cs.dataDir, ConfigFilename) }
func (cs *ConfigStore) passphrasePath() string { return filepath.Join(cs.dataDir, PassphraseFilename) }

// Load returns the persisted Config, or DefaultConfig when none exists yet.
func (cs *ConfigStore) Load() (Config, error) {
	cs.mu.Lock()
	defer cs.mu.Unlock()
	return cs.loadLocked()
}

// ErrUnsupportedConfigVersion reports a backup JSON file with a schema version outside 1..ConfigVersion.
var ErrUnsupportedConfigVersion = errors.New("unsupported config version")

// checkConfigVersion validates the optional top-level "version" field of backup JSON config files.
// Omitted "version" defaults to 1 (legacy files); explicit non-integer, null, < 1, or > ConfigVersion fails.
func checkConfigVersion(raw []byte, filename string) error {
	var envelope map[string]json.RawMessage
	if err := json.Unmarshal(raw, &envelope); err != nil {
		return fmt.Errorf("parse %s: %w", filename, err)
	}
	if envelope == nil {
		return fmt.Errorf("parse %s: expected JSON object", filename)
	}
	verRaw, exists := envelope["version"]
	if !exists {
		return nil
	}
	trimmed := strings.TrimSpace(string(verRaw))
	if trimmed == "" || trimmed == "null" {
		return fmt.Errorf("%s: invalid version %s (expected integer %d)", filename, trimmed, ConfigVersion)
	}
	var v int
	if err := json.Unmarshal(verRaw, &v); err != nil {
		return fmt.Errorf("%s: invalid version %s (expected integer %d)", filename, trimmed, ConfigVersion)
	}
	if v < 1 || v > ConfigVersion {
		return fmt.Errorf("%s: %w %d (supported: 1..%d)", filename, ErrUnsupportedConfigVersion, v, ConfigVersion)
	}
	return nil
}

// refuseUnsupportedExistingVersion stops Save/SaveSecrets from overwriting or deleting a newer-schema file on disk.
func refuseUnsupportedExistingVersion(path, filename string) error {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil
	}
	if err := checkConfigVersion(raw, filename); errors.Is(err, ErrUnsupportedConfigVersion) {
		return err
	}
	return nil
}

func (cs *ConfigStore) loadLocked() (Config, error) {
	cfg := DefaultConfig()
	raw, err := os.ReadFile(cs.configPath())
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return cfg, nil
		}
		return cfg, err
	}
	if err := checkConfigVersion(raw, ConfigFilename); err != nil {
		return DefaultConfig(), err
	}
	if err := json.Unmarshal(raw, &cfg); err != nil {
		return DefaultConfig(), fmt.Errorf("parse %s: %w", ConfigFilename, err)
	}
	cfg.Version = ConfigVersion
	if cfg.KeepCount < MinKeepCount || cfg.KeepCount > MaxKeepCount {
		cfg.KeepCount = DefaultKeepCount
	}
	if cfg.Schedule == "" {
		cfg.Schedule = ScheduleOff
	}
	if cfg.TargetType == "" {
		cfg.TargetType = TargetLocal
	}
	return cfg, nil
}

// Save atomically persists Config with mode 0600.
func (cs *ConfigStore) Save(cfg Config) error {
	cs.mu.Lock()
	defer cs.mu.Unlock()
	return cs.saveLocked(cfg)
}

// UpdateStatus reloads backup-config.json under cs.mu, updates only the Last* run-status fields,
// and saves atomically so concurrent user edits are not clobbered.
func (cs *ConfigStore) UpdateStatus(lastRunAt, status, errMsg, lastFile string) error {
	cs.mu.Lock()
	defer cs.mu.Unlock()
	cfg, err := cs.loadLocked()
	if err != nil {
		return err
	}
	cfg.LastRunAt = lastRunAt
	cfg.LastStatus = status
	cfg.LastError = errMsg
	if lastFile != "" {
		cfg.LastFile = lastFile
	}
	return cs.saveLocked(cfg)
}

func (cs *ConfigStore) saveLocked(cfg Config) error {
	if err := refuseUnsupportedExistingVersion(cs.configPath(), ConfigFilename); err != nil {
		return err
	}
	cfg.Version = ConfigVersion
	raw, err := json.MarshalIndent(cfg, "", "  ")
	if err != nil {
		return err
	}
	raw = append(raw, '\n')
	return atomicWriteBytes(cs.configPath(), raw, 0o600)
}

// HasPassphrase reports whether a non-empty schedule passphrase file is stored.
func (cs *ConfigStore) HasPassphrase() bool {
	cs.mu.Lock()
	defer cs.mu.Unlock()
	p, err := cs.readPassphraseLocked()
	return err == nil && p != ""
}

// Passphrase returns the stored schedule passphrase, or "" if none is set.
func (cs *ConfigStore) Passphrase() (string, error) {
	cs.mu.Lock()
	defer cs.mu.Unlock()
	return cs.readPassphraseLocked()
}

func (cs *ConfigStore) readPassphraseLocked() (string, error) {
	raw, err := os.ReadFile(cs.passphrasePath())
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return "", nil
		}
		return "", err
	}
	return strings.TrimRight(string(raw), "\r\n"), nil
}

// SetPassphrase writes or clears the separate 0600 schedule passphrase file.
func (cs *ConfigStore) SetPassphrase(passphrase string) error {
	cs.mu.Lock()
	defer cs.mu.Unlock()
	if passphrase == "" {
		err := os.Remove(cs.passphrasePath())
		if errors.Is(err, os.ErrNotExist) {
			return nil
		}
		return err
	}
	return atomicWriteBytes(cs.passphrasePath(), []byte(passphrase), 0o600)
}

// ValidateConfig checks schedule fields and target-specific settings (local folder or remote target).
func ValidateConfig(dataDir string, cfg Config) error {
	switch cfg.Schedule {
	case ScheduleOff, ScheduleDaily, ScheduleWeekly:
	default:
		return fmt.Errorf("%w: schedule must be off, daily, or weekly", ErrInvalidConfig)
	}
	if cfg.Hour < 0 || cfg.Hour > 23 {
		return fmt.Errorf("%w: hour must be between 0 and 23", ErrInvalidConfig)
	}
	if cfg.KeepCount < MinKeepCount || cfg.KeepCount > MaxKeepCount {
		return fmt.Errorf("%w: keep_count must be between %d and %d", ErrInvalidConfig, MinKeepCount, MaxKeepCount)
	}
	targetType := cfg.EffectiveTargetType()
	if targetType != TargetLocal {
		return validateRemoteConfig(cfg)
	}
	target := strings.TrimSpace(cfg.TargetDir)
	if target != "" {
		if err := ValidateTargetDir(dataDir, target, cfg.Enabled && cfg.Schedule != ScheduleOff); err != nil {
			return err
		}
	} else if cfg.Enabled && cfg.Schedule != ScheduleOff {
		return fmt.Errorf("%w: select a local backup folder before enabling scheduled backups", ErrInvalidConfig)
	}
	return nil
}

// ValidateTargetDir rejects targets inside dataDir (preventing recursive backup loops) and checks existence when required.
func ValidateTargetDir(dataDir, targetDir string, mustExist bool) error {
	target := strings.TrimSpace(targetDir)
	if target == "" {
		return fmt.Errorf("%w: target folder is required", ErrInvalidConfig)
	}
	absData, err := filepath.Abs(dataDir)
	if err != nil {
		return fmt.Errorf("resolve data directory: %w", err)
	}
	absTarget, err := filepath.Abs(target)
	if err != nil {
		return fmt.Errorf("resolve target folder: %w", err)
	}
	if err := checkNotInsideDataDir(absData, absTarget); err != nil {
		return err
	}
	info, err := os.Stat(absTarget)
	if err != nil {
		if mustExist {
			return fmt.Errorf("%w: backup folder %q does not exist", ErrInvalidConfig, target)
		}
		return nil
	}
	if !info.IsDir() {
		return fmt.Errorf("%w: backup path %q is not a folder", ErrInvalidConfig, target)
	}
	return nil
}

func checkNotInsideDataDir(absData, absTarget string) error {
	realData := resolveCanonical(absData)
	realTarget := resolveCanonical(absTarget)
	if isSameOrSubpath(realData, realTarget) {
		return ErrRecursiveTarget
	}
	return nil
}

func resolveCanonical(p string) string {
	cur := filepath.Clean(p)
	var tail []string
	for {
		if resolved, err := filepath.EvalSymlinks(cur); err == nil {
			for i := len(tail) - 1; i >= 0; i-- {
				resolved = filepath.Join(resolved, tail[i])
			}
			return filepath.Clean(resolved)
		}
		parent := filepath.Dir(cur)
		if parent == cur {
			return filepath.Clean(p)
		}
		tail = append(tail, filepath.Base(cur))
		cur = parent
	}
}

func isSameOrSubpath(base, target string) bool {
	if runtime.GOOS == "windows" {
		base = strings.ToLower(base)
		target = strings.ToLower(target)
	}
	rel, err := filepath.Rel(base, target)
	if err != nil {
		return false
	}
	return rel == "." || (rel != ".." && !strings.HasPrefix(rel, ".."+string(filepath.Separator)))
}

// ListBackups returns all Tona backup archives in targetDir, sorted newest-first.
func ListBackups(targetDir string) ([]ArchiveInfo, error) {
	if strings.TrimSpace(targetDir) == "" {
		return nil, nil
	}
	entries, err := os.ReadDir(targetDir)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return nil, nil
		}
		return nil, err
	}
	var out []ArchiveInfo
	for _, e := range entries {
		if e.IsDir() || e.Type()&os.ModeSymlink != 0 || !ArchiveNamePattern.MatchString(e.Name()) {
			continue
		}
		info, err := e.Info()
		if err != nil || !info.Mode().IsRegular() {
			continue
		}
		out = append(out, ArchiveInfo{
			Filename:   e.Name(),
			Size:       info.Size(),
			ModifiedAt: info.ModTime().UTC().Format(time.RFC3339),
			Encrypted:  strings.HasSuffix(e.Name(), ".tona-backup"),
		})
	}
	sort.Slice(out, func(i, j int) bool { return out[i].Filename > out[j].Filename })
	return out, nil
}

// Prune removes old backup archives beyond keepCount, touching ONLY files matching ArchiveNamePattern.
func Prune(targetDir string, keepCount int) (int, error) {
	if keepCount < MinKeepCount {
		keepCount = MinKeepCount
	}
	list, err := ListBackups(targetDir)
	if err != nil || len(list) <= keepCount {
		return 0, err
	}
	removed := 0
	for _, old := range list[keepCount:] {
		if !ArchiveNamePattern.MatchString(old.Filename) {
			continue
		}
		if err := os.Remove(filepath.Join(targetDir, old.Filename)); err != nil && !errors.Is(err, os.ErrNotExist) {
			return removed, err
		}
		removed++
	}
	return removed, nil
}

// Scheduler runs local folder backups on schedule and notifies the desktop if a scheduled run fails.
type Scheduler struct {
	dataDir    string
	appVersion string
	store      *ConfigStore
	notifier   notify.Notifier
	now        func() time.Time
	runMu      sync.Mutex
}

// NewScheduler creates a backup scheduler for dataDir.
func NewScheduler(dataDir, appVersion string, notifier notify.Notifier) *Scheduler {
	return &Scheduler{
		dataDir:    dataDir,
		appVersion: appVersion,
		store:      NewConfigStore(dataDir),
		notifier:   notifier,
		now:        time.Now,
	}
}

// DataDir returns the workspace data directory managed by the scheduler.
func (s *Scheduler) DataDir() string { return s.dataDir }

// AppVersion returns the app version embedded into created backup manifests.
func (s *Scheduler) AppVersion() string { return s.appVersion }

// Store returns the underlying ConfigStore.
func (s *Scheduler) Store() *ConfigStore { return s.store }

// SetNow overrides the clock for deterministic tests.
func (s *Scheduler) SetNow(fn func() time.Time) { s.now = fn }

// Run ticks on interval until ctx is canceled.
func (s *Scheduler) Run(ctx context.Context, interval time.Duration) {
	if interval <= 0 {
		interval = time.Minute
	}
	t := time.NewTicker(interval)
	defer t.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case <-t.C:
			_, _ = s.Tick(ctx)
		}
	}
}

// IsDue reports whether a scheduled backup should run at local time now.
func IsDue(cfg Config, now time.Time) bool {
	if !cfg.Enabled || cfg.Schedule == ScheduleOff || !hasTargetConfigured(cfg) {
		return false
	}
	local := now.In(time.Local)
	if local.Hour() < cfg.Hour {
		return false
	}
	if cfg.LastRunAt == "" {
		return true
	}
	last, err := time.Parse(time.RFC3339, cfg.LastRunAt)
	if err != nil {
		return true
	}
	lastLocal := last.In(time.Local)
	if cfg.Schedule == ScheduleDaily {
		return lastLocal.Format("2006-01-02") != local.Format("2006-01-02")
	}
	if cfg.Schedule == ScheduleWeekly {
		ly, lw := lastLocal.ISOWeek()
		ny, nw := local.ISOWeek()
		return ly != ny || lw != nw
	}
	return false
}

// Tick checks if a scheduled backup is due, executes it, records status, and notifies on failure.
func (s *Scheduler) Tick(ctx context.Context) (bool, error) {
	cfg, err := s.store.Load()
	if err != nil {
		return false, err
	}
	if !IsDue(cfg, s.now()) {
		return false, nil
	}
	if _, err := s.RunNow(ctx, ""); err != nil {
		s.notifyFailure(ctx, err)
		return true, err
	}
	return true, nil
}

// RunNow executes an immediate local or remote backup, prunes old archives, and records status.
func (s *Scheduler) RunNow(ctx context.Context, overridePassphrase string) (*CreateResult, error) {
	s.runMu.Lock()
	defer s.runMu.Unlock()
	cfg, err := s.store.Load()
	if err != nil {
		return nil, err
	}
	now := s.now()
	if cfg.IsRemote() {
		return s.runRemoteLocked(ctx, cfg, now, overridePassphrase)
	}
	if err := ValidateTargetDir(s.dataDir, cfg.TargetDir, true); err != nil {
		s.recordError(now, err)
		return nil, err
	}
	passphrase := overridePassphrase
	if passphrase == "" && cfg.EncryptEnabled {
		passphrase, err = s.store.Passphrase()
		if err != nil {
			s.recordError(now, err)
			return nil, err
		}
		if passphrase == "" {
			s.recordError(now, ErrPassphraseRequired)
			return nil, ErrPassphraseRequired
		}
	}
	res, err := Create(CreateOptions{
		DataDir:    s.dataDir,
		OutPath:    cfg.TargetDir,
		Passphrase: passphrase,
		AppVersion: s.appVersion,
		Now:        func() time.Time { return now },
	})
	if err != nil {
		s.recordError(now, err)
		return nil, err
	}
	_, _ = Prune(cfg.TargetDir, cfg.KeepCount)
	_ = s.store.UpdateStatus(now.UTC().Format(time.RFC3339), "ok", "", res.Filename)
	return res, nil
}

func (s *Scheduler) recordError(now time.Time, err error) {
	_ = s.store.UpdateStatus(now.UTC().Format(time.RFC3339), "error", err.Error(), "")
}

func (s *Scheduler) notifyFailure(ctx context.Context, err error) {
	if s.notifier == nil || !s.notifier.Available() {
		return
	}
	_, _ = s.notifier.Send(ctx, notify.Notification{
		Title: "Workspace backup failed",
		Body:  err.Error(),
		Tag:   "tona-backup-error",
	})
}
