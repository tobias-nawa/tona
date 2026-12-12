// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Package notify provides native OS notifications, quiet hours, 1-hour pause, due-item coalescing,
// and an optional status-tray hook without external dependencies (#288).
package notify

import (
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"time"
)

const (
	ActionOpen  = "open"
	ActionLater = "later"
	ActionDone  = "done"

	// PolicyConfigVersion is the schema version written to notify-policy.json.
	PolicyConfigVersion = 1
)

// ActionDef describes a button shown on a desktop notification.
type ActionDef struct {
	ID    string `json:"id"`
	Label string `json:"label"`
}

// DefaultActions are the three standard actions on due notifications (#288).
var DefaultActions = []ActionDef{
	{ID: ActionOpen, Label: "Open"},
	{ID: ActionLater, Label: "Later"},
	{ID: ActionDone, Label: "Done"},
}

// DueItem is one scheduled reminder, document deadline, or completed job ready to notify.
type DueItem struct {
	ID      string    `json:"id"`
	Title   string    `json:"title"`
	Details string    `json:"details,omitempty"`
	Kind    string    `json:"kind,omitempty"`
	DueAt   time.Time `json:"due_at,omitzero"`
}

// Notification is a coalesced desktop alert ready for OS delivery.
type Notification struct {
	Title   string      `json:"title"`
	Body    string      `json:"body"`
	Actions []ActionDef `json:"actions"`
	ItemIDs []string    `json:"item_ids"`
	Tag     string      `json:"tag,omitempty"`
}

// QuietHours suppresses notifications during a daily local time window (HH:MM to HH:MM).
// Start > End wraps overnight (for example, 22:00 to 07:00).
type QuietHours struct {
	Enabled bool   `json:"enabled"`
	Start   string `json:"start"` // "HH:MM"
	End     string `json:"end"`   // "HH:MM"
}

// PolicyState is the JSON-serializable notification suppression configuration.
type PolicyState struct {
	Version     int        `json:"version"`
	QuietHours  QuietHours `json:"quiet_hours"`
	PausedUntil time.Time  `json:"paused_until,omitzero"`
}

// DefaultQuietHours returns a sensible overnight quiet window (off by default).
func DefaultQuietHours() QuietHours {
	return QuietHours{Enabled: false, Start: "22:00", End: "07:00"}
}

// Validate checks that Start and End are valid 24-hour HH:MM strings.
func (q QuietHours) Validate() error {
	if !q.Enabled && q.Start == "" && q.End == "" {
		return nil
	}
	if _, err := parseClockMinutes(q.Start); err != nil {
		return fmt.Errorf("quiet hours start: %w", err)
	}
	if _, err := parseClockMinutes(q.End); err != nil {
		return fmt.Errorf("quiet hours end: %w", err)
	}
	return nil
}

// Active reports whether local time t falls inside the configured quiet window.
func (q QuietHours) Active(t time.Time) bool {
	if !q.Enabled {
		return false
	}
	startMin, err1 := parseClockMinutes(q.Start)
	endMin, err2 := parseClockMinutes(q.End)
	if err1 != nil || err2 != nil || startMin == endMin {
		return false
	}
	cur := t.Hour()*60 + t.Minute()
	if startMin < endMin {
		return cur >= startMin && cur < endMin
	}
	return cur >= startMin || cur < endMin
}

func parseClockMinutes(s string) (int, error) {
	parts := strings.Split(strings.TrimSpace(s), ":")
	if len(parts) != 2 || len(parts[0]) < 1 || len(parts[0]) > 2 || len(parts[1]) != 2 {
		return 0, fmt.Errorf("invalid time %q (use HH:MM)", s)
	}
	h, err1 := strconv.Atoi(parts[0])
	m, err2 := strconv.Atoi(parts[1])
	if err1 != nil || err2 != nil || h < 0 || h > 23 || m < 0 || m > 59 {
		return 0, fmt.Errorf("invalid time %q (use HH:MM)", s)
	}
	return h*60 + m, nil
}

// Policy holds quiet hours and temporary pause state, persisted atomically to disk when path is set.
type Policy struct {
	mu    sync.RWMutex
	path  string
	state PolicyState
	now   func() time.Time
}

// ErrUnsupportedPolicyVersion reports a notify-policy.json file with a schema version outside 1..PolicyConfigVersion.
var ErrUnsupportedPolicyVersion = errors.New("notify-policy.json: unsupported config version")

// checkPolicyVersion validates the optional top-level "version" field of notify-policy.json.
// Omitted "version" defaults to 1 (legacy files); explicit non-integer, null, < 1, or > PolicyConfigVersion fails.
func checkPolicyVersion(raw []byte) error {
	var envelope map[string]json.RawMessage
	if err := json.Unmarshal(raw, &envelope); err != nil {
		return fmt.Errorf("parse notify-policy.json: %w", err)
	}
	if envelope == nil {
		return errors.New("parse notify-policy.json: expected JSON object")
	}
	verRaw, exists := envelope["version"]
	if !exists {
		return nil
	}
	trimmed := strings.TrimSpace(string(verRaw))
	if trimmed == "" || trimmed == "null" {
		return fmt.Errorf("notify-policy.json: invalid version %s (expected integer %d)", trimmed, PolicyConfigVersion)
	}
	var v int
	if err := json.Unmarshal(verRaw, &v); err != nil {
		return fmt.Errorf("notify-policy.json: invalid version %s (expected integer %d)", trimmed, PolicyConfigVersion)
	}
	if v < 1 || v > PolicyConfigVersion {
		return fmt.Errorf("%w %d (supported: 1..%d)", ErrUnsupportedPolicyVersion, v, PolicyConfigVersion)
	}
	return nil
}

// OpenPolicy loads notification settings from path (creating defaults if missing).
// An empty path keeps policy state in memory only.
func OpenPolicy(path string) (*Policy, error) {
	p := &Policy{
		path:  path,
		state: PolicyState{Version: PolicyConfigVersion, QuietHours: DefaultQuietHours()},
		now:   time.Now,
	}
	if path == "" {
		return p, nil
	}
	data, err := os.ReadFile(path)
	if errors.Is(err, os.ErrNotExist) {
		return p, nil
	}
	if err != nil {
		return nil, err
	}
	if err := checkPolicyVersion(data); err != nil {
		return nil, err
	}
	var st PolicyState
	if err := json.Unmarshal(data, &st); err != nil {
		return nil, fmt.Errorf("parse notify-policy.json: %w", err)
	}
	st.Version = PolicyConfigVersion
	if st.QuietHours.Start == "" {
		st.QuietHours.Start = "22:00"
	}
	if st.QuietHours.End == "" {
		st.QuietHours.End = "07:00"
	}
	if st.QuietHours.Validate() != nil {
		st.QuietHours = DefaultQuietHours()
	}
	p.state = st
	return p, nil
}

// Snapshot returns a copy of the current policy state.
func (p *Policy) Snapshot() PolicyState {
	p.mu.RLock()
	defer p.mu.RUnlock()
	return p.state
}

// PauseFor suppresses notifications for duration d from now (typically 1 hour).
func (p *Policy) PauseFor(d time.Duration) error {
	if d <= 0 {
		return p.Resume()
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	next := p.state
	next.Version = PolicyConfigVersion
	next.PausedUntil = p.now().UTC().Add(d)
	if err := p.saveStateLocked(next); err != nil {
		return err
	}
	p.state = next
	return nil
}

// Resume clears any active temporary pause.
func (p *Policy) Resume() error {
	p.mu.Lock()
	defer p.mu.Unlock()
	next := p.state
	next.Version = PolicyConfigVersion
	next.PausedUntil = time.Time{}
	if err := p.saveStateLocked(next); err != nil {
		return err
	}
	p.state = next
	return nil
}

// SetQuietHours validates and persists the daily quiet-hours window.
func (p *Policy) SetQuietHours(q QuietHours) error {
	if q.Start == "" {
		q.Start = "22:00"
	}
	if q.End == "" {
		q.End = "07:00"
	}
	if err := q.Validate(); err != nil {
		return err
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	next := p.state
	next.Version = PolicyConfigVersion
	next.QuietHours = q
	if err := p.saveStateLocked(next); err != nil {
		return err
	}
	p.state = next
	return nil
}

// Suppressed reports whether notifications should be held at time t, plus the reason ("paused" or "quiet_hours").
func (p *Policy) Suppressed(t time.Time) (bool, string) {
	p.mu.RLock()
	st := p.state
	p.mu.RUnlock()
	if !st.PausedUntil.IsZero() && t.Before(st.PausedUntil) {
		return true, "paused"
	}
	if st.QuietHours.Active(t) {
		return true, "quiet_hours"
	}
	return false, ""
}

func (p *Policy) saveStateLocked(next PolicyState) error {
	if p.path == "" {
		return nil
	}
	existing, err := os.ReadFile(p.path)
	if err == nil {
		if verr := checkPolicyVersion(existing); verr != nil {
			return verr
		}
	} else if !errors.Is(err, os.ErrNotExist) {
		return err
	}
	if err := os.MkdirAll(filepath.Dir(p.path), 0o700); err != nil {
		return err
	}
	next.Version = PolicyConfigVersion
	raw, err := json.MarshalIndent(next, "", "  ")
	if err != nil {
		return err
	}
	raw = append(raw, '\n')
	tmp, err := os.CreateTemp(filepath.Dir(p.path), ".notify-policy-*")
	if err != nil {
		return err
	}
	tmpName := tmp.Name()
	if _, err := tmp.Write(raw); err != nil {
		_ = tmp.Close()
		_ = os.Remove(tmpName)
		return err
	}
	if err := tmp.Sync(); err != nil {
		_ = tmp.Close()
		_ = os.Remove(tmpName)
		return err
	}
	if err := tmp.Close(); err != nil {
		_ = os.Remove(tmpName)
		return err
	}
	if err := os.Rename(tmpName, p.path); err != nil {
		_ = os.Remove(tmpName)
		return err
	}
	return nil
}

// Coalesce batches one or more due items into a single crisp notification (#288).
func Coalesce(items []DueItem) (Notification, bool) {
	if len(items) == 0 {
		return Notification{}, false
	}
	ids := make([]string, 0, len(items))
	for _, it := range items {
		ids = append(ids, it.ID)
	}
	actions := make([]ActionDef, len(DefaultActions))
	copy(actions, DefaultActions)
	firstTitle := strings.TrimSpace(items[0].Title)
	if firstTitle == "" {
		firstTitle = "Scheduled item"
	}
	if len(items) == 1 {
		body := strings.TrimSpace(items[0].Details)
		if body == "" {
			body = kindBodyLabel(items[0].Kind)
		}
		return Notification{
			Title:   firstTitle,
			Body:    body,
			Actions: actions,
			ItemIDs: ids,
			Tag:     "tona-due-" + items[0].ID,
		}, true
	}
	return Notification{
		Title:   fmt.Sprintf("%d items due", len(items)),
		Body:    fmt.Sprintf("%s (+%d more)", firstTitle, len(items)-1),
		Actions: actions,
		ItemIDs: ids,
		Tag:     "tona-due-batch",
	}, true
}

func kindBodyLabel(kind string) string {
	switch kind {
	case "document":
		return "Document deadline is due."
	case "agent":
		return "Scheduled agent job completed."
	default:
		return "Reminder is due."
	}
}
