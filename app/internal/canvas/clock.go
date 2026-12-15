// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package canvas

import (
	"fmt"
	"os"
	"strconv"
	"strings"
	"time"
	"unicode/utf8"
)

// Clock widget modes and bounds (#634).
const (
	ClockTimer     = "timer"
	ClockStopwatch = "stopwatch"
	ClockAlarm     = "alarm"

	MaxClockDurationSec = 86400
	MaxClockMessage     = 200
	MaxClockLaps        = 50

	// clockFireGraceMs lets a browser firing right at 00:00.0 succeed despite minor timer jitter.
	clockFireGraceMs = 1500
)

// ClockState holds reload-safe state for a canvas clock widget (countdown timer, stopwatch, or alarm).
type ClockState struct {
	Mode        string  `json:"mode"`
	DurationSec int     `json:"duration_sec,omitempty"`
	AlarmTime   string  `json:"alarm_time,omitempty"`
	Message     string  `json:"message,omitempty"`
	Running     bool    `json:"running,omitempty"`
	StartedAt   int64   `json:"started_at,omitempty"`
	ElapsedMs   int64   `json:"elapsed_ms,omitempty"`
	TargetAt    int64   `json:"target_at,omitempty"`
	Fired       bool    `json:"fired,omitempty"`
	Laps        []int64 `json:"laps,omitempty"`
}

// DueClock identifies a clock widget that transitioned to fired on a server-side watcher pass.
type DueClock struct {
	ChatID string
	Widget Widget
}

// NormalizeAlarmTime validates a 24-hour HH:MM string and returns it zero-padded.
func NormalizeAlarmTime(raw string) (string, error) {
	parts := strings.Split(strings.TrimSpace(raw), ":")
	if len(parts) != 2 || len(parts[0]) < 1 || len(parts[0]) > 2 || len(parts[1]) != 2 {
		return "", ErrInvalid
	}
	h, err1 := strconv.Atoi(parts[0])
	m, err2 := strconv.Atoi(parts[1])
	if err1 != nil || err2 != nil || h < 0 || h > 23 || m < 0 || m > 59 {
		return "", ErrInvalid
	}
	return fmt.Sprintf("%02d:%02d", h, m), nil
}

// NextAlarmAt returns the Unix millisecond timestamp of the next occurrence of hhmm in now's location.
func NextAlarmAt(hhmm string, now time.Time) (int64, error) {
	norm, err := NormalizeAlarmTime(hhmm)
	if err != nil {
		return 0, err
	}
	h, _ := strconv.Atoi(norm[:2])
	m, _ := strconv.Atoi(norm[3:])
	loc := now.Location()
	cand := time.Date(now.Year(), now.Month(), now.Day(), h, m, 0, 0, loc)
	if !cand.After(now) {
		cand = cand.AddDate(0, 0, 1)
	}
	return cand.UnixMilli(), nil
}

func validClockMode(mode string) bool {
	return mode == ClockTimer || mode == ClockStopwatch || mode == ClockAlarm
}

func cleanClock(c Content) (Content, error) {
	cl := c.Clock
	if cl == nil || !validClockMode(cl.Mode) {
		return Content{}, ErrInvalid
	}
	if err := validateClockBounds(cl); err != nil {
		return Content{}, err
	}
	alarm, err := cleanAlarmField(cl.Mode, cl.AlarmTime, cl.Running)
	if err != nil {
		return Content{}, err
	}
	laps, err := cleanClockLaps(cl.Laps)
	if err != nil {
		return Content{}, err
	}
	out := &ClockState{
		Mode:        cl.Mode,
		DurationSec: cl.DurationSec,
		AlarmTime:   alarm,
		Message:     cleanLine(cl.Message, MaxClockMessage),
		Running:     cl.Running,
		StartedAt:   cl.StartedAt,
		ElapsedMs:   cl.ElapsedMs,
		TargetAt:    cl.TargetAt,
		Fired:       cl.Fired,
		Laps:        laps,
	}
	return Content{Clock: out}, nil
}

func validateClockBounds(cl *ClockState) error {
	if cl.DurationSec < 0 || cl.DurationSec > MaxClockDurationSec {
		return ErrInvalid
	}
	if cl.Mode == ClockTimer && cl.DurationSec < 1 {
		return ErrInvalid
	}
	if utf8.RuneCountInString(strings.TrimSpace(cl.Message)) > MaxClockMessage {
		return ErrInvalid
	}
	if cl.StartedAt < 0 || cl.ElapsedMs < 0 || cl.TargetAt < 0 {
		return ErrInvalid
	}
	if cl.Fired && cl.Running {
		return ErrInvalid
	}
	if cl.Running && (cl.Mode == ClockTimer || cl.Mode == ClockAlarm) && cl.TargetAt <= 0 {
		return ErrInvalid
	}
	return nil
}

func cleanAlarmField(mode, raw string, running bool) (string, error) {
	trimmed := strings.TrimSpace(raw)
	if trimmed == "" {
		if mode == ClockAlarm && running {
			return "", ErrInvalid
		}
		return "", nil
	}
	return NormalizeAlarmTime(trimmed)
}

func cleanClockLaps(in []int64) ([]int64, error) {
	if len(in) > MaxClockLaps {
		return nil, ErrInvalid
	}
	if len(in) == 0 {
		return nil, nil
	}
	out := make([]int64, len(in))
	for i, v := range in {
		if v < 0 {
			return nil, ErrInvalid
		}
		out[i] = v
	}
	return out, nil
}

func markClockFired(w *Widget, at time.Time) {
	cl := w.Content.Clock
	cl.Fired = true
	cl.Running = false
	cl.StartedAt = 0
	if cl.Mode == ClockTimer && cl.DurationSec > 0 {
		cl.ElapsedMs = int64(cl.DurationSec) * 1000
	}
	addVersion(w, Model, "fired", at)
}

// FireClock atomically marks a due clock widget as fired and reports whether this call triggered it.
// Repeated calls on an already-fired widget return firedNow=false so notifications are sent strictly once.
func (s *Store) FireClock(chat, id string, now time.Time) (Widget, bool, error) {
	return s.fireClock(chat, id, now, false)
}

func (s *Store) fireClock(chat, id string, now time.Time, denyLocal bool) (Widget, bool, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	f, err := s.load(chat)
	if err != nil {
		return Widget{}, false, err
	}
	i, err := s.index(f, id)
	if err != nil || f.Widgets[i].Deleted || (denyLocal && f.Widgets[i].Content.Local) {
		return Widget{}, false, ErrNotFound
	}
	w := &f.Widgets[i]
	if w.Type != Clock || w.Content.Clock == nil {
		return Widget{}, false, ErrInvalid
	}
	cl := w.Content.Clock
	if cl.Fired || cl.TargetAt <= 0 || now.UnixMilli()+clockFireGraceMs < cl.TargetAt {
		return w.View(), false, nil
	}
	markClockFired(w, s.now())
	if err := s.save(chat, f); err != nil {
		return Widget{}, false, err
	}
	return w.View(), true, nil
}

func (s *Store) indexArmedClocksLocked() {
	entries, err := os.ReadDir(s.dir)
	if err != nil {
		return
	}
	for _, entry := range entries {
		name := entry.Name()
		if entry.IsDir() || !strings.HasSuffix(name, ".json") {
			continue
		}
		cid := strings.TrimSuffix(name, ".json")
		if !chatID.MatchString(cid) {
			continue
		}
		if f, err := s.load(cid); err == nil {
			s.syncArmedClocksLocked(cid, f)
		}
	}
}

func (s *Store) clearArmedClocksForChatLocked(cid string) {
	for k := range s.armedClocks {
		if k.chat == cid {
			delete(s.armedClocks, k)
		}
	}
}

func (s *Store) syncArmedClocksLocked(cid string, f file) {
	if s.armedClocks == nil {
		s.armedClocks = map[clockKey]int64{}
	}
	s.clearArmedClocksForChatLocked(cid)
	for _, w := range f.Widgets {
		if w.Deleted || w.Type != Clock || w.Content.Clock == nil {
			continue
		}
		cl := w.Content.Clock
		if cl.Running && !cl.Fired && cl.TargetAt > 0 {
			s.armedClocks[clockKey{chat: cid, widget: w.ID}] = cl.TargetAt
		}
	}
}

// FireDueClocks checks the in-memory armed clock index (zero disk I/O when idle)
// and atomically marks every due running clock widget as fired.
func (s *Store) FireDueClocks(now time.Time) ([]DueClock, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if len(s.armedClocks) == 0 {
		return nil, nil
	}
	nowMs := now.UnixMilli()
	var dueChats []string
	seen := map[string]bool{}
	for k, targetAt := range s.armedClocks {
		if nowMs >= targetAt && !seen[k.chat] {
			seen[k.chat] = true
			dueChats = append(dueChats, k.chat)
		}
	}
	if len(dueChats) == 0 {
		return nil, nil
	}
	var due []DueClock
	for _, cid := range dueChats {
		due = append(due, s.fireDueChatLocked(cid, nowMs)...)
	}
	return due, nil
}

func (s *Store) fireDueChatLocked(cid string, nowMs int64) []DueClock {
	f, err := s.load(cid)
	if err != nil {
		return nil
	}
	var fired []DueClock
	for i := range f.Widgets {
		w := &f.Widgets[i]
		if w.Deleted || w.Type != Clock || w.Content.Clock == nil {
			continue
		}
		cl := w.Content.Clock
		if !cl.Running || cl.Fired || cl.TargetAt <= 0 || nowMs < cl.TargetAt {
			continue
		}
		markClockFired(w, s.now())
		fired = append(fired, DueClock{ChatID: cid, Widget: w.View()})
	}
	if len(fired) == 0 {
		return nil
	}
	if err := s.save(cid, f); err != nil {
		return nil
	}
	return fired
}
