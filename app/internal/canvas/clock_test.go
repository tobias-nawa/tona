// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package canvas

import (
	"errors"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

func TestClockWidgetValidationAndPersistence(t *testing.T) {
	dir := filepath.Join(t.TempDir(), "canvas")
	s, err := Open(dir, func(string, string) bool { return false })
	if err != nil {
		t.Fatal(err)
	}
	now := time.Date(2026, 12, 8, 14, 0, 0, 0, time.UTC)
	nowMs := now.UnixMilli()

	timer, err := s.Add(chat, You, Clock, "Pasta", Content{Clock: &ClockState{
		Mode: ClockTimer, DurationSec: 600, Message: "Pasta ready",
		Running: true, StartedAt: nowMs, TargetAt: nowMs + 600_000,
	}}, "")
	if err != nil {
		t.Fatalf("add timer: %v", err)
	}
	sw, err := s.Add(chat, You, Clock, "Sprint", Content{Clock: &ClockState{
		Mode: ClockStopwatch, Running: false, ElapsedMs: 12400, Laps: []int64{4200, 12400},
	}}, "")
	if err != nil {
		t.Fatalf("add stopwatch: %v", err)
	}
	alarm, err := s.Add(chat, Model, Clock, "Call", Content{Clock: &ClockState{
		Mode: ClockAlarm, AlarmTime: "7:05", Message: "Call with Ms. Huber",
		Running: true, StartedAt: nowMs, TargetAt: nowMs + 3600_000,
	}}, "")
	if err != nil {
		t.Fatalf("add alarm: %v", err)
	}
	if alarm.Content.Clock.AlarmTime != "07:05" {
		t.Errorf("alarm time not zero-padded: %q", alarm.Content.Clock.AlarmTime)
	}

	// Re-open store from disk to verify reload persistence.
	reopened, err := Open(dir, func(string, string) bool { return false })
	if err != nil {
		t.Fatal(err)
	}
	list, err := reopened.List(chat)
	if err != nil || len(list) != 3 {
		t.Fatalf("reopened list: %v %d", err, len(list))
	}
	assertReloadedClocks(t, list, [3]string{timer.ID, sw.ID, alarm.ID}, nowMs+600_000)
}

func assertReloadedClocks(t *testing.T, list []Widget, ids [3]string, wantTarget int64) {
	t.Helper()
	if list[0].ID != ids[0] || list[0].Content.Clock.TargetAt != wantTarget {
		t.Errorf("timer reload mismatch: %+v", list[0].Content.Clock)
	}
	if list[1].ID != ids[1] || len(list[1].Content.Clock.Laps) != 2 || list[1].Content.Clock.Laps[1] != 12400 {
		t.Errorf("stopwatch reload mismatch: %+v", list[1].Content.Clock)
	}
	if list[2].ID != ids[2] || list[2].Content.Clock.Message != "Call with Ms. Huber" {
		t.Errorf("alarm reload mismatch: %+v", list[2].Content.Clock)
	}
}

func TestClockInvalidInputsRefused(t *testing.T) {
	s, _ := open(t)
	nowMs := time.Now().UnixMilli()
	tooManyLaps := make([]int64, MaxClockLaps+1)
	cases := []struct {
		name string
		c    Content
	}{
		{"nil clock", Content{}},
		{"bad mode", Content{Clock: &ClockState{Mode: "egg"}}},
		{"timer zero duration", Content{Clock: &ClockState{Mode: ClockTimer, DurationSec: 0}}},
		{"timer over max", Content{Clock: &ClockState{Mode: ClockTimer, DurationSec: MaxClockDurationSec + 1}}},
		{"running timer no target", Content{Clock: &ClockState{Mode: ClockTimer, DurationSec: 60, Running: true}}},
		{"fired and running", Content{Clock: &ClockState{Mode: ClockTimer, DurationSec: 60, Running: true, Fired: true, TargetAt: nowMs}}},
		{"bad alarm time hour", Content{Clock: &ClockState{Mode: ClockAlarm, AlarmTime: "24:00"}}},
		{"bad alarm time min", Content{Clock: &ClockState{Mode: ClockAlarm, AlarmTime: "08:60"}}},
		{"bad alarm format", Content{Clock: &ClockState{Mode: ClockAlarm, AlarmTime: "8:5"}}},
		{"armed alarm empty time", Content{Clock: &ClockState{Mode: ClockAlarm, Running: true, TargetAt: nowMs}}},
		{"message over limit", Content{Clock: &ClockState{Mode: ClockTimer, DurationSec: 60, Message: strings.Repeat("a", MaxClockMessage+1)}}},
		{"too many laps", Content{Clock: &ClockState{Mode: ClockStopwatch, Laps: tooManyLaps}}},
		{"negative lap", Content{Clock: &ClockState{Mode: ClockStopwatch, Laps: []int64{-5}}}},
		{"negative elapsed", Content{Clock: &ClockState{Mode: ClockStopwatch, ElapsedMs: -1}}},
	}
	for _, tc := range cases {
		if _, err := s.Add(chat, You, Clock, tc.name, tc.c, ""); !errors.Is(err, ErrInvalid) {
			t.Errorf("%s: got %v, want ErrInvalid", tc.name, err)
		}
	}
}

func TestNextAlarmAtSameDayAndTomorrow(t *testing.T) {
	loc := time.FixedZone("CET", 3600)
	base := time.Date(2026, 12, 8, 15, 30, 0, 0, loc)
	todayMs, err := NextAlarmAt("16:45", base)
	if err != nil {
		t.Fatal(err)
	}
	wantToday := time.Date(2026, 12, 8, 16, 45, 0, 0, loc).UnixMilli()
	if todayMs != wantToday {
		t.Errorf("today alarm: got %d, want %d", todayMs, wantToday)
	}
	tomorrowMs, err := NextAlarmAt("07:00", base)
	if err != nil {
		t.Fatal(err)
	}
	wantTomorrow := time.Date(2026, 12, 9, 7, 0, 0, 0, loc).UnixMilli()
	if tomorrowMs != wantTomorrow {
		t.Errorf("tomorrow alarm: got %d, want %d", tomorrowMs, wantTomorrow)
	}
}

func TestFireClockIsStrictlyOnceUnderConcurrency(t *testing.T) {
	s, _ := open(t)
	now := time.Date(2026, 12, 8, 16, 0, 0, 0, time.UTC)
	target := now.Add(10 * time.Second)
	b, err := s.Add(chat, You, Clock, "Tea", Content{Clock: &ClockState{
		Mode: ClockTimer, DurationSec: 10, Message: "Tea is ready",
		Running: true, StartedAt: now.UnixMilli(), TargetAt: target.UnixMilli(),
	}}, "")
	if err != nil {
		t.Fatal(err)
	}
	// Premature fire (5 seconds early) does nothing.
	if _, fired, err := s.FireClock(chat, b.ID, now.Add(5*time.Second)); err != nil || fired {
		t.Fatalf("premature fire: fired=%v err=%v", fired, err)
	}
	// Concurrent fire calls at target time trigger strictly once.
	var firedCount atomic.Int32
	var wg sync.WaitGroup
	for range 8 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			_, fired, err := s.FireClock(chat, b.ID, target)
			if err != nil {
				t.Errorf("FireClock err: %v", err)
				return
			}
			if fired {
				firedCount.Add(1)
			}
		}()
	}
	wg.Wait()
	if got := firedCount.Load(); got != 1 {
		t.Fatalf("concurrent FireClock fired %d times, want 1", got)
	}
	got, err := s.Get(chat, b.ID)
	if err != nil {
		t.Fatal(err)
	}
	if !got.Content.Clock.Fired || got.Content.Clock.Running {
		t.Errorf("post-fire state: %+v", got.Content.Clock)
	}
}

func TestFireDueClocksScansMultipleChats(t *testing.T) {
	s, _ := open(t)
	chat2 := "fedcba9876543210fedcba9876543210"
	now := time.Date(2026, 12, 8, 16, 0, 0, 0, time.UTC)
	dueMs := now.Add(-1 * time.Second).UnixMilli()
	futureMs := now.Add(60 * time.Second).UnixMilli()

	// Due timer in chat 1
	b1, err := s.Add(chat, You, Clock, "Timer 1", Content{Clock: &ClockState{
		Mode: ClockTimer, DurationSec: 5, Running: true, StartedAt: dueMs - 5000, TargetAt: dueMs,
	}}, "")
	if err != nil {
		t.Fatal(err)
	}
	// Future timer in chat 1 (must not fire)
	if _, err := s.Add(chat, You, Clock, "Future", Content{Clock: &ClockState{
		Mode: ClockTimer, DurationSec: 60, Running: true, StartedAt: now.UnixMilli(), TargetAt: futureMs,
	}}, ""); err != nil {
		t.Fatal(err)
	}
	// Deleted due timer in chat 1 (must not fire)
	del, err := s.Add(chat, You, Clock, "Deleted", Content{Clock: &ClockState{
		Mode: ClockTimer, DurationSec: 5, Running: true, StartedAt: dueMs - 5000, TargetAt: dueMs,
	}}, "")
	if err != nil {
		t.Fatal(err)
	}
	if err := s.Delete(chat, del.ID, You); err != nil {
		t.Fatal(err)
	}
	// Due alarm in chat 2
	b2, err := s.Add(chat2, You, Clock, "Alarm 2", Content{Clock: &ClockState{
		Mode: ClockAlarm, AlarmTime: "15:59", Running: true, StartedAt: dueMs - 60_000, TargetAt: dueMs,
	}}, "")
	if err != nil {
		t.Fatal(err)
	}

	due, err := s.FireDueClocks(now)
	if err != nil {
		t.Fatal(err)
	}
	if len(due) != 2 {
		t.Fatalf("expected 2 due clocks, got %d: %+v", len(due), due)
	}
	ids := map[string]bool{due[0].Widget.ID: true, due[1].Widget.ID: true}
	if !ids[b1.ID] || !ids[b2.ID] {
		t.Errorf("wrong due widgets: %+v", due)
	}
	// Second scan must return zero (idempotent).
	again, err := s.FireDueClocks(now)
	if err != nil || len(again) != 0 {
		t.Fatalf("second scan: %d %v", len(again), err)
	}
}
