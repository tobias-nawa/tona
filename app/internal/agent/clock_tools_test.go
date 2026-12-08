// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package agent

import (
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/tobias-nawa/tona/app/internal/canvas"
)

func setupClockToolTest(t *testing.T) (*Canvas, *canvas.Store, time.Time) {
	t.Helper()
	st, err := canvas.Open(filepath.Join(t.TempDir(), "canvas"), func(string, string) bool { return false })
	if err != nil {
		t.Fatal(err)
	}
	loc := time.FixedZone("CET", 3600)
	fixed := time.Date(2026, 12, 8, 15, 0, 0, 0, loc)
	prevNow := nowFunc
	nowFunc = func() time.Time { return fixed }
	t.Cleanup(func() { nowFunc = prevNow })
	return &Canvas{Store: st, Chat: strings.Repeat("ef", 16)}, st, fixed
}

func TestAddClockBlockTimerAutostart(t *testing.T) {
	c, st, fixed := setupClockToolTest(t)
	res := c.Call("add_clock_block", `{"title":"Pasta timer","mode":"timer","duration_seconds":600,"message":"Pasta ready"}`)
	if res.Failed || !res.Changed {
		t.Fatalf("timer failed: %+v", res)
	}
	blocks, err := st.List(c.Chat)
	if err != nil || len(blocks) != 1 {
		t.Fatalf("expected 1 timer block, got %d (%v)", len(blocks), err)
	}
	t1 := blocks[0].Content.Clock
	if t1 == nil || !t1.Running || t1.StartedAt != fixed.UnixMilli() || t1.TargetAt != fixed.Add(10*time.Minute).UnixMilli() {
		t.Errorf("running timer mismatch: %+v", t1)
	}
	if t1.Message != "Pasta ready" {
		t.Errorf("timer message = %q", t1.Message)
	}
}

func TestAddClockBlockTimerStopped(t *testing.T) {
	c, st, _ := setupClockToolTest(t)
	res := c.Call("add_clock_block", `{"title":"Tea","mode":"timer","duration_seconds":180,"autostart":false}`)
	if res.Failed || !res.Changed {
		t.Fatalf("stopped timer failed: %+v", res)
	}
	blocks, err := st.List(c.Chat)
	if err != nil || len(blocks) != 1 {
		t.Fatalf("expected 1 timer block, got %d (%v)", len(blocks), err)
	}
	t2 := blocks[0].Content.Clock
	if t2 == nil || t2.Running || t2.TargetAt != 0 || t2.DurationSec != 180 {
		t.Errorf("stopped timer mismatch: %+v", t2)
	}
}

func TestAddClockBlockStopwatchAndAlarmTools(t *testing.T) {
	c, st, fixed := setupClockToolTest(t)
	res := c.Call("add_clock_block", `{"title":"Lap tracker","mode":"stopwatch"}`)
	if res.Failed || !res.Changed {
		t.Fatalf("stopwatch failed: %+v", res)
	}
	res2 := c.Call("add_clock_block", `{"title":"Morning call","mode":"alarm","alarm_time":"16:30","message":"Call with Ms. Huber"}`)
	if res2.Failed || !res2.Changed {
		t.Fatalf("alarm failed: %+v", res2)
	}
	blocks, err := st.List(c.Chat)
	if err != nil || len(blocks) != 2 {
		t.Fatalf("expected 2 blocks, got %d (%v)", len(blocks), err)
	}
	sw := blocks[0].Content.Clock
	if sw == nil || sw.Mode != canvas.ClockStopwatch || sw.Running {
		t.Errorf("stopwatch mismatch: %+v", sw)
	}
	al := blocks[1].Content.Clock
	wantAlarm := time.Date(2026, 12, 8, 16, 30, 0, 0, fixed.Location()).UnixMilli()
	if al == nil || !al.Running || al.AlarmTime != "16:30" || al.TargetAt != wantAlarm {
		t.Errorf("alarm mismatch: %+v", al)
	}
}

func TestAddClockBlockToolErrors(t *testing.T) {
	st, err := canvas.Open(filepath.Join(t.TempDir(), "canvas"), func(string, string) bool { return false })
	if err != nil {
		t.Fatal(err)
	}
	c := &Canvas{Store: st, Chat: strings.Repeat("12", 16)}
	for _, raw := range []string{
		`{bad`,
		`{"title":"X","mode":"invalid"}`,
		`{"title":"X","mode":"timer"}`,
		`{"title":"X","mode":"alarm","alarm_time":"99:00"}`,
		`{"title":"","mode":"stopwatch"}`,
	} {
		if res := c.Call("add_clock_block", raw); !res.Failed {
			t.Errorf("expected failure for %s, got %+v", raw, res)
		}
	}
}
