// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package agent

import (
	"encoding/json"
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

func TestAddClockWidgetTimerAutostart(t *testing.T) {
	c, st, fixed := setupClockToolTest(t)
	res := c.Call("add_clock_widget", `{"title":"Pasta timer","mode":"timer","duration_seconds":600,"message":"Pasta ready"}`)
	if res.Failed || !res.Changed {
		t.Fatalf("timer failed: %+v", res)
	}
	widgets, err := st.List(c.Chat)
	if err != nil || len(widgets) != 1 {
		t.Fatalf("expected 1 timer widget, got %d (%v)", len(widgets), err)
	}
	t1 := widgets[0].Content.Clock
	if t1 == nil || !t1.Running || t1.StartedAt != fixed.UnixMilli() || t1.TargetAt != fixed.Add(10*time.Minute).UnixMilli() {
		t.Errorf("running timer mismatch: %+v", t1)
	}
	if t1.Message != "Pasta ready" {
		t.Errorf("timer message = %q", t1.Message)
	}
}

func TestAddClockWidgetTimerStopped(t *testing.T) {
	c, st, _ := setupClockToolTest(t)
	res := c.Call("add_clock_widget", `{"title":"Tea","mode":"timer","duration_seconds":180,"autostart":false}`)
	if res.Failed || !res.Changed {
		t.Fatalf("stopped timer failed: %+v", res)
	}
	widgets, err := st.List(c.Chat)
	if err != nil || len(widgets) != 1 {
		t.Fatalf("expected 1 timer widget, got %d (%v)", len(widgets), err)
	}
	t2 := widgets[0].Content.Clock
	if t2 == nil || t2.Running || t2.TargetAt != 0 || t2.DurationSec != 180 {
		t.Errorf("stopped timer mismatch: %+v", t2)
	}
}

func TestAddClockWidgetStopwatchAndAlarmTools(t *testing.T) {
	c, st, fixed := setupClockToolTest(t)
	res := c.Call("add_clock_widget", `{"title":"Lap tracker","mode":"stopwatch"}`)
	if res.Failed || !res.Changed {
		t.Fatalf("stopwatch failed: %+v", res)
	}
	res2 := c.Call("add_clock_widget", `{"title":"Morning call","mode":"alarm","alarm_time":"16:30","message":"Call with Ms. Huber"}`)
	if res2.Failed || !res2.Changed {
		t.Fatalf("alarm failed: %+v", res2)
	}
	widgets, err := st.List(c.Chat)
	if err != nil || len(widgets) != 2 {
		t.Fatalf("expected 2 widgets, got %d (%v)", len(widgets), err)
	}
	sw := widgets[0].Content.Clock
	if sw == nil || sw.Mode != canvas.ClockStopwatch || sw.Running {
		t.Errorf("stopwatch mismatch: %+v", sw)
	}
	al := widgets[1].Content.Clock
	wantAlarm := time.Date(2026, 12, 8, 16, 30, 0, 0, fixed.Location()).UnixMilli()
	if al == nil || !al.Running || al.AlarmTime != "16:30" || al.TargetAt != wantAlarm {
		t.Errorf("alarm mismatch: %+v", al)
	}
}

func TestGetCurrentTimeTool(t *testing.T) {
	loc := time.FixedZone("CET", 3600)
	fixed := time.Date(2026, 12, 9, 14, 7, 26, 0, loc)
	prevNow := nowFunc
	nowFunc = func() time.Time { return fixed }
	t.Cleanup(func() { nowFunc = prevNow })

	c := &Canvas{}
	res := c.Call("get_current_time", `{}`)
	if res.Failed || res.Changed || res.HasChanged(DomainNote) {
		t.Fatalf("get_current_time unexpected flags: %+v", res)
	}
	var got currentTimeOutput
	if err := json.Unmarshal([]byte(res.Text), &got); err != nil {
		t.Fatalf("unmarshal get_current_time output %q: %v", res.Text, err)
	}
	want := currentTimeOutput{
		Time24h:   "14:07",
		Time12h:   "2:07 PM",
		TimeFull:  "14:07:26",
		Weekday:   "Wednesday",
		Date:      "2026-12-09",
		Timezone:  "CET",
		UTCOffset: "+01:00",
	}
	if got != want {
		t.Fatalf("get_current_time = %+v, want %+v", got, want)
	}
	if !strings.Contains(res.Summary, "14:07") || !strings.Contains(res.Summary, "CET") {
		t.Errorf("unexpected summary: %q", res.Summary)
	}
}

func TestAddClockWidgetToolErrors(t *testing.T) {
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
		if res := c.Call("add_clock_widget", raw); !res.Failed {
			t.Errorf("expected failure for %s, got %+v", raw, res)
		}
	}
}
