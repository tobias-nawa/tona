// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package agent

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"
	"time"

	"github.com/tobias-nawa/tona/app/internal/canvas"
	"github.com/tobias-nawa/tona/app/internal/engine"
	"github.com/tobias-nawa/tona/app/internal/websearch"
)

func (c *Canvas) registerClockTools(reg *ToolRegistry) {
	reg.MustRegisterFunc(currentTimeTool(), func(ctx context.Context, _ json.RawMessage, _ EmitFunc) Result {
		if errRes := canceledResult(ctx); errRes != nil {
			return *errRes
		}
		return c.callCurrentTime()
	})
	reg.MustRegisterFunc(clockTool(), func(ctx context.Context, raw json.RawMessage, _ EmitFunc) Result {
		if errRes := canceledResult(ctx); errRes != nil {
			return *errRes
		}
		return c.addClock(ctx, string(raw))
	})
}

type clockArgs struct {
	Title           string `json:"title"`
	Mode            string `json:"mode"`
	DurationSeconds int    `json:"duration_seconds"`
	AlarmTime       string `json:"alarm_time"`
	Message         string `json:"message"`
	Autostart       *bool  `json:"autostart"`
	After           string `json:"after"`
}

type currentTimeOutput struct {
	Time24h   string `json:"time_24h"`
	Time12h   string `json:"time_12h"`
	TimeFull  string `json:"time_full"`
	Weekday   string `json:"weekday"`
	Date      string `json:"date"`
	Timezone  string `json:"timezone"`
	UTCOffset string `json:"utc_offset"`
}

func currentTimeTool() engine.Tool {
	return tool(
		"get_current_time",
		"Return the current local time, weekday, date, and timezone.",
		`{"type":"object","properties":{},"required":[]}`,
	)
}

func (c *Canvas) callCurrentTime() Result {
	now := nowFunc()
	tz, _ := now.Zone()
	if strings.TrimSpace(tz) == "" {
		tz = now.Format("MST")
	}
	payload := currentTimeOutput{
		Time24h:   now.Format("15:04"),
		Time12h:   now.Format("3:04 PM"),
		TimeFull:  now.Format("15:04:05"),
		Weekday:   now.Weekday().String(),
		Date:      now.Format("2006-01-02"),
		Timezone:  tz,
		UTCOffset: now.Format("-07:00"),
	}
	raw, _ := json.Marshal(payload)
	return Result{
		Text:    string(raw),
		Summary: fmt.Sprintf("Checked current time (%s %s)", payload.Time24h, tz),
		Changed: false,
	}
}

func clockTool() engine.Tool {
	return tool(
		"add_clock_widget",
		"Add a clock widget (timer, stopwatch, or alarm) to the canvas.",
		`{"type":"object","properties":{`+
			`"title":{"type":"string"},`+
			`"mode":{"type":"string","enum":["timer","stopwatch","alarm"]},`+
			`"duration_seconds":{"type":"integer"},`+
			`"alarm_time":{"type":"string","description":"24h HH:MM"},`+
			`"message":{"type":"string"},`+
			`"autostart":{"type":"boolean"},`+
			`"after":{"type":"string"}`+
			`},"required":["title","mode"]}`,
	)
}

func (c *Canvas) addClock(ctx context.Context, raw string) Result {
	var a clockArgs
	if len(raw) > canvas.MaxFileBytes || json.Unmarshal([]byte(raw), &a) != nil {
		return fail("Unreadable arguments for add_clock_widget", "Pass a valid JSON object with title and mode.")
	}
	cl, errMsg := buildClockState(a, nowFunc())
	if errMsg != "" {
		return fail("Adding clock failed: "+errMsg, "Error: "+errMsg)
	}
	isLocal := websearch.LocalScopeFromContext(ctx)
	w, err := c.Store.Add(c.Chat, canvas.Model, canvas.Clock, a.Title, canvas.Content{Clock: cl, Local: isLocal}, a.After)
	if err != nil {
		return canvasProblem("Adding clock", err)
	}
	return Result{
		Text:    "Added clock widget " + w.ID,
		Summary: fmt.Sprintf("Added clock %q to the canvas", w.Title),
		Changed: true,
		Local:   isLocal,
	}
}

func buildClockState(a clockArgs, now time.Time) (*canvas.ClockState, string) {
	mode := strings.ToLower(strings.TrimSpace(a.Mode))
	nowMs := now.UnixMilli()
	switch mode {
	case canvas.ClockTimer:
		return buildTimerState(a, nowMs)
	case canvas.ClockStopwatch:
		return buildStopwatchState(a, nowMs)
	case canvas.ClockAlarm:
		return buildAlarmState(a, now)
	default:
		return nil, `mode must be "timer", "stopwatch", or "alarm"`
	}
}

func buildTimerState(a clockArgs, nowMs int64) (*canvas.ClockState, string) {
	if a.DurationSeconds < 1 || a.DurationSeconds > canvas.MaxClockDurationSec {
		return nil, "timer mode requires duration_seconds between 1 and 86400"
	}
	auto := a.Autostart == nil || *a.Autostart
	cl := &canvas.ClockState{
		Mode:        canvas.ClockTimer,
		DurationSec: a.DurationSeconds,
		Message:     a.Message,
	}
	if auto {
		cl.Running = true
		cl.StartedAt = nowMs
		cl.TargetAt = nowMs + int64(a.DurationSeconds)*1000
	}
	return cl, ""
}

func buildStopwatchState(a clockArgs, nowMs int64) (*canvas.ClockState, string) {
	auto := a.Autostart != nil && *a.Autostart
	cl := &canvas.ClockState{
		Mode:    canvas.ClockStopwatch,
		Message: a.Message,
	}
	if auto {
		cl.Running = true
		cl.StartedAt = nowMs
	}
	return cl, ""
}

func buildAlarmState(a clockArgs, now time.Time) (*canvas.ClockState, string) {
	norm, err := canvas.NormalizeAlarmTime(a.AlarmTime)
	if err != nil {
		return nil, "alarm mode requires alarm_time in 24h HH:MM format"
	}
	auto := a.Autostart == nil || *a.Autostart
	cl := &canvas.ClockState{
		Mode:      canvas.ClockAlarm,
		AlarmTime: norm,
		Message:   a.Message,
	}
	if auto {
		targetAt, err := canvas.NextAlarmAt(norm, now)
		if err != nil {
			return nil, "alarm mode requires alarm_time in 24h HH:MM format"
		}
		cl.Running = true
		cl.StartedAt = now.UnixMilli()
		cl.TargetAt = targetAt
	}
	return cl, ""
}
