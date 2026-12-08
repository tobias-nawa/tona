// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package agent

import (
	"encoding/json"
	"fmt"
	"strings"
	"time"

	"github.com/tobias-nawa/tona/app/internal/canvas"
	"github.com/tobias-nawa/tona/app/internal/engine"
)

type clockArgs struct {
	Title           string `json:"title"`
	Mode            string `json:"mode"`
	DurationSeconds int    `json:"duration_seconds"`
	AlarmTime       string `json:"alarm_time"`
	Message         string `json:"message"`
	Autostart       *bool  `json:"autostart"`
	After           string `json:"after"`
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

func (c *Canvas) addClock(raw string) Result {
	var a clockArgs
	if len(raw) > canvas.MaxFileBytes || json.Unmarshal([]byte(raw), &a) != nil {
		return fail("Unreadable arguments for add_clock_widget", "Pass a valid JSON object with title and mode.")
	}
	cl, errMsg := buildClockState(a, nowFunc())
	if errMsg != "" {
		return fail("Adding clock failed: "+errMsg, "Error: "+errMsg)
	}
	w, err := c.Store.Add(c.Chat, canvas.Model, canvas.Clock, a.Title, canvas.Content{Clock: cl}, a.After)
	if err != nil {
		return canvasProblem("Adding clock", err)
	}
	return Result{
		Text:    "Added clock widget " + w.ID,
		Summary: fmt.Sprintf("Added clock %q to the canvas", w.Title),
		Changed: true,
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
