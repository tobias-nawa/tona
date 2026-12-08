// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package notify

import (
	"context"
	"fmt"
	"strings"
)

// TrayStatus summarizes daemon state for an optional desktop status indicator / tray icon.
type TrayStatus struct {
	Running  bool   `json:"running"`
	DueCount int    `json:"due_count"`
	Paused   bool   `json:"paused"`
	Tooltip  string `json:"tooltip"`
}

// FormatTooltip builds a concise human-readable tooltip from daemon state.
func (s TrayStatus) FormatTooltip() string {
	if s.Tooltip != "" {
		return s.Tooltip
	}
	if s.Paused {
		return "Tona agent (notifications paused)"
	}
	if s.DueCount == 1 {
		return "Tona agent (1 item due)"
	}
	if s.DueCount > 1 {
		return fmt.Sprintf("Tona agent (%d items due)", s.DueCount)
	}
	return "Tona agent (running)"
}

// Tray is a zero-dependency opt-in desktop tray / menu bar status indicator.
// Implementations detect desktop support at Start and gracefully no-op on headless sessions.
type Tray interface {
	Start(ctx context.Context) error
	SetStatus(status TrayStatus)
	Available() bool
	Backend() string
	Close() error
}

// NoopTray is a safe fallback when tray icons are disabled (--no-tray) or unsupported.
type NoopTray struct{}

func (NoopTray) Start(context.Context) error { return nil }
func (NoopTray) SetStatus(TrayStatus)        {}
func (NoopTray) Available() bool             { return false }
func (NoopTray) Backend() string             { return "none" }
func (NoopTray) Close() error                { return nil }

// isInteractiveWindowsSession reports whether a Windows process runs in an interactive desktop session.
// Session 0 is reserved for non-interactive services; interactive desktop sessions (including Windows 11
// Session 1 where SESSIONNAME may be empty) have sessionID > 0. Falls back to SESSIONNAME if the Win32
// probe fails.
func isInteractiveWindowsSession(sessionID uint32, sessionOK bool, sessionName string) bool {
	if sessionOK {
		return sessionID != 0
	}
	name := strings.TrimSpace(sessionName)
	return name != "" && !strings.EqualFold(name, "Services")
}
