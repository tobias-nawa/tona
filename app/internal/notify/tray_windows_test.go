// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
//go:build windows

package notify

import (
	"context"
	"testing"
)

func TestWindowsTraySessionDetection(t *testing.T) {
	win11Interactive := &windowsTray{
		getSessionID: func() (uint32, bool) { return 1, true },
		getenv:       func(string) string { return "" },
	}
	if err := win11Interactive.Start(context.Background()); err != nil {
		t.Fatalf("Start: %v", err)
	}
	if !win11Interactive.Available() || win11Interactive.Backend() != "windows-tray" {
		t.Fatalf("expected interactive Session 1 tray available even with empty SESSIONNAME")
	}

	serviceSession := &windowsTray{
		getSessionID: func() (uint32, bool) { return 0, true },
		getenv:       func(string) string { return "Console" },
	}
	_ = serviceSession.Start(context.Background())
	if serviceSession.Available() || serviceSession.Backend() != "none" {
		t.Fatalf("expected Session 0 service tray unavailable")
	}

	fallbackConsole := &windowsTray{
		getSessionID: func() (uint32, bool) { return 0, false },
		getenv:       func(string) string { return "Console" },
	}
	_ = fallbackConsole.Start(context.Background())
	if !fallbackConsole.Available() {
		t.Fatalf("expected fallback Console SESSIONNAME to report available")
	}

	fallbackServices := &windowsTray{
		getSessionID: func() (uint32, bool) { return 0, false },
		getenv:       func(string) string { return "Services" },
	}
	_ = fallbackServices.Start(context.Background())
	if fallbackServices.Available() {
		t.Fatalf("expected fallback Services SESSIONNAME to report unavailable")
	}
}
