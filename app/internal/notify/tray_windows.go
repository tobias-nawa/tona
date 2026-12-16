// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
//go:build windows

package notify

import (
	"context"
	"os"
	"sync"
	"unsafe"

	"golang.org/x/sys/windows"
)

var (
	kernel32DLL              = windows.NewLazySystemDLL("kernel32.dll")
	procGetCurrentProcessID  = kernel32DLL.NewProc("GetCurrentProcessId")
	procProcessIDToSessionID = kernel32DLL.NewProc("ProcessIdToSessionId")
)

type windowsTray struct {
	getSessionID func() (uint32, bool)
	getenv       func(string) string
	mu           sync.RWMutex
	available    bool
	status       TrayStatus
}

// NewOSTray checks interactive Windows desktop session availability (gracefully no-ops in headless/service sessions).
func NewOSTray() Tray {
	return &windowsTray{
		getSessionID: currentWindowsSessionID,
		getenv:       os.Getenv,
	}
}

func (t *windowsTray) Start(_ context.Context) error {
	var sid uint32
	var ok bool
	if t.getSessionID != nil {
		sid, ok = t.getSessionID()
	}
	var sessionName string
	if t.getenv != nil {
		sessionName = t.getenv("SESSIONNAME")
	}
	t.mu.Lock()
	t.available = isInteractiveWindowsSession(sid, ok, sessionName)
	t.mu.Unlock()
	return nil
}

func currentWindowsSessionID() (uint32, bool) {
	if err := procGetCurrentProcessID.Find(); err != nil {
		return 0, false
	}
	if err := procProcessIDToSessionID.Find(); err != nil {
		return 0, false
	}
	pid, _, _ := procGetCurrentProcessID.Call()
	var sessionID uint32
	r1, _, _ := procProcessIDToSessionID.Call(pid, uintptr(unsafe.Pointer(&sessionID)))
	if r1 == 0 {
		return 0, false
	}
	return sessionID, true
}

func (t *windowsTray) SetStatus(status TrayStatus) {
	t.mu.Lock()
	t.status = status
	t.mu.Unlock()
}

func (t *windowsTray) Available() bool {
	t.mu.RLock()
	defer t.mu.RUnlock()
	return t.available
}

func (t *windowsTray) Backend() string {
	if t.Available() {
		return "windows-tray"
	}
	return "none"
}

func (t *windowsTray) Close() error { return nil }
