// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
//go:build windows

package notify

import (
	"context"
	"os"
	"sync"
)

type windowsTray struct {
	getenv    func(string) string
	mu        sync.RWMutex
	available bool
	status    TrayStatus
}

// NewOSTray checks interactive Windows desktop session availability (gracefully no-ops in headless/service sessions).
func NewOSTray() Tray {
	return &windowsTray{getenv: os.Getenv}
}

func (t *windowsTray) Start(_ context.Context) error {
	session := t.getenv("SESSIONNAME")
	t.mu.Lock()
	t.available = session != "" && session != "Services"
	t.mu.Unlock()
	return nil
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
