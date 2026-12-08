// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
//go:build darwin

package notify

import (
	"context"
	"os"
	"sync"
)

type darwinTray struct {
	exePath   func() (string, error)
	mu        sync.RWMutex
	available bool
	status    TrayStatus
}

// NewOSTray probes macOS app-bundle context for menu-bar indicator support (gracefully no-ops in headless CLI runs).
func NewOSTray() Tray {
	return &darwinTray{exePath: os.Executable}
}

func (t *darwinTray) Start(_ context.Context) error {
	p, err := t.exePath()
	t.mu.Lock()
	t.available = err == nil && isDarwinAppBundle(p)
	t.mu.Unlock()
	return nil
}

func (t *darwinTray) SetStatus(status TrayStatus) {
	t.mu.Lock()
	t.status = status
	t.mu.Unlock()
}

func (t *darwinTray) Available() bool {
	t.mu.RLock()
	defer t.mu.RUnlock()
	return t.available
}

func (t *darwinTray) Backend() string {
	if t.Available() {
		return "darwin-menubar"
	}
	return "none"
}

func (t *darwinTray) Close() error { return nil }
