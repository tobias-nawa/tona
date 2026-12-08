// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
//go:build linux

package notify

import (
	"context"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync"
	"time"
)

type linuxTray struct {
	run      CommandRunner
	lookPath func(string) (string, error)
	getenv   func(string) string
	statPath func(string) (os.FileInfo, error)

	mu        sync.RWMutex
	available bool
	status    TrayStatus
}

// NewOSTray probes StatusNotifierItem (org.kde.StatusNotifierWatcher) on the Linux session D-Bus.
// Works cleanly on KDE Plasma 6 and GNOME with AppIndicator; gracefully degrades to unavailable on headless/plain GNOME.
func NewOSTray() Tray {
	return &linuxTray{
		run:      defaultCommandRunner,
		lookPath: exec.LookPath,
		getenv:   os.Getenv,
		statPath: os.Stat,
	}
}

func (t *linuxTray) Start(ctx context.Context) error {
	ok := t.probeStatusNotifier(ctx)
	t.mu.Lock()
	t.available = ok
	t.mu.Unlock()
	return nil
}

func (t *linuxTray) probeStatusNotifier(ctx context.Context) bool {
	hasBus := strings.TrimSpace(t.getenv("DBUS_SESSION_BUS_ADDRESS")) != ""
	if !hasBus {
		if xdg := strings.TrimSpace(t.getenv("XDG_RUNTIME_DIR")); xdg != "" {
			_, err := t.statPath(filepath.Join(xdg, "bus"))
			hasBus = err == nil
		}
	}
	if !hasBus {
		return false
	}
	if _, err := t.lookPath("gdbus"); err != nil {
		return false
	}
	probeCtx, cancel := context.WithTimeout(ctx, 2*time.Second)
	defer cancel()
	out, err := t.run(probeCtx, "gdbus", "call", "--session",
		"--dest", "org.kde.StatusNotifierWatcher",
		"--object-path", "/StatusNotifierWatcher",
		"--method", "org.freedesktop.DBus.Properties.Get",
		"org.kde.StatusNotifierWatcher", "IsStatusNotifierHostRegistered")
	return err == nil && strings.Contains(string(out), "true")
}

func (t *linuxTray) SetStatus(status TrayStatus) {
	t.mu.Lock()
	t.status = status
	t.mu.Unlock()
}

func (t *linuxTray) Available() bool {
	t.mu.RLock()
	defer t.mu.RUnlock()
	return t.available
}

func (t *linuxTray) Backend() string {
	if t.Available() {
		return "status-notifier-item"
	}
	return "none"
}

func (t *linuxTray) Close() error { return nil }
