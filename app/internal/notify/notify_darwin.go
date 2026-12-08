// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
//go:build darwin

package notify

import (
	"context"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
)

type darwinNotifier struct {
	appName  string
	onAction ActionHandler
	run      CommandRunner
	lookPath func(string) (string, error)
	exePath  func() (string, error)
}

// NewOSNotifier creates the macOS notification notifier.
// When bundled inside a signed .app, macOS associates notifications with the bundle's UNUserNotificationCenter
// identity; in unsigned CLI runs, argv-safe osascript delivers native Notification Center banners cleanly.
func NewOSNotifier(appName string, onAction ActionHandler) Notifier {
	if appName == "" {
		appName = "Tona"
	}
	return &darwinNotifier{
		appName:  appName,
		onAction: onAction,
		run:      defaultCommandRunner,
		lookPath: exec.LookPath,
		exePath:  os.Executable,
	}
}

func (d *darwinNotifier) Platform() string {
	if p, err := d.exePath(); err == nil && isDarwinAppBundle(p) {
		return "darwin-bundle"
	}
	return "darwin-osascript"
}

func (d *darwinNotifier) Available() bool {
	_, err := d.lookPath("osascript")
	return err == nil
}

func (d *darwinNotifier) Send(ctx context.Context, n Notification) (string, error) {
	if !d.Available() {
		return "", ErrUnavailable
	}
	args := BuildOSAScriptArgs(d.appName, n)
	if _, err := d.run(ctx, "osascript", args...); err != nil {
		return "", fmt.Errorf("osascript notification: %w", err)
	}
	return "darwin-nc", nil
}

func (d *darwinNotifier) Close() error { return nil }

func isDarwinAppBundle(exePath string) bool {
	clean := filepath.Clean(exePath)
	return strings.Contains(clean, ".app/Contents/MacOS/")
}
