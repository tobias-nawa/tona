// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
//go:build linux

package notify

import (
	"bufio"
	"context"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"sync"
)

var (
	gdbusUint32Re     = regexp.MustCompile(`uint32\s+(\d+)`)
	gdbusActionLineRe = regexp.MustCompile(`ActionInvoked\s*\(\s*uint32\s+(\d+)\s*,\s*'([^']+)'\s*\)`)
)

type linuxNotifier struct {
	appName    string
	onAction   ActionHandler
	run        CommandRunner
	lookPath   func(string) (string, error)
	getenv     func(string) string
	statPath   func(string) (os.FileInfo, error)
	mu         sync.Mutex
	pending    map[string][]string
	cancelMon  context.CancelFunc
	monStarted bool
}

// NewOSNotifier creates the Linux org.freedesktop.Notifications notifier (gdbus primary, notify-send fallback).
func NewOSNotifier(appName string, onAction ActionHandler) Notifier {
	if appName == "" {
		appName = "Tona"
	}
	return &linuxNotifier{
		appName:  appName,
		onAction: onAction,
		run:      defaultCommandRunner,
		lookPath: exec.LookPath,
		getenv:   os.Getenv,
		statPath: os.Stat,
		pending:  map[string][]string{},
	}
}

func (l *linuxNotifier) Platform() string { return "linux-dbus" }

func (l *linuxNotifier) hasDesktopSession() bool {
	if strings.TrimSpace(l.getenv("DBUS_SESSION_BUS_ADDRESS")) != "" {
		return true
	}
	if xdg := strings.TrimSpace(l.getenv("XDG_RUNTIME_DIR")); xdg != "" {
		if _, err := l.statPath(filepath.Join(xdg, "bus")); err == nil {
			return true
		}
	}
	return false
}

func (l *linuxNotifier) Available() bool {
	if !l.hasDesktopSession() {
		return false
	}
	if _, err := l.lookPath("gdbus"); err == nil {
		return true
	}
	_, err := l.lookPath("notify-send")
	return err == nil
}

func (l *linuxNotifier) Send(ctx context.Context, n Notification) (string, error) {
	if !l.hasDesktopSession() {
		return "", ErrUnavailable
	}
	if _, err := l.lookPath("gdbus"); err == nil {
		args := formatGDBusNotifyArgs(l.appName, n)
		out, err := l.run(ctx, "gdbus", args...)
		if err == nil {
			id := parseGDBusNotifyID(string(out))
			if id != "" && l.onAction != nil {
				l.trackPending(id, n.ItemIDs)
				l.ensureMonitor()
			}
			return id, nil
		}
	}
	if _, err := l.lookPath("notify-send"); err == nil {
		args := []string{"--app-name", l.appName, "--", n.Title, escapeNotifyBody(n.Body)}
		if _, err := l.run(ctx, "notify-send", args...); err != nil {
			return "", fmt.Errorf("notify-send: %w", err)
		}
		return "notify-send", nil
	}
	return "", ErrUnavailable
}

func (l *linuxNotifier) trackPending(id string, itemIDs []string) {
	l.mu.Lock()
	defer l.mu.Unlock()
	if len(l.pending) > 128 {
		clear(l.pending)
	}
	cp := make([]string, len(itemIDs))
	copy(cp, itemIDs)
	l.pending[id] = cp
}

func (l *linuxNotifier) ensureMonitor() {
	l.mu.Lock()
	if l.monStarted || l.onAction == nil {
		l.mu.Unlock()
		return
	}
	l.monStarted = true
	ctx, cancel := context.WithCancel(context.Background())
	l.cancelMon = cancel
	l.mu.Unlock()
	go l.monitorLoop(ctx)
}

func (l *linuxNotifier) monitorLoop(ctx context.Context) {
	cmd := exec.CommandContext(ctx, "gdbus", "monitor", "--session",
		"--dest", "org.freedesktop.Notifications",
		"--object-path", "/org/freedesktop/Notifications")
	stdout, err := cmd.StdoutPipe()
	if err != nil {
		return
	}
	if err := cmd.Start(); err != nil {
		return
	}
	sc := bufio.NewScanner(stdout)
	for sc.Scan() {
		id, action, ok := parseActionInvokedLine(sc.Text())
		if !ok {
			continue
		}
		l.dispatchAction(id, action)
	}
	_ = cmd.Wait()
}

func (l *linuxNotifier) dispatchAction(id, action string) {
	l.mu.Lock()
	items, ok := l.pending[id]
	delete(l.pending, id)
	cb := l.onAction
	l.mu.Unlock()
	if !ok || cb == nil {
		return
	}
	cb(ActionEvent{NotificationID: id, ItemIDs: items, Action: action})
}

func (l *linuxNotifier) Close() error {
	l.mu.Lock()
	cancel := l.cancelMon
	l.cancelMon = nil
	l.mu.Unlock()
	if cancel != nil {
		cancel()
	}
	return nil
}

func formatGDBusNotifyArgs(appName string, n Notification) []string {
	var actParts []string
	for _, a := range n.Actions {
		actParts = append(actParts, gvariantString(a.ID), gvariantString(a.Label))
	}
	actionsArg := "@as []"
	if len(actParts) > 0 {
		actionsArg = "[" + strings.Join(actParts, ", ") + "]"
	}
	// Separate gdbus options from positional D-Bus arguments with "--" so
	// negative expire timeouts (-1) and titles starting with "-" are not
	// parsed as CLI flags by GLib GOptionContext.
	return []string{
		"call", "--session",
		"--dest", "org.freedesktop.Notifications",
		"--object-path", "/org/freedesktop/Notifications",
		"--method", "org.freedesktop.Notifications.Notify",
		"--",
		gvariantString(appName), "0", "tona",
		gvariantString(n.Title), gvariantString(escapeNotifyBody(n.Body)),
		actionsArg, `{'urgency': <byte 1>}`, "-1",
	}
}

var pangoBodyEscaper = strings.NewReplacer(
	"&", "&amp;",
	"<", "&lt;",
	">", "&gt;",
)

// escapeNotifyBody neutralizes FreeDesktop Pango/HTML markup tags in notification bodies.
func escapeNotifyBody(body string) string {
	return pangoBodyEscaper.Replace(body)
}

func gvariantString(s string) string {
	repl := strings.NewReplacer(
		`\`, `\\`,
		`'`, `\'`,
		"\n", `\n`,
		"\r", `\r`,
	)
	return "'" + cleanControlChars(repl.Replace(s)) + "'"
}

func parseGDBusNotifyID(out string) string {
	m := gdbusUint32Re.FindStringSubmatch(out)
	if len(m) < 2 {
		return ""
	}
	if _, err := strconv.ParseUint(m[1], 10, 32); err != nil {
		return ""
	}
	return m[1]
}

func parseActionInvokedLine(line string) (id, action string, ok bool) {
	m := gdbusActionLineRe.FindStringSubmatch(line)
	if len(m) < 3 {
		return "", "", false
	}
	return m[1], m[2], true
}
