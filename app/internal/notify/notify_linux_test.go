// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
//go:build linux

package notify

import (
	"context"
	"errors"
	"os"
	"strings"
	"testing"
)

func TestLinuxGDBusNotifyAndActionParsing(t *testing.T) {
	var calledName string
	var calledArgs []string
	var gotAction ActionEvent

	n := &linuxNotifier{
		appName: "Tona",
		onAction: func(ev ActionEvent) {
			gotAction = ev
		},
		run: func(_ context.Context, name string, args ...string) ([]byte, error) {
			calledName = name
			calledArgs = args
			return []byte("(uint32 42,)\n"), nil
		},
		lookPath: func(bin string) (string, error) {
			if bin == "gdbus" {
				return "/usr/bin/gdbus", nil
			}
			return "", errors.New("not found")
		},
		getenv: func(k string) string {
			if k == "DBUS_SESSION_BUS_ADDRESS" {
				return "unix:path=/run/user/1000/bus"
			}
			return ""
		},
		statPath:   os.Stat,
		pending:    map[string][]string{},
		monStarted: true, // prevent spawning real gdbus monitor in unit test
	}
	defer n.Close()

	if !n.Available() || n.Platform() != "linux-dbus" {
		t.Fatal("expected linux notifier to report available")
	}
	notif, _ := Coalesce([]DueItem{{ID: "item1", Title: "Standup"}})
	id, err := n.Send(context.Background(), notif)
	if err != nil || id != "42" {
		t.Fatalf("Send returned id=%q err=%v", id, err)
	}
	if calledName != "gdbus" || !strings.Contains(strings.Join(calledArgs, " "), "org.freedesktop.Notifications.Notify") {
		t.Fatalf("unexpected gdbus call: %s %v", calledName, calledArgs)
	}

	// Simulate ActionInvoked signal line
	pid, act, ok := parseActionInvokedLine("/org/freedesktop/Notifications: org.freedesktop.Notifications.ActionInvoked (uint32 42, 'done')")
	if !ok || pid != "42" || act != "done" {
		t.Fatalf("failed to parse ActionInvoked: ok=%v id=%q act=%q", ok, pid, act)
	}
	n.dispatchAction(pid, act)
	if gotAction.Action != ActionDone || len(gotAction.ItemIDs) != 1 || gotAction.ItemIDs[0] != "item1" {
		t.Fatalf("unexpected dispatched action: %+v", gotAction)
	}
}

func TestLinuxNotifySendFallbackAndHeadless(t *testing.T) {
	// Headless returns ErrUnavailable cleanly without crashing
	headless := &linuxNotifier{
		appName:  "Tona",
		lookPath: func(string) (string, error) { return "/usr/bin/gdbus", nil },
		getenv:   func(string) string { return "" },
		statPath: func(string) (os.FileInfo, error) { return nil, os.ErrNotExist },
		pending:  map[string][]string{},
	}
	if headless.Available() {
		t.Fatal("headless session must not be available")
	}
	if _, err := headless.Send(context.Background(), Notification{Title: "Hi"}); !errors.Is(err, ErrUnavailable) {
		t.Fatalf("expected ErrUnavailable, got %v", err)
	}

	// Fallback to notify-send when gdbus is missing
	var called string
	fb := &linuxNotifier{
		appName: "Tona",
		run: func(_ context.Context, name string, _ ...string) ([]byte, error) {
			called = name
			return nil, nil
		},
		lookPath: func(bin string) (string, error) {
			if bin == "notify-send" {
				return "/usr/bin/notify-send", nil
			}
			return "", errors.New("missing")
		},
		getenv: func(k string) string {
			if k == "DBUS_SESSION_BUS_ADDRESS" {
				return "unix:path=/run/user/1000/bus"
			}
			return ""
		},
		statPath: os.Stat,
		pending:  map[string][]string{},
	}
	if !fb.Available() {
		t.Fatal("expected fallback notify-send to be available")
	}
	if _, err := fb.Send(context.Background(), Notification{Title: "Ping", Body: "Body"}); err != nil || called != "notify-send" {
		t.Fatalf("expected notify-send fallback, called=%q err=%v", called, err)
	}
}

func TestLinuxTrayProbe(t *testing.T) {
	// Available when StatusNotifierWatcher reports true
	tr := &linuxTray{
		run: func(_ context.Context, _ string, _ ...string) ([]byte, error) {
			return []byte("(<true>,)\n"), nil
		},
		lookPath: func(string) (string, error) { return "/usr/bin/gdbus", nil },
		getenv: func(k string) string {
			if k == "DBUS_SESSION_BUS_ADDRESS" {
				return "unix:path=/bus"
			}
			return ""
		},
		statPath: os.Stat,
	}
	_ = tr.Start(context.Background())
	if !tr.Available() || tr.Backend() != "status-notifier-item" {
		t.Fatalf("expected SNI tray available, got avail=%v backend=%q", tr.Available(), tr.Backend())
	}
	tr.SetStatus(TrayStatus{Running: true, DueCount: 1})
	_ = tr.Close()

	// Gracefully unavailable when headless
	hl := &linuxTray{
		lookPath: func(string) (string, error) { return "/usr/bin/gdbus", nil },
		getenv:   func(string) string { return "" },
		statPath: func(string) (os.FileInfo, error) { return nil, os.ErrNotExist },
	}
	_ = hl.Start(context.Background())
	if hl.Available() || hl.Backend() != "none" {
		t.Fatal("expected headless tray unavailable")
	}
}
