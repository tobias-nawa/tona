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

func TestFormatGDBusNotifyArgs(t *testing.T) {
	n := Notification{
		Title:   `-1 Check C:\Users\alice\report.txt`,
		Body:    "Don't miss \"Q4\"\nLine 2\r\nLine 3",
		Actions: DefaultActions,
	}
	args := formatGDBusNotifyArgs("Tona's App", n)

	sepIdx := -1
	for i, a := range args {
		if a == "--" {
			sepIdx = i
			break
		}
	}
	if sepIdx != 8 {
		t.Fatalf("expected '--' option separator at index 8 (after --method), got %d in %#v", sepIdx, args)
	}
	if args[sepIdx-1] != "org.freedesktop.Notifications.Notify" {
		t.Fatalf("expected method name before '--', got %q", args[sepIdx-1])
	}

	pos := args[sepIdx+1:]
	if len(pos) != 8 {
		t.Fatalf("expected 8 positional Notify arguments after '--', got %d: %#v", len(pos), pos)
	}
	if pos[0] != `'Tona\'s App'` {
		t.Fatalf("unexpected quoted appName: %q", pos[0])
	}
	if pos[1] != "0" || pos[2] != "tona" {
		t.Fatalf("unexpected replaces_id/icon: %q %q", pos[1], pos[2])
	}
	wantTitle := `'-1 Check C:\\Users\\alice\\report.txt'`
	if pos[3] != wantTitle {
		t.Fatalf("title mismatch:\ngot:  %q\nwant: %q", pos[3], wantTitle)
	}
	wantBody := `'Don\'t miss "Q4"\nLine 2\r\nLine 3'`
	if pos[4] != wantBody {
		t.Fatalf("body mismatch:\ngot:  %q\nwant: %q", pos[4], wantBody)
	}
	if !strings.Contains(pos[5], `'open', 'Open'`) || !strings.Contains(pos[5], `'done', 'Done'`) {
		t.Fatalf("unexpected actions argument: %q", pos[5])
	}
	if pos[7] != "-1" {
		t.Fatalf("expected expire_timeout -1 after '--', got %q", pos[7])
	}

	emptyActions := formatGDBusNotifyArgs("Tona", Notification{Title: "Hi", Body: "Done"})
	if emptyActions[sepIdx+6] != "@as []" {
		t.Fatalf("expected empty actions '@as []', got %q", emptyActions[sepIdx+6])
	}
}

func TestFormatGDBusNotifyArgsEscapesMarkup(t *testing.T) {
	body := `Review <a href="https://evil.example">click</a> and <b>bold</b> & check`
	args := formatGDBusNotifyArgs("Tona", Notification{Title: "Alert", Body: body})
	gotBody := args[13]
	wantBody := `'Review &lt;a href="https://evil.example"&gt;click&lt;/a&gt; and &lt;b&gt;bold&lt;/b&gt; &amp; check'`
	if gotBody != wantBody {
		t.Fatalf("escaped body mismatch:\ngot:  %q\nwant: %q", gotBody, wantBody)
	}
	if strings.Contains(gotBody, "<a ") || strings.Contains(gotBody, "<b>") {
		t.Fatalf("unescaped markup remained in gdbus args: %q", gotBody)
	}

	var sentArgs []string
	fb := &linuxNotifier{
		appName: "Tona",
		run: func(_ context.Context, _ string, a ...string) ([]byte, error) {
			sentArgs = a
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
	if _, err := fb.Send(context.Background(), Notification{Title: "Alert", Body: body}); err != nil {
		t.Fatalf("notify-send fallback: %v", err)
	}
	if len(sentArgs) < 5 || sentArgs[4] != `Review &lt;a href="https://evil.example"&gt;click&lt;/a&gt; and &lt;b&gt;bold&lt;/b&gt; &amp; check` {
		t.Fatalf("notify-send body not escaped: %#v", sentArgs)
	}
}

func TestGVariantStringEscaping(t *testing.T) {
	cases := []struct {
		name string
		in   string
		want string
	}{
		{name: "plain", in: "Tona", want: `'Tona'`},
		{name: "empty", in: "", want: `''`},
		{name: "windows_path", in: `C:\Users\alice\docs\plan.md`, want: `'C:\\Users\\alice\\docs\\plan.md'`},
		{name: "quotes", in: `It's "ready"`, want: `'It\'s "ready"'`},
		{name: "newlines", in: "a\nb\r\nc\rd", want: `'a\nb\r\nc\rd'`},
		{name: "leading_dash", in: "-1 --flag", want: `'-1 --flag'`},
		{name: "control_chars", in: "ok\x00\x07!", want: `'ok!'`},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if got := gvariantString(tc.in); got != tc.want {
				t.Fatalf("gvariantString(%q) = %q, want %q", tc.in, got, tc.want)
			}
		})
	}
}

func TestParseActionInvokedLine(t *testing.T) {
	valid := []struct {
		line   string
		wantID string
		wantOp string
	}{
		{
			line:   "/org/freedesktop/Notifications: org.freedesktop.Notifications.ActionInvoked (uint32 42, 'done')",
			wantID: "42",
			wantOp: "done",
		},
		{
			line:   "/org/freedesktop/Notifications: org.freedesktop.Notifications.ActionInvoked (uint32 7, 'later')",
			wantID: "7",
			wantOp: "later",
		},
		{
			line:   "/org/freedesktop/Notifications: org.freedesktop.Notifications.ActionInvoked (uint32 108, 'open')",
			wantID: "108",
			wantOp: "open",
		},
	}
	for _, tc := range valid {
		id, act, ok := parseActionInvokedLine(tc.line)
		if !ok || id != tc.wantID || act != tc.wantOp {
			t.Fatalf("parseActionInvokedLine(%q) = (%q, %q, %v), want (%q, %q, true)",
				tc.line, id, act, ok, tc.wantID, tc.wantOp)
		}
	}

	ignored := []string{
		"/org/freedesktop/Notifications: org.freedesktop.Notifications.NotificationClosed (uint32 42, uint32 2)",
		"",
		"ActionInvoked (uint32 notanumber, 'open')",
	}
	for _, line := range ignored {
		if _, _, ok := parseActionInvokedLine(line); ok {
			t.Fatalf("expected line to be ignored: %q", line)
		}
	}
}
