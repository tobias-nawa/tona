// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package notify

import (
	"encoding/base64"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func TestQuietHoursWindow(t *testing.T) {
	at := func(h, m int) time.Time { return time.Date(2026, 12, 8, h, m, 0, 0, time.UTC) }
	overnight := QuietHours{Enabled: true, Start: "22:00", End: "07:00"}
	for _, tm := range []time.Time{at(22, 0), at(23, 30), at(0, 15), at(6, 59)} {
		if !overnight.Active(tm) {
			t.Fatalf("expected overnight active at %v", tm)
		}
	}
	for _, tm := range []time.Time{at(7, 0), at(12, 0), at(21, 59)} {
		if overnight.Active(tm) {
			t.Fatalf("expected overnight inactive at %v", tm)
		}
	}
	daytime := QuietHours{Enabled: true, Start: "12:30", End: "13:30"}
	if !daytime.Active(at(12, 30)) || daytime.Active(at(13, 30)) {
		t.Fatal("daytime quiet window mismatch")
	}
}

func TestQuietHoursValidation(t *testing.T) {
	at := time.Date(2026, 12, 8, 12, 0, 0, 0, time.UTC)
	if err := (QuietHours{Enabled: true, Start: "22:00", End: "07:00"}).Validate(); err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if (QuietHours{Enabled: false, Start: "00:00", End: "23:59"}).Active(at) {
		t.Fatal("disabled quiet hours must not be active")
	}
	if err := (QuietHours{Enabled: true, Start: "25:00", End: "07:00"}).Validate(); err == nil {
		t.Fatal("expected invalid start hour error")
	}
	if err := (QuietHours{Enabled: true, Start: "22:00", End: "07:99"}).Validate(); err == nil {
		t.Fatal("expected invalid end minute error")
	}
}

func TestPolicyPauseResumeAndPersistence(t *testing.T) {
	path := filepath.Join(t.TempDir(), "notify-policy.json")
	now := time.Date(2026, 12, 8, 10, 0, 0, 0, time.UTC)
	p, err := OpenPolicy(path)
	if err != nil {
		t.Fatalf("OpenPolicy: %v", err)
	}
	p.now = func() time.Time { return now }

	if sup, _ := p.Suppressed(now); sup {
		t.Fatal("default policy should not suppress")
	}
	if err := p.PauseFor(time.Hour); err != nil {
		t.Fatalf("PauseFor: %v", err)
	}
	if sup, why := p.Suppressed(now.Add(30 * time.Minute)); !sup || why != "paused" {
		t.Fatalf("expected paused suppression, got sup=%v why=%q", sup, why)
	}
	if sup, _ := p.Suppressed(now.Add(61 * time.Minute)); sup {
		t.Fatal("pause should expire after 1 hour")
	}
	if err := p.SetQuietHours(QuietHours{Enabled: true, Start: "22:00", End: "07:00"}); err != nil {
		t.Fatalf("SetQuietHours: %v", err)
	}

	// Reload from disk and confirm state persisted cleanly
	reloaded, err := OpenPolicy(path)
	if err != nil {
		t.Fatalf("reload OpenPolicy: %v", err)
	}
	snap := reloaded.Snapshot()
	if !snap.QuietHours.Enabled || snap.QuietHours.Start != "22:00" || snap.PausedUntil.IsZero() {
		t.Fatalf("persisted state mismatch: %+v", snap)
	}
	if err := reloaded.Resume(); err != nil {
		t.Fatalf("Resume: %v", err)
	}
	if sup, why := reloaded.Suppressed(time.Date(2026, 12, 8, 23, 0, 0, 0, time.UTC)); !sup || why != "quiet_hours" {
		t.Fatalf("expected quiet_hours suppression, got sup=%v why=%q", sup, why)
	}
}

func TestCoalesceSingleAndMultiple(t *testing.T) {
	if _, ok := Coalesce(nil); ok {
		t.Fatal("empty items must not produce notification")
	}
	one, ok := Coalesce([]DueItem{{ID: "a1", Title: "Pay invoice", Kind: "document"}})
	if !ok || one.Title != "Pay invoice" || !strings.Contains(one.Body, "Document deadline") || len(one.Actions) != 3 {
		t.Fatalf("unexpected single notification: %+v", one)
	}
	batch, ok := Coalesce([]DueItem{
		{ID: "a1", Title: "Pay invoice"},
		{ID: "a2", Title: "Team standup"},
		{ID: "a3", Title: "Review PR"},
	})
	if !ok || batch.Title != "3 items due" || batch.Body != "Pay invoice (+2 more)" || len(batch.ItemIDs) != 3 {
		t.Fatalf("unexpected batch notification: %+v", batch)
	}
}

func TestWindowsToastBuilder(t *testing.T) {
	n := Notification{
		Title:   `Invoice <Q4> & "Tax"`,
		Body:    "Due today's deadline",
		Actions: DefaultActions,
		ItemIDs: []string{"job1"},
	}
	xml := BuildWindowsToastXML(n)
	for _, want := range []string{
		"Invoice &lt;Q4&gt; &amp; &quot;Tax&quot;",
		"Due today&apos;s deadline",
		`arguments="tona:open:job1"`,
		`arguments="tona:later:job1"`,
		`arguments="tona:done:job1"`,
	} {
		if !strings.Contains(xml, want) {
			t.Fatalf("toast XML missing %q: %s", want, xml)
		}
	}
	encoded := EncodePowerShellUTF16LE("Write-Output 'hi'")
	raw, err := base64.StdEncoding.DecodeString(encoded)
	if err != nil || len(raw) != len("Write-Output 'hi'")*2 || raw[0] != 'W' || raw[1] != 0 {
		t.Fatalf("unexpected UTF-16LE encoding: %v len=%d", err, len(raw))
	}
}

func TestOSAScriptAndTooltipBuilders(t *testing.T) {
	n := Notification{Title: "Invoice", Body: "Due today"}
	osa := BuildOSAScriptArgs("Tona", n)
	if len(osa) != 6 || osa[2] != "--" || osa[3] != n.Title || osa[4] != n.Body {
		t.Fatalf("unexpected osascript args: %#v", osa)
	}
	if got := (TrayStatus{Running: true, DueCount: 2}).FormatTooltip(); got != "Tona agent (2 items due)" {
		t.Fatalf("unexpected tooltip: %q", got)
	}
	if got := (TrayStatus{Running: true, Paused: true}).FormatTooltip(); got != "Tona agent (notifications paused)" {
		t.Fatalf("unexpected paused tooltip: %q", got)
	}
}

func TestIsInteractiveWindowsSession(t *testing.T) {
	cases := []struct {
		name        string
		sessionID   uint32
		sessionOK   bool
		sessionName string
		want        bool
	}{
		{name: "win11_session1_empty_env", sessionID: 1, sessionOK: true, sessionName: "", want: true},
		{name: "rdp_session2", sessionID: 2, sessionOK: true, sessionName: "RDP-Tcp#1", want: true},
		{name: "service_session0", sessionID: 0, sessionOK: true, sessionName: "Services", want: false},
		{name: "service_session0_overrides_env", sessionID: 0, sessionOK: true, sessionName: "Console", want: false},
		{name: "fallback_console", sessionID: 0, sessionOK: false, sessionName: "Console", want: true},
		{name: "fallback_services", sessionID: 0, sessionOK: false, sessionName: "Services", want: false},
		{name: "fallback_services_case", sessionID: 0, sessionOK: false, sessionName: "services", want: false},
		{name: "fallback_empty", sessionID: 0, sessionOK: false, sessionName: "", want: false},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got := isInteractiveWindowsSession(tc.sessionID, tc.sessionOK, tc.sessionName)
			if got != tc.want {
				t.Fatalf("isInteractiveWindowsSession(%d, %v, %q) = %v, want %v",
					tc.sessionID, tc.sessionOK, tc.sessionName, got, tc.want)
			}
		})
	}
}

func TestNotifyPolicyVersioning(t *testing.T) {
	path := filepath.Join(t.TempDir(), "notify-policy.json")
	p, err := OpenPolicy(path)
	if err != nil {
		t.Fatalf("OpenPolicy: %v", err)
	}
	if err := p.SetQuietHours(QuietHours{Enabled: true, Start: "21:30", End: "06:30"}); err != nil {
		t.Fatalf("SetQuietHours: %v", err)
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	var disk map[string]any
	if err := json.Unmarshal(raw, &disk); err != nil {
		t.Fatalf("decode raw notify-policy.json: %v", err)
	}
	if disk["version"] != float64(1) {
		t.Fatalf("notify-policy.json version = %#v, want 1", disk["version"])
	}
	reloaded, err := OpenPolicy(path)
	if err != nil || reloaded.Snapshot().Version != 1 || reloaded.Snapshot().QuietHours.Start != "21:30" {
		t.Fatalf("OpenPolicy round-trip = (%+v, %v)", reloaded, err)
	}

	// Legacy v0 JSON without "version" succeeds as version 1.
	legacyJSON := `{"quiet_hours":{"enabled":true,"start":"23:00","end":"07:00"}}`
	if err := os.WriteFile(path, []byte(legacyJSON), 0o600); err != nil {
		t.Fatal(err)
	}
	legacy, err := OpenPolicy(path)
	if err != nil {
		t.Fatalf("OpenPolicy legacy: %v", err)
	}
	snap := legacy.Snapshot()
	if snap.Version != 1 || !snap.QuietHours.Enabled || snap.QuietHours.Start != "23:00" {
		t.Fatalf("legacy snapshot = %+v", snap)
	}

	// Explicit version 0, negative, future (> 1), and non-integer versions fail clearly.
	for _, tc := range []struct {
		name string
		raw  string
	}{
		{"version_2", `{"version":2,"quiet_hours":{"enabled":false,"start":"22:00","end":"07:00"}}`},
		{"version_0", `{"version":0,"quiet_hours":{"enabled":false,"start":"22:00","end":"07:00"}}`},
		{"version_negative", `{"version":-1,"quiet_hours":{"enabled":false,"start":"22:00","end":"07:00"}}`},
		{"version_string", `{"version":"1","quiet_hours":{"enabled":false,"start":"22:00","end":"07:00"}}`},
		{"version_float", `{"version":1.5,"quiet_hours":{"enabled":false,"start":"22:00","end":"07:00"}}`},
		{"version_bool", `{"version":true,"quiet_hours":{"enabled":false,"start":"22:00","end":"07:00"}}`},
		{"version_null", `{"version":null,"quiet_hours":{"enabled":false,"start":"22:00","end":"07:00"}}`},
	} {
		t.Run(tc.name, func(t *testing.T) {
			p := filepath.Join(t.TempDir(), "notify-policy.json")
			if err := os.WriteFile(p, []byte(tc.raw), 0o600); err != nil {
				t.Fatal(err)
			}
			if _, err := OpenPolicy(p); err == nil {
				t.Fatalf("OpenPolicy(%s) unexpectedly succeeded", tc.raw)
			}
		})
	}
}

func TestPolicyMutationDoesNotMutateInMemoryStateOnPersistError(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "notify-policy.json")
	now := time.Date(2026, 12, 8, 10, 0, 0, 0, time.UTC)
	p, err := OpenPolicy(path)
	if err != nil {
		t.Fatalf("OpenPolicy: %v", err)
	}
	p.now = func() time.Time { return now }
	if err := p.SetQuietHours(QuietHours{Enabled: true, Start: "22:00", End: "07:00"}); err != nil {
		t.Fatalf("initial SetQuietHours: %v", err)
	}
	if err := p.PauseFor(time.Hour); err != nil {
		t.Fatalf("initial PauseFor: %v", err)
	}
	before := p.Snapshot()

	for _, tc := range []struct {
		name  string
		setup func(t *testing.T)
	}{
		{
			name: "future_version",
			setup: func(t *testing.T) {
				if err := os.WriteFile(path, []byte(`{"version":99,"quiet_hours":{"enabled":false,"start":"22:00","end":"07:00"}}`), 0o600); err != nil {
					t.Fatal(err)
				}
			},
		},
		{
			name: "corrupt_json",
			setup: func(t *testing.T) {
				if err := os.WriteFile(path, []byte(`{not-json`), 0o600); err != nil {
					t.Fatal(err)
				}
			},
		},
		{
			name: "directory_at_path",
			setup: func(t *testing.T) {
				_ = os.Remove(path)
				if err := os.Mkdir(path, 0o700); err != nil {
					t.Fatal(err)
				}
				t.Cleanup(func() { _ = os.RemoveAll(path) })
			},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			tc.setup(t)
			if err := p.PauseFor(2 * time.Hour); err == nil {
				t.Fatal("PauseFor unexpectedly succeeded")
			}
			if got := p.Snapshot(); got != before {
				t.Fatalf("PauseFor mutated in-memory state on error: got=%+v want=%+v", got, before)
			}
			if err := p.Resume(); err == nil {
				t.Fatal("Resume unexpectedly succeeded")
			}
			if got := p.Snapshot(); got != before {
				t.Fatalf("Resume mutated in-memory state on error: got=%+v want=%+v", got, before)
			}
			if err := p.SetQuietHours(QuietHours{Enabled: false, Start: "23:00", End: "06:00"}); err == nil {
				t.Fatal("SetQuietHours unexpectedly succeeded")
			}
			if got := p.Snapshot(); got != before {
				t.Fatalf("SetQuietHours mutated in-memory state on error: got=%+v want=%+v", got, before)
			}
		})
	}
}
