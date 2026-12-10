// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
//go:build windows

package notify

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestWindowsResolvePowerShellPrefersSystemRoot(t *testing.T) {
	root := t.TempDir()
	psPath := filepath.Join(root, "System32", "WindowsPowerShell", "v1.0", "powershell.exe")
	if err := os.MkdirAll(filepath.Dir(psPath), 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(psPath, []byte("stub"), 0o600); err != nil {
		t.Fatal(err)
	}
	w := &windowsNotifier{
		appID:      WindowsAppUserModelID,
		systemRoot: func() string { return root },
		stat:       os.Stat,
		lookPath: func(string) (string, error) {
			t.Fatal("lookPath must not run when SystemRoot powershell.exe exists")
			return "", errors.New("not found")
		},
	}
	got, err := w.resolvePowerShell()
	if err != nil || got != psPath {
		t.Fatalf("resolvePowerShell() = (%q, %v), want (%q, nil)", got, err, psPath)
	}
	if !w.Available() {
		t.Fatal("expected Available() == true when SystemRoot powershell.exe exists")
	}

	// Falls back to lookPath when SystemRoot candidate is absent.
	fallback := &windowsNotifier{
		appID:      WindowsAppUserModelID,
		systemRoot: func() string { return filepath.Join(root, "missing") },
		stat:       os.Stat,
		lookPath:   func(string) (string, error) { return `D:\Tools\powershell.exe`, nil },
	}
	got, err = fallback.resolvePowerShell()
	if err != nil || got != `D:\Tools\powershell.exe` {
		t.Fatalf("fallback resolvePowerShell() = (%q, %v), want fallback path", got, err)
	}

	// Empty SystemRoot defaults to C:\Windows before falling back to lookPath.
	var checked string
	def := &windowsNotifier{
		appID:      WindowsAppUserModelID,
		systemRoot: func() string { return "" },
		stat: func(p string) (os.FileInfo, error) {
			checked = p
			return nil, os.ErrNotExist
		},
		lookPath: func(string) (string, error) { return "", errors.New("missing") },
	}
	if def.Available() {
		t.Fatal("expected Available() == false when both SystemRoot and PATH fail")
	}
	if !strings.HasPrefix(checked, `C:\Windows\`) {
		t.Fatalf("expected default SystemRoot C:\\Windows, checked %q", checked)
	}
}

func TestWindowsBuildToastCommandHidesWindow(t *testing.T) {
	w := &windowsNotifier{appID: WindowsAppUserModelID}
	cmd := w.buildToastCommand(context.Background(), "powershell.exe", Notification{
		Title: "Standup",
		Body:  "Due now",
	})
	if cmd.SysProcAttr == nil || !cmd.SysProcAttr.HideWindow {
		t.Fatalf("expected HideWindow=true on PowerShell toast command, got %#v", cmd.SysProcAttr)
	}
	var hasXML, hasAppID bool
	for _, kv := range cmd.Env {
		if strings.HasPrefix(kv, "TONA_TOAST_XML=") && strings.Contains(kv, "Standup") {
			hasXML = true
		}
		if kv == "TONA_TOAST_APPID="+WindowsAppUserModelID {
			hasAppID = true
		}
	}
	if !hasXML || !hasAppID {
		t.Fatalf("expected TONA_TOAST_XML and TONA_TOAST_APPID in env (hasXML=%v hasAppID=%v)", hasXML, hasAppID)
	}
}
