// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
//go:build windows

package notify

import (
	"context"
	"strings"
	"testing"
)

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
