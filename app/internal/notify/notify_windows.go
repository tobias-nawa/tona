// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
//go:build windows

package notify

import (
	"context"
	"fmt"
	"os"
	"os/exec"
	"syscall"
)

const windowsToastScript = `
$ErrorActionPreference = 'Stop'
[Windows.UI.Notifications.ToastNotificationManager, Windows.UI.Notifications, ContentType = WindowsRuntime] | Out-Null
[Windows.Data.Xml.Dom.XmlDocument, Windows.Data.Xml.Dom.XmlDocument, ContentType = WindowsRuntime] | Out-Null
$xml = New-Object Windows.Data.Xml.Dom.XmlDocument
$xml.LoadXml($env:TONA_TOAST_XML)
$toast = [Windows.UI.Notifications.ToastNotification]::new($xml)
$notifier = [Windows.UI.Notifications.ToastNotificationManager]::CreateToastNotifier($env:TONA_TOAST_APPID)
$notifier.Show($toast)
`

type windowsNotifier struct {
	appID    string
	onAction ActionHandler
	lookPath func(string) (string, error)
}

// NewOSNotifier creates the native Windows WinRT Toast notifier using AppUserModelID Tona.App.
func NewOSNotifier(_ string, onAction ActionHandler) Notifier {
	return &windowsNotifier{
		appID:    WindowsAppUserModelID,
		onAction: onAction,
		lookPath: exec.LookPath,
	}
}

func (w *windowsNotifier) Platform() string { return "windows-toast" }

func (w *windowsNotifier) Available() bool {
	_, err := w.lookPath("powershell.exe")
	return err == nil
}

func (w *windowsNotifier) Send(ctx context.Context, n Notification) (string, error) {
	ps, err := w.lookPath("powershell.exe")
	if err != nil {
		return "", ErrUnavailable
	}
	cmd := w.buildToastCommand(ctx, ps, n)
	if out, err := cmd.CombinedOutput(); err != nil {
		return "", fmt.Errorf("windows toast: %w (%s)", err, string(out))
	}
	return "windows-toast", nil
}

func (w *windowsNotifier) buildToastCommand(ctx context.Context, ps string, n Notification) *exec.Cmd {
	xmlPayload := BuildWindowsToastXML(n)
	encoded := EncodePowerShellUTF16LE(windowsToastScript)
	cmd := exec.CommandContext(ctx, ps, "-NoProfile", "-NonInteractive", "-EncodedCommand", encoded)
	// Prevent a brief PowerShell console flash when firing background toasts.
	cmd.SysProcAttr = &syscall.SysProcAttr{HideWindow: true}
	cmd.Env = append(os.Environ(),
		"TONA_TOAST_XML="+xmlPayload,
		"TONA_TOAST_APPID="+w.appID,
	)
	return cmd
}

func (w *windowsNotifier) Close() error { return nil }
