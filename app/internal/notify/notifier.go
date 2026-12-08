// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package notify

import (
	"context"
	"encoding/base64"
	"encoding/binary"
	"errors"
	"fmt"
	"os/exec"
	"strings"
	"unicode/utf16"
)

// ErrUnavailable is returned when the host has no active desktop notification session.
var ErrUnavailable = errors.New("desktop notifications unavailable in this session")

// WindowsAppUserModelID is the Start Menu shortcut AppUserModelID used for Windows Toasts.
const WindowsAppUserModelID = "Tona.App"

// ActionEvent reports a user click on a notification button (Open, Later, Done).
type ActionEvent struct {
	NotificationID string
	ItemIDs        []string
	Action         string
}

// ActionHandler receives interactive notification button presses asynchronously.
type ActionHandler func(ActionEvent)

// Notifier delivers native OS notifications.
type Notifier interface {
	Send(ctx context.Context, n Notification) (string, error)
	Available() bool
	Platform() string
	Close() error
}

// CommandRunner executes a fixed OS helper program; tests replace it to avoid spawning real tools.
type CommandRunner func(ctx context.Context, name string, args ...string) ([]byte, error)

func defaultCommandRunner(ctx context.Context, name string, args ...string) ([]byte, error) {
	return exec.CommandContext(ctx, name, args...).CombinedOutput()
}

// BuildOSAScriptArgs builds safe argv-based osascript arguments for macOS notifications (zero shell interpolation).
func BuildOSAScriptArgs(appName string, n Notification) []string {
	title := strings.TrimSpace(n.Title)
	if title == "" {
		title = appName
	}
	script := `on run argv
display notification (item 2 of argv) with title (item 1 of argv) subtitle (item 3 of argv)
end run`
	return []string{"-e", script, "--", title, n.Body, appName}
}

// BuildWindowsToastXML generates an XML-escaped WinRT Toast payload with Open, Later, and Done buttons.
func BuildWindowsToastXML(n Notification) string {
	var b strings.Builder
	b.WriteString(`<toast launch="tona:open">`)
	b.WriteString(`<visual><binding template="ToastGeneric">`)
	b.WriteString(`<text>`)
	b.WriteString(xmlEscape(n.Title))
	b.WriteString(`</text><text>`)
	b.WriteString(xmlEscape(n.Body))
	b.WriteString(`</text></binding></visual>`)
	if len(n.Actions) > 0 {
		b.WriteString(`<actions>`)
		target := ""
		if len(n.ItemIDs) > 0 {
			target = n.ItemIDs[0]
		}
		for _, a := range n.Actions {
			arg := fmt.Sprintf("tona:%s:%s", a.ID, target)
			b.WriteString(`<action content="`)
			b.WriteString(xmlEscape(a.Label))
			b.WriteString(`" arguments="`)
			b.WriteString(xmlEscape(arg))
			b.WriteString(`" activationType="foreground"/>`)
		}
		b.WriteString(`</actions>`)
	}
	b.WriteString(`</toast>`)
	return b.String()
}

// EncodePowerShellUTF16LE encodes a PowerShell script as UTF-16LE base64 for `-EncodedCommand`.
func EncodePowerShellUTF16LE(script string) string {
	u16 := utf16.Encode([]rune(script))
	buf := make([]byte, len(u16)*2)
	for i, v := range u16 {
		binary.LittleEndian.PutUint16(buf[i*2:], v)
	}
	return base64.StdEncoding.EncodeToString(buf)
}

func xmlEscape(s string) string {
	repl := strings.NewReplacer(
		"&", "&amp;",
		"<", "&lt;",
		">", "&gt;",
		`"`, "&quot;",
		"'", "&apos;",
	)
	return repl.Replace(cleanControlChars(s))
}

func cleanControlChars(s string) string {
	return strings.Map(func(r rune) rune {
		if r == '\n' || r == '\t' || r >= 0x20 {
			return r
		}
		return -1
	}, s)
}
