// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package browser

import (
	"os/exec"
	"reflect"
	"testing"
)

func fakeLookPath(available ...string) func(string) (string, error) {
	set := make(map[string]bool, len(available))
	for _, a := range available {
		set[a] = true
	}
	return func(name string) (string, error) {
		if set[name] {
			return "/usr/bin/" + name, nil
		}
		return "", exec.ErrNotFound
	}
}

func TestResolveCommandPlatforms(t *testing.T) {
	link := "http://127.0.0.1:8667/#token=abcdef1234"
	name, args, err := ResolveCommand(Env{GOOS: "windows"}, link)
	if err != nil || name != "rundll32" || !reflect.DeepEqual(args, []string{"url.dll,FileProtocolHandler", link}) {
		t.Fatalf("windows: got (%q, %v, %v)", name, args, err)
	}
	name, args, err = ResolveCommand(Env{GOOS: "darwin"}, link)
	if err != nil || name != "open" || !reflect.DeepEqual(args, []string{link}) {
		t.Fatalf("darwin: got (%q, %v, %v)", name, args, err)
	}
	name, args, err = ResolveCommand(Env{
		GOOS:        "linux",
		ProcVersion: "Linux version 6.14.2-300.fc44.x86_64",
	}, link)
	if err != nil || name != "xdg-open" || !reflect.DeepEqual(args, []string{link}) {
		t.Fatalf("native linux: got (%q, %v, %v)", name, args, err)
	}
}

func TestResolveCommandWSLFallbacks(t *testing.T) {
	link := "http://127.0.0.1:8667/#token=deadbeef"

	// WSL2 with DISPLAY and xdg-open uses xdg-open
	name, args, err := ResolveCommand(Env{
		GOOS:      "linux",
		WSLDistro: "Ubuntu-24.04",
		Display:   ":0",
		LookPath:  fakeLookPath("xdg-open", "wslview", "cmd.exe"),
	}, link)
	if err != nil || name != "/usr/bin/xdg-open" || !reflect.DeepEqual(args, []string{link}) {
		t.Fatalf("wsl with display+xdg-open: got (%q, %v, %v)", name, args, err)
	}

	// WSL2 headless (no DISPLAY/WAYLAND_DISPLAY) prefers wslview over cmd.exe
	name, args, err = ResolveCommand(Env{
		GOOS:        "linux",
		ProcVersion: "Linux version 6.6.36.3-microsoft-standard-WSL2",
		LookPath:    fakeLookPath("xdg-open", "wslview", "cmd.exe"),
	}, link)
	if err != nil || name != "/usr/bin/wslview" || !reflect.DeepEqual(args, []string{link}) {
		t.Fatalf("wsl headless wslview: got (%q, %v, %v)", name, args, err)
	}

	// WSL2 with DISPLAY but missing xdg-open and wslview falls back to cmd.exe /c start "" <url>
	name, args, err = ResolveCommand(Env{
		GOOS:      "linux",
		WSLDistro: "Ubuntu",
		Display:   ":0",
		LookPath:  fakeLookPath("cmd.exe"),
	}, link)
	wantCmd := []string{"/c", "start", "", link}
	if err != nil || name != "/usr/bin/cmd.exe" || !reflect.DeepEqual(args, wantCmd) {
		t.Fatalf("wsl cmd.exe fallback: got (%q, %v, %v)", name, args, err)
	}

	// WSL2 with no opener returns an error
	if _, _, err := ResolveCommand(Env{
		GOOS:      "linux",
		WSLDistro: "Ubuntu",
		LookPath:  fakeLookPath(),
	}, link); err == nil {
		t.Fatal("expected error when no browser opener is available")
	}
}

func TestResolveCommandRejectsCmdInjectionAndBadURLs(t *testing.T) {
	wslCmdOnly := Env{
		GOOS:      "linux",
		WSLDistro: "Ubuntu",
		LookPath:  fakeLookPath("cmd.exe"),
	}
	unsafeLinks := []string{
		"http://127.0.0.1:8667/?a=1&calc.exe",
		"http://127.0.0.1:8667/|whoami",
		"http://127.0.0.1:8667/%PATH%",
		"http://127.0.0.1:8667/^&calc",
		`http://127.0.0.1:8667/"&calc`,
		"http://127.0.0.1:8667/;id",
		"http://127.0.0.1:8667/$(id)",
		"http://127.0.0.1:8667/\r\ncalc",
		"http://127.0.0.1:8667/ with space",
		"file:///etc/passwd",
		"javascript:alert(1)",
		"",
	}
	for _, raw := range unsafeLinks {
		if _, _, err := ResolveCommand(wslCmdOnly, raw); err == nil {
			t.Fatalf("ResolveCommand(%q) expected error, got nil", raw)
		}
	}
}
