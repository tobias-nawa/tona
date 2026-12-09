// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package browser

import (
	"errors"
	"net/url"
	"os"
	"os/exec"
	"runtime"
	"strings"
)

// Env captures OS and display environment signals for selecting a browser opener.
type Env struct {
	GOOS        string
	WSLDistro   string
	ProcVersion string
	Display     string
	Wayland     string
	LookPath    func(string) (string, error)
}

func isWSLKernel(procVersion string) bool {
	lower := strings.ToLower(procVersion)
	return strings.Contains(lower, "microsoft") || strings.Contains(lower, "wsl")
}

func validateHTTPURL(raw string) error {
	if raw == "" || strings.ContainsAny(raw, " \t\r\n\x00") {
		return errors.New("invalid browser URL")
	}
	u, err := url.Parse(raw)
	if err != nil || (u.Scheme != "http" && u.Scheme != "https") || u.Host == "" || u.Opaque != "" {
		return errors.New("invalid browser URL")
	}
	return nil
}

func isCmdSafeByte(c byte) bool {
	if (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') {
		return true
	}
	return strings.IndexByte(":/?#.=_~+-", c) >= 0
}

// isSafeCmdExeURL enforces a strict character allowlist before passing a URL to `cmd.exe /c start "" <url>`.
// cmd.exe interprets &, |, <, >, ^, %, !, ", ;, (, ), and whitespace even across argv boundaries.
func isSafeCmdExeURL(raw string) bool {
	if validateHTTPURL(raw) != nil {
		return false
	}
	for i := 0; i < len(raw); i++ {
		if !isCmdSafeByte(raw[i]) {
			return false
		}
	}
	return true
}

func resolveLinuxCommand(env Env, raw string) (string, []string, error) {
	isWSL := env.WSLDistro != "" || isWSLKernel(env.ProcVersion)
	if !isWSL {
		return "xdg-open", []string{raw}, nil
	}
	look := env.LookPath
	if look == nil {
		look = func(string) (string, error) { return "", exec.ErrNotFound }
	}
	hasDisplay := env.Display != "" || env.Wayland != ""
	if hasDisplay {
		if p, err := look("xdg-open"); err == nil {
			return p, []string{raw}, nil
		}
	}
	if p, err := look("wslview"); err == nil {
		return p, []string{raw}, nil
	}
	if p, err := look("cmd.exe"); err == nil {
		if !isSafeCmdExeURL(raw) {
			return "", nil, errors.New("refusing to pass unsafe URL characters to cmd.exe")
		}
		return p, []string{"/c", "start", "", raw}, nil
	}
	if p, err := look("xdg-open"); err == nil {
		return p, []string{raw}, nil
	}
	return "", nil, errors.New("no browser opener found (tried wslview, cmd.exe, xdg-open)")
}

// ResolveCommand selects the executable and arguments to open an HTTP(S) URL.
func ResolveCommand(env Env, raw string) (string, []string, error) {
	if err := validateHTTPURL(raw); err != nil {
		return "", nil, err
	}
	switch env.GOOS {
	case "windows":
		return "rundll32", []string{"url.dll,FileProtocolHandler", raw}, nil
	case "darwin":
		return "open", []string{raw}, nil
	default:
		return resolveLinuxCommand(env, raw)
	}
}

func defaultLookPath(name string) (string, error) {
	if p, err := exec.LookPath(name); err == nil {
		return p, nil
	}
	if name == "cmd.exe" {
		const fallback = "/mnt/c/Windows/System32/cmd.exe"
		if info, err := os.Stat(fallback); err == nil && !info.IsDir() {
			return fallback, nil
		}
	}
	return "", exec.ErrNotFound
}

func currentEnv() Env {
	env := Env{
		GOOS:      runtime.GOOS,
		WSLDistro: os.Getenv("WSL_DISTRO_NAME"),
		Display:   os.Getenv("DISPLAY"),
		Wayland:   os.Getenv("WAYLAND_DISPLAY"),
		LookPath:  defaultLookPath,
	}
	if runtime.GOOS == "linux" {
		if b, err := os.ReadFile("/proc/version"); err == nil {
			env.ProcVersion = string(b)
		}
	}
	return env
}

// Open launches the desktop browser for an HTTP(S) URL without waiting for the browser to exit.
func Open(raw string) error {
	name, args, err := ResolveCommand(currentEnv(), raw)
	if err != nil {
		return err
	}
	cmd := exec.Command(name, args...)
	if err := cmd.Start(); err != nil {
		return err
	}
	go func() { _ = cmd.Wait() }()
	return nil
}
