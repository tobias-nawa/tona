// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package main

import (
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"

	"github.com/tobias-nawa/tona/app/internal/parseclient"
)

func TestParseFlags(t *testing.T) {
	isolated := t.TempDir()
	t.Setenv("TONA_PORT", "")
	t.Setenv("HOME", isolated)
	t.Setenv("XDG_CONFIG_HOME", isolated)
	t.Setenv("LocalAppData", isolated)
	o, err := parseFlags(nil)
	if err != nil || o.port != "8667" || o.engineURL != "http://127.0.0.1:8662" || o.printURL {
		t.Fatalf("defaults: %+v, %v", o, err)
	}
	o, err = parseFlags([]string{"--print-url", "--port", "8668", "--data-dir", "./rel-data"})
	if err != nil || !o.printURL || o.port != "8668" {
		t.Fatalf("--print-url: %+v, %v", o, err)
	}
	if !filepath.IsAbs(o.dataDir) || filepath.Base(o.dataDir) != "rel-data" {
		t.Fatalf("--data-dir not normalized to abs path: %q", o.dataDir)
	}
	for _, args := range [][]string{{"--port", "8662"}, {"--port", "80"}, {"--port", "x"}, {"--port", "70000"}, {"extra"}} {
		if _, err := parseFlags(args); err == nil {
			t.Errorf("parseFlags(%v) accepted", args)
		}
	}
}

func TestParseFlagsEngineFromEnv(t *testing.T) {
	isolated := t.TempDir()
	t.Setenv("HOME", isolated)
	t.Setenv("XDG_CONFIG_HOME", isolated)
	t.Setenv("LocalAppData", isolated)
	t.Setenv("TONA_PORT", "8665")
	o, err := parseFlags(nil)
	if err != nil || o.engineURL != "http://127.0.0.1:8665" {
		t.Fatalf("TONA_PORT default engine: %+v, %v", o, err)
	}
	o, err = parseFlags([]string{"--engine", "http://127.0.0.1:9001"})
	if err != nil || o.engineURL != "http://127.0.0.1:9001" {
		t.Fatalf("explicit --engine override: %+v, %v", o, err)
	}
}

func TestSignInURLKeepsTheTokenInTheFragment(t *testing.T) {
	u := signInURL("http://127.0.0.1:8667", "abc")
	if u != "http://127.0.0.1:8667/#token=abc" || strings.Contains(u, "?") {
		t.Errorf("signInURL = %q", u)
	}
}

func TestOpenControl(t *testing.T) {
	if c, err := openControl(options{engineControl: "off"}, "http://127.0.0.1:8662"); c != nil || err != nil {
		t.Errorf("off: %v %v", c, err)
	}
	// A remote engine cannot be started from this PC, whatever the flag says.
	if c, err := openControl(options{engineControl: "/bin/true"}, "https://engine.example"); c != nil || err != nil {
		t.Errorf("remote: %v %v", c, err)
	}
	if _, err := openControl(options{engineControl: "relative/tona"}, "http://127.0.0.1:8662"); err == nil {
		t.Error("a relative program path was accepted")
	}
	t.Setenv("PATH", t.TempDir())
	if c, err := openControl(options{engineControl: "auto"}, "http://127.0.0.1:8662"); c != nil || err != nil {
		t.Errorf("auto without a tona program: %v %v", c, err)
	}
}

func makeFakeExec(t *testing.T, dir, name string) string {
	t.Helper()
	if runtime.GOOS == "windows" {
		name += ".exe"
	}
	p := filepath.Join(dir, name)
	if err := os.WriteFile(p, []byte("#!/bin/sh\n"), 0o755); err != nil {
		t.Fatal(err)
	}
	return p
}

func sameResolvedPath(a, b string) bool {
	if a == b {
		return true
	}
	ra, errA := filepath.EvalSymlinks(a)
	rb, errB := filepath.EvalSymlinks(b)
	return errA == nil && errB == nil && ra == rb
}

func TestOpenParserDiscovery(t *testing.T) {
	emptyDir := t.TempDir()
	t.Setenv("PATH", emptyDir)
	if got := openParserFor(filepath.Join(emptyDir, "tona-app"), ""); got != nil {
		t.Fatalf("absent parser = %#v, want nil", got)
	}

	// Sibling next to tona-app takes precedence over PATH.
	sibDir := t.TempDir()
	pathDir := t.TempDir()
	sibBin := makeFakeExec(t, sibDir, "tona-parse")
	pathBin := makeFakeExec(t, pathDir, "tona-parse")
	t.Setenv("PATH", pathDir)

	got := openParserFor(filepath.Join(sibDir, "tona-app"), "")
	cl, ok := got.(*parseclient.Client)
	if !ok || !sameResolvedPath(cl.Binary, sibBin) {
		t.Fatalf("sibling parser = %#v, want %q", got, sibBin)
	}

	// PATH fallback when no sibling exists.
	got = openParserFor(filepath.Join(emptyDir, "tona-app"), "")
	cl, ok = got.(*parseclient.Client)
	if !ok || !sameResolvedPath(cl.Binary, pathBin) {
		t.Fatalf("PATH parser = %#v, want %q", got, pathBin)
	}

	// Explicit TONA_PARSE_BIN overrides both sibling and PATH.
	envDir := t.TempDir()
	envBin := makeFakeExec(t, envDir, "custom-parse")
	got = openParserFor(filepath.Join(sibDir, "tona-app"), envBin)
	cl, ok = got.(*parseclient.Client)
	if !ok || !sameResolvedPath(cl.Binary, envBin) {
		t.Fatalf("env parser = %#v, want %q", got, envBin)
	}

	// Unusable TONA_PARSE_BIN fails gracefully to nil.
	if got := openParserFor(filepath.Join(sibDir, "tona-app"), filepath.Join(envDir, "missing")); got != nil {
		t.Fatalf("missing env parser = %#v, want nil", got)
	}

	// Symlinked tona-app still finds tona-parse next to the real binary (macOS/Linux installs).
	// EvalSymlinks canonicalizes APFS /var -> /private/var on macOS.
	if runtime.GOOS != "windows" {
		linkDir := t.TempDir()
		realApp := makeFakeExec(t, sibDir, "tona-app")
		linkApp := filepath.Join(linkDir, "tona-app")
		if err := os.Symlink(realApp, linkApp); err != nil {
			t.Fatal(err)
		}
		got = openParserFor(linkApp, "")
		cl, ok = got.(*parseclient.Client)
		if !ok || !sameResolvedPath(cl.Binary, sibBin) {
			t.Fatalf("symlink sibling parser = %#v, want %q", got, sibBin)
		}
	}
}

func TestParserBinaryName(t *testing.T) {
	if got := parserBinaryName("windows"); got != "tona-parse.exe" {
		t.Fatalf("windows binary name = %q, want tona-parse.exe", got)
	}
	for _, goos := range []string{"linux", "darwin"} {
		if got := parserBinaryName(goos); got != "tona-parse" {
			t.Fatalf("%s binary name = %q, want tona-parse", goos, got)
		}
	}
}

func TestVersionFlagAndFormatting(t *testing.T) {
	for _, flagArg := range []string{"--version", "-version"} {
		o, err := parseFlags([]string{flagArg})
		if err != nil || !o.showVersion {
			t.Fatalf("parseFlags(%q) = (%+v, %v), want showVersion=true", flagArg, o, err)
		}
	}
	origVer, origCommit := version, commit
	t.Cleanup(func() { version, commit = origVer, origCommit })
	if got := versionLine(); got != "tona-app dev (unknown)\n" {
		t.Fatalf("default versionLine() = %q", got)
	}
	version, commit = "1.2.3", "abcdef012345"
	if got := versionLine(); got != "tona-app 1.2.3 (abcdef012345)\n" {
		t.Fatalf("custom versionLine() = %q", got)
	}
}
