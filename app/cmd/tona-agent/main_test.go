// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package main

import (
	"path/filepath"
	"testing"

	"github.com/tobias-nawa/tona/app/internal/agentd"
	"github.com/tobias-nawa/tona/app/internal/paths"
)

func TestParseFlagsDefaultsAndValidation(t *testing.T) {
	isolated := t.TempDir()
	t.Setenv("TONA_PORT", "")
	t.Setenv("HOME", isolated)
	t.Setenv("XDG_CONFIG_HOME", isolated)
	t.Setenv("LocalAppData", isolated)
	o, err := parseFlags(nil)
	if err != nil {
		t.Fatalf("default parseFlags: %v", err)
	}
	if o.port != agentd.DefaultPort || o.tickSec != 15 || o.engineControl != "auto" {
		t.Fatalf("unexpected defaults: %+v", o)
	}
	if _, err := parseFlags([]string{"--port", "8662"}); err == nil {
		t.Fatal("port 8662 must be rejected")
	}
	if _, err := parseFlags([]string{"--port", "80"}); err == nil {
		t.Fatal("privileged port must be rejected")
	}
	if _, err := parseFlags([]string{"extra"}); err == nil {
		t.Fatal("unexpected positional arg must be rejected")
	}
	o2, err := parseFlags([]string{"--port", "9091", "--no-tray", "--tick", "5", "--engine-control", "off", "--data-dir", "./rel-agent"})
	if err != nil || o2.port != "9091" || !o2.noTray || o2.tickSec != 5 || o2.engineControl != "off" {
		t.Fatalf("custom flags mismatch: %+v err=%v", o2, err)
	}
	if !filepath.IsAbs(o2.dataDir) || filepath.Base(o2.dataDir) != "rel-agent" {
		t.Fatalf("--data-dir not normalized to abs path: %q", o2.dataDir)
	}
}

func TestParseFlagsEngineFromEnv(t *testing.T) {
	isolated := t.TempDir()
	t.Setenv("HOME", isolated)
	t.Setenv("XDG_CONFIG_HOME", isolated)
	t.Setenv("LocalAppData", isolated)
	t.Setenv("TONA_PORT", "")
	oDef, err := parseFlags(nil)
	if err != nil || oDef.engineURL != "http://127.0.0.1:8662" {
		t.Fatalf("default engine: %+v, %v", oDef, err)
	}
	t.Setenv("TONA_PORT", "8664")
	oPort, err := parseFlags(nil)
	if err != nil || oPort.engineURL != "http://127.0.0.1:8664" {
		t.Fatalf("TONA_PORT default engine: %+v, %v", oPort, err)
	}
	oExplicit, err := parseFlags([]string{"--engine", "http://127.0.0.1:9002"})
	if err != nil || oExplicit.engineURL != "http://127.0.0.1:9002" {
		t.Fatalf("explicit --engine override: %+v, %v", oExplicit, err)
	}
}

func TestParseFlagsUsesSharedPaths(t *testing.T) {
	isolated := t.TempDir()
	t.Setenv("HOME", isolated)
	t.Setenv("XDG_CONFIG_HOME", filepath.Join(isolated, "cfg"))
	t.Setenv("XDG_DATA_HOME", filepath.Join(isolated, "data"))
	t.Setenv("LocalAppData", filepath.Join(isolated, "local"))
	t.Setenv("TONA_API_KEY_FILE", filepath.Join(isolated, "custom-key"))
	o, err := parseFlags(nil)
	if err != nil {
		t.Fatalf("parseFlags: %v", err)
	}
	if want := paths.DefaultDataDir(); o.dataDir != want {
		t.Fatalf("dataDir = %q, want %q", o.dataDir, want)
	}
	if want := paths.DefaultKeyFile(); o.keyFile != want {
		t.Fatalf("keyFile = %q, want %q", o.keyFile, want)
	}
	if want := paths.ConfigPath("agent-token"); o.tokenFile != want {
		t.Fatalf("tokenFile = %q, want %q", o.tokenFile, want)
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
	if got := versionLine(); got != "tona-agent dev (unknown)\n" {
		t.Fatalf("default versionLine() = %q", got)
	}
	version, commit = "1.2.3", "abcdef012345"
	if got := versionLine(); got != "tona-agent 1.2.3 (abcdef012345)\n" {
		t.Fatalf("custom versionLine() = %q", got)
	}
}
