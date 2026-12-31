// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
//go:build !windows

package extract

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func writeTool(t *testing.T, body string) string {
	t.Helper()
	p := filepath.Join(t.TempDir(), "tool.sh")
	if err := os.WriteFile(p, []byte("#!/bin/sh\n"+body+"\n"), 0o700); err != nil {
		t.Fatal(err)
	}
	return p
}

func stagedInput(t *testing.T, dir string) string {
	t.Helper()
	p := filepath.Join(dir, "in.heic")
	if err := os.WriteFile(p, []byte("x"), 0o600); err != nil {
		t.Fatal(err)
	}
	return p
}

func TestConverterRunsWithMinimalEnvironment(t *testing.T) {
	t.Setenv("TONA_SECRET_TOKEN", "hunter2")
	tmp := t.TempDir()
	tool := writeTool(t, `env > "$1"`)
	if err := runImageConverter(context.Background(), tool, []string{filepath.Join(tmp, "env.txt")}, tmp, stagedInput(t, tmp), tmp); err != nil {
		t.Fatal(err)
	}
	got, _ := os.ReadFile(filepath.Join(tmp, "env.txt"))
	if strings.Contains(string(got), "hunter2") || strings.Contains(string(got), "TONA_SECRET_TOKEN") {
		t.Fatalf("converter inherited the app environment:\n%s", got)
	}
	if !strings.Contains(string(got), "TMPDIR="+tmp) {
		t.Fatalf("converter TMPDIR not private:\n%s", got)
	}
}

func TestConverterStagesUnderPrivateRoot(t *testing.T) {
	root := filepath.Join(t.TempDir(), "data", ".tona-tmp-convert")
	SetConverterTempRoot(root)
	t.Cleanup(func() { SetConverterTempRoot("") })
	dir, in, _, cleanup, err := stageImageConversionDir(".heic", []byte("x"))
	if err != nil {
		t.Fatal(err)
	}
	defer cleanup()
	if filepath.Dir(dir) != root || filepath.Dir(filepath.Dir(in)) != dir {
		t.Fatalf("staged %q (input %q) outside %q", dir, in, root)
	}
	for _, p := range []string{root, dir} {
		if info, err := os.Stat(p); err != nil || info.Mode().Perm() != 0o700 {
			t.Errorf("%s mode = %v, %v; want 0700", p, info.Mode().Perm(), err)
		}
	}
}

func TestConverterTimeoutKillsAndOutputIsCapped(t *testing.T) {
	old := imageConvertTimeoutForTest(100 * time.Millisecond)
	defer imageConvertTimeoutForTest(old)
	tool := writeTool(t, `yes x | head -c 1000000; sleep 30`)
	start := time.Now()
	dir := t.TempDir()
	err := runImageConverter(context.Background(), tool, nil, dir, stagedInput(t, dir), dir)
	if err == nil {
		t.Fatal("want error for a converter that exceeds the time limit")
	}
	if time.Since(start) > 10*time.Second {
		t.Fatalf("converter was not stopped in time: %v", time.Since(start))
	}
	if len(err.Error()) > maxConverterOutput+64 {
		t.Fatalf("diagnostics not capped: %d bytes", len(err.Error()))
	}
}

// imageConvertTimeoutForTest swaps the time limit and returns the previous one.
func imageConvertTimeoutForTest(d time.Duration) time.Duration {
	old := imageConvertTimeout
	imageConvertTimeout = d
	return old
}
