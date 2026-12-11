// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
//go:build (linux || darwin || windows) && cgo

package integration

import (
	"os/exec"
	"path/filepath"
	"runtime"
	"testing"
)

func TestVersionFlag(t *testing.T) {
	bin := parserBinary(t, false)
	for _, flagArg := range []string{"--version", "-version"} {
		o := start(t, bin, nil, flagArg)
		if o.code != 0 || o.stdout != "tona-parse dev (unknown)\n" {
			t.Fatalf("tona-parse %s: %v", flagArg, o)
		}
	}

	name := "tona-parse"
	if runtime.GOOS == "windows" {
		name = "tona-parse.exe"
	}
	stamped := filepath.Join(t.TempDir(), name)
	out, err := exec.Command(
		"go", "build", "-ldflags", "-X main.version=1.2.3 -X main.commit=abcdef012345",
		"-o", stamped, "../cmd/tona-parse",
	).CombinedOutput()
	if err != nil {
		t.Fatalf("go build with ldflags: %v\n%s", err, out)
	}
	o := start(t, stamped, nil, "--version")
	if o.code != 0 || o.stdout != "tona-parse 1.2.3 (abcdef012345)\n" {
		t.Fatalf("stamped tona-parse --version: %v", o)
	}
}
