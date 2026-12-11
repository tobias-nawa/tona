// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package main

import (
	"testing"

	"github.com/tobias-nawa/tona/app/internal/paths"
)

func TestPathsDelegateToInternalPaths(t *testing.T) {
	if got, want := configPath("app-token"), paths.ConfigPath("app-token"); got != want {
		t.Fatalf("configPath = %q, want %q", got, want)
	}
	if got, want := defaultKeyFile(), paths.DefaultKeyFile(); got != want {
		t.Fatalf("defaultKeyFile = %q, want %q", got, want)
	}
	if got, want := defaultDataDir(), paths.DefaultDataDir(); got != want {
		t.Fatalf("defaultDataDir = %q, want %q", got, want)
	}
}
