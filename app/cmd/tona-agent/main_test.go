// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package main

import (
	"testing"

	"github.com/tobias-nawa/tona/app/internal/agentd"
)

func TestParseFlagsDefaultsAndValidation(t *testing.T) {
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
	o2, err := parseFlags([]string{"--port", "9091", "--no-tray", "--tick", "5", "--engine-control", "off"})
	if err != nil || o2.port != "9091" || !o2.noTray || o2.tickSec != 5 || o2.engineControl != "off" {
		t.Fatalf("custom flags mismatch: %+v err=%v", o2, err)
	}
}
