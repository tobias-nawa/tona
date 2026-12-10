// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
//go:build (darwin || windows) && cgo

package integration

import (
	"encoding/json"
	"testing"
)

func TestSandboxIsActive(t *testing.T) {
	bin := parserBinary(t, false)
	o := start(t, bin, []byte("a,b\n1,2\n"), "--kind", "csv")
	if o.code != 0 || o.signaled {
		t.Fatalf("tona-parse csv failed: %v", o)
	}
	var res struct{ Sandbox string }
	if err := json.Unmarshal([]byte(o.stdout), &res); err != nil {
		t.Fatalf("%v: %v", err, o)
	}
	assertActiveSandbox(t, res.Sandbox)
}

func TestUsageErrors(t *testing.T) {
	bin := parserBinary(t, false)
	if o := start(t, bin, []byte("x"), "--kind", "unknown"); o.code != exitUsage {
		t.Errorf("unknown kind: %v", o)
	}
	if o := start(t, bin, []byte("not a pdf"), "--kind", "pdf"); o.code != exitFailed || o.stdout != "" {
		t.Errorf("not a pdf: %v", o)
	}
}
