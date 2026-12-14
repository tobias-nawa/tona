// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
//go:build (linux || darwin || windows) && cgo

package integration

import "testing"

func TestVersionFlag(t *testing.T) {
	bin := parserBinary(t, false)
	for _, flagArg := range []string{"--version", "-version"} {
		o := start(t, bin, nil, flagArg)
		if o.code != 0 || o.stdout != "tona-parse dev (unknown)\n" {
			t.Fatalf("tona-parse %s: %v", flagArg, o)
		}
	}

	stamped := buildParserBinary(t, false, "-X main.version=1.2.3 -X main.commit=abcdef012345")
	o := start(t, stamped, nil, "--version")
	if o.code != 0 || o.stdout != "tona-parse 1.2.3 (abcdef012345)\n" {
		t.Fatalf("stamped tona-parse --version: %v", o)
	}
}
