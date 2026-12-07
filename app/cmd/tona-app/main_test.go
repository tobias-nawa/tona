// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package main

import (
	"strings"
	"testing"
)

func TestParseFlags(t *testing.T) {
	o, err := parseFlags(nil)
	if err != nil || o.port != "8667" || o.engineURL != "http://127.0.0.1:8662" || o.printURL {
		t.Fatalf("defaults: %+v, %v", o, err)
	}
	o, err = parseFlags([]string{"--print-url", "--port", "8668"})
	if err != nil || !o.printURL || o.port != "8668" {
		t.Fatalf("--print-url: %+v, %v", o, err)
	}
	for _, args := range [][]string{{"--port", "8662"}, {"--port", "80"}, {"--port", "x"}, {"--port", "70000"}, {"extra"}} {
		if _, err := parseFlags(args); err == nil {
			t.Errorf("parseFlags(%v) accepted", args)
		}
	}
}

func TestSignInURLKeepsTheTokenInTheFragment(t *testing.T) {
	u := signInURL("8667", "abc")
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
