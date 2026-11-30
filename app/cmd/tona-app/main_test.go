package main

import (
	"strings"
	"testing"
)

func TestParseFlags(t *testing.T) {
	o, err := parseFlags(nil)
	if err != nil || o.port != "8667" || o.engineURL != "http://127.0.0.1:8662" {
		t.Fatalf("defaults: %+v, %v", o, err)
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
