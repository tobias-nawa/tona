// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package agentd

import "testing"

func TestValidateLoopbackURL(t *testing.T) {
	cases := []struct {
		name string
		raw  string
		ok   bool
	}{
		{name: "ipv4_loopback", raw: "http://127.0.0.1:8667/", ok: true},
		{name: "localhost_path", raw: "http://localhost:8667/chat?tab=scheduled", ok: true},
		{name: "min_port", raw: "http://127.0.0.1:1", ok: true},
		{name: "max_port", raw: "http://localhost:65535/", ok: true},
		{name: "userinfo_spoof", raw: "http://127.0.0.1:8667@evil.example/", ok: false},
		{name: "subdomain_spoof", raw: "http://localhost:8667.evil.example/", ok: false},
		{name: "https_rejected", raw: "https://127.0.0.1:8667/", ok: false},
		{name: "file_scheme", raw: "file:///etc/passwd", ok: false},
		{name: "missing_port", raw: "http://127.0.0.1/", ok: false},
		{name: "port_zero", raw: "http://127.0.0.1:0/", ok: false},
		{name: "port_overflow", raw: "http://127.0.0.1:65536/", ok: false},
		{name: "port_plus_sign", raw: "http://127.0.0.1:+8667/", ok: false},
		{name: "port_leading_zero", raw: "http://127.0.0.1:08667/", ok: false},
		{name: "external_host", raw: "http://example.com:8667/", ok: false},
		{name: "newline_injection", raw: "http://127.0.0.1:8667/\r\n", ok: false},
		{name: "empty", raw: "", ok: false},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			err := validateLoopbackURL(tc.raw)
			if tc.ok && err != nil {
				t.Fatalf("validateLoopbackURL(%q) unexpected error: %v", tc.raw, err)
			}
			if !tc.ok && err == nil {
				t.Fatalf("validateLoopbackURL(%q) expected rejection, got nil", tc.raw)
			}
			if !tc.ok {
				if openErr := openLoopbackURL(tc.raw); openErr == nil {
					t.Fatalf("openLoopbackURL(%q) expected rejection, got nil", tc.raw)
				}
			}
		})
	}
}
