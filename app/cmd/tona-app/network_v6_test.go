// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package main

import (
	"net"
	"net/http"
	"net/http/httptest"
	"slices"
	"testing"
)

func TestWildcardIPv6IsDualStack(t *testing.T) {
	fakeIPs := func() []string { return []string{"192.168.1.50"} }
	plan, err := resolveNetPlan(options{port: "0", host: "::"}, fakeIPs, func() (string, error) { return "box", nil })
	if err != nil {
		t.Fatal(err)
	}
	if plan.listenNet != "tcp" {
		t.Fatalf("listenNet = %q, want tcp (dual stack)", plan.listenNet)
	}
	if !slices.Contains(plan.allowedHosts, "::1") {
		t.Fatalf("allowedHosts %v missing ::1", plan.allowedHosts)
	}
	ln, err := net.Listen(plan.listenNet, plan.listenAddr)
	if err != nil {
		t.Skipf("no IPv6 wildcard listener: %v", err)
	}
	srv := httptest.NewUnstartedServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) { w.WriteHeader(204) }))
	srv.Listener.Close()
	srv.Listener = ln
	srv.Start()
	defer srv.Close()
	_, port, _ := net.SplitHostPort(ln.Addr().String())
	if c, err := net.Dial("tcp4", net.JoinHostPort("127.0.0.1", port)); err != nil {
		t.Fatalf("IPv4 loopback dial: %v", err)
	} else {
		c.Close()
	}
	if c, err := net.Dial("tcp6", net.JoinHostPort("::1", port)); err != nil {
		t.Logf("IPv6 loopback not available: %v", err)
	} else {
		c.Close()
	}
}

func TestIsUsableIPv6(t *testing.T) {
	for ip, want := range map[string]bool{"2001:db8::1": true, "fd00::1": true, "fe80::1": false, "::1": false, "ff02::1": false, "192.168.1.1": false, "::": false} {
		if got := isUsableIPv6(net.ParseIP(ip)); got != want {
			t.Errorf("isUsableIPv6(%s) = %v, want %v", ip, got, want)
		}
	}
}
