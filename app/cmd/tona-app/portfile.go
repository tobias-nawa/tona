// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package main

import (
	"net"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"
)

// The running app records its port next to the sign-in token, so that `tona app url` names the port the app really
// listens on when it was started with --port.
func portFilePath(o options) string {
	return filepath.Join(filepath.Dir(o.tokenFile), "app-port")
}

// recordPort writes the port of ln and returns the function that removes the file again. Failing to write is not
// fatal: `tona app url` then falls back to the default port.
func recordPort(o options, ln net.Listener) func() {
	addr, ok := ln.Addr().(*net.TCPAddr)
	if !ok || o.tokenFile == "" {
		return func() {}
	}
	path := portFilePath(o)
	if err := os.WriteFile(path, []byte(strconv.Itoa(addr.Port)+"\n"), 0o600); err != nil {
		return func() {}
	}
	return func() { _ = os.Remove(path) }
}

// recordedPort is the port of the running app when --port was not given and something still answers there (a file
// left by a crashed app must not name a dead port).
func recordedPort(o options) string {
	if o.portGiven || o.tokenFile == "" {
		return o.port
	}
	raw, err := os.ReadFile(portFilePath(o))
	if err != nil {
		return o.port
	}
	p := strings.TrimSpace(string(raw))
	if n, err := strconv.Atoi(p); err != nil || n < 1024 || n > 65535 {
		return o.port
	}
	c, err := net.DialTimeout("tcp", net.JoinHostPort("127.0.0.1", p), time.Second)
	if err != nil {
		return o.port
	}
	_ = c.Close()
	return p
}
