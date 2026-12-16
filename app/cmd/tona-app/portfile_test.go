// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package main

import (
	"net"
	"os"
	"path/filepath"
	"strconv"
	"testing"
)

func TestRecordedPortFollowsTheRunningApp(t *testing.T) {
	ln, err := net.Listen("tcp4", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer ln.Close()
	port := strconv.Itoa(ln.Addr().(*net.TCPAddr).Port)
	o := options{port: "8667", tokenFile: filepath.Join(t.TempDir(), "app-token")}
	remove := recordPort(o, ln)
	if got := recordedPort(o); got != port {
		t.Fatalf("recorded port: got %s, want %s", got, port)
	}
	if got := recordedPort(options{port: "9001", portGiven: true, tokenFile: o.tokenFile}); got != "9001" {
		t.Fatalf("explicit --port must win, got %s", got)
	}
	remove()
	if _, err := os.Stat(portFilePath(o)); !os.IsNotExist(err) {
		t.Fatalf("port file stays after the app ends: %v", err)
	}
	if got := recordedPort(o); got != "8667" {
		t.Fatalf("no file: got %s", got)
	}
}

func TestRecordedPortIgnoresADeadPort(t *testing.T) {
	ln, err := net.Listen("tcp4", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	o := options{port: "8667", tokenFile: filepath.Join(t.TempDir(), "app-token")}
	recordPort(o, ln)
	_ = ln.Close()
	if got := recordedPort(o); got != "8667" {
		t.Fatalf("stale file must be ignored, got %s", got)
	}
}
