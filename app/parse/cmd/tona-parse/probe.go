// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
//go:build probe

package main

import (
	"fmt"
	"net"
	"os"
	"os/exec"
	"strconv"
	"time"
)

// The test build adds `tona-parse --kind x PROBE ARG`: after the sandbox is on, it tries one thing a hostile file
// might, and prints ALLOWED when it worked. integration/sandbox*_test.go runs every probe and fails on ALLOWED.
func init() {
	probe = runProbe
	wallLimit = 3 * time.Second
}

var probes = map[string]func(arg string) error{
	"read":  func(a string) error { _, err := os.ReadFile(a); return err },
	"list":  func(a string) error { _, err := os.ReadDir(a); return err },
	"write": func(a string) error { return os.WriteFile(a, []byte("x"), 0o600) },
	"tcp":   probeTCP,
	"udp":   probeUDP,
	"exec":  func(a string) error { return exec.Command(a).Run() },
	"alloc": probeAlloc,
	"hang":  func(string) error { select {} },
}

func runProbe(args []string) int {
	fn, ok := probes[args[0]]
	if !ok {
		fmt.Println("unknown probe")
		return 2
	}
	arg := ""
	if len(args) > 1 {
		arg = args[1]
	}
	if err := fn(arg); err != nil {
		fmt.Println("BLOCKED", err)
		return 0
	}
	fmt.Println("ALLOWED")
	return 0
}

func probeTCP(addr string) error {
	c, err := net.DialTimeout("tcp", addr, time.Second)
	if err == nil {
		c.Close()
	}
	return err
}

func probeUDP(addr string) error {
	c, err := net.Dial("udp", addr)
	if err != nil {
		return err
	}
	defer c.Close()
	_, err = c.Write([]byte("x"))
	return err
}

// probeAlloc touches the given number of MiB; the memory limit of the sandbox must stop it.
func probeAlloc(mib string) error {
	n, _ := strconv.Atoi(mib)
	buf := make([]byte, n<<20)
	for i := 0; i < len(buf); i += 4096 {
		buf[i] = 1
	}
	return nil
}
