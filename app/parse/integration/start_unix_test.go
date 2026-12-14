// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
//go:build (linux || darwin) && cgo

package integration

import (
	"bytes"
	"os/exec"
	"testing"
	"time"
)

func startProcess(t *testing.T, bin string, stdin []byte, args ...string) outcome {
	t.Helper()
	cmd := exec.Command(bin, args...)
	cmd.Stdin = bytes.NewReader(stdin)
	var so, se bytes.Buffer
	cmd.Stdout, cmd.Stderr = &so, &se
	done := make(chan error, 1)
	if err := cmd.Start(); err != nil {
		t.Fatal(err)
	}
	go func() { done <- cmd.Wait() }()
	select {
	case <-done:
	case <-time.After(40 * time.Second):
		_ = cmd.Process.Kill()
		t.Fatalf("%v did not end", args)
	}
	signaled, sig := extractSignal(cmd.ProcessState)
	return outcome{
		stdout:   so.String(),
		stderr:   se.String(),
		code:     cmd.ProcessState.ExitCode(),
		signaled: signaled,
		sig:      sig,
	}
}
