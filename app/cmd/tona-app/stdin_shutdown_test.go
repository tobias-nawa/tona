// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package main

import (
	"context"
	"io"
	"testing"
	"time"
)

func TestShutdownContextCancelsOnStdinEOFWhenEnabled(t *testing.T) {
	pr, pw := io.Pipe()
	ctx, cancel := shutdownContext(context.Background(), pr, true)
	defer cancel()

	select {
	case <-ctx.Done():
		t.Fatal("context cancelled before stdin closed")
	default:
	}

	if err := pw.Close(); err != nil {
		t.Fatal(err)
	}
	select {
	case <-ctx.Done():
	case <-time.After(2 * time.Second):
		t.Fatal("context did not cancel after stdin EOF")
	}
}

func TestShutdownContextIgnoresStdinEOFWhenDisabled(t *testing.T) {
	pr, pw := io.Pipe()
	_ = pw.Close()
	ctx, cancel := shutdownContext(context.Background(), pr, false)
	defer cancel()

	select {
	case <-ctx.Done():
		t.Fatal("context must not cancel on stdin EOF when disabled")
	case <-time.After(50 * time.Millisecond):
	}
}
