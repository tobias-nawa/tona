// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package main

import (
	"context"
	"io"
)

const parentStdinShutdownEnv = "TONA_PARENT_STDIN_SHUTDOWN"

// shutdownContext cancels when parent cancels or, when enabled (set by a supervising `tona app` parent on Windows),
// when stdin reaches EOF so HTTP and SQLite stores close cleanly without TerminateProcess.
func shutdownContext(parent context.Context, stdin io.Reader, enabled bool) (context.Context, context.CancelFunc) {
	ctx, cancel := context.WithCancel(parent)
	if !enabled || stdin == nil {
		return ctx, cancel
	}
	go func() {
		var buf [64]byte
		for {
			_, err := stdin.Read(buf[:])
			if err != nil {
				cancel()
				return
			}
		}
	}()
	return ctx, cancel
}
