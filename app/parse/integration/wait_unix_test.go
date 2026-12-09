// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
//go:build (linux || darwin) && cgo

package integration

import (
	"os"
	"syscall"
)

func extractSignal(state *os.ProcessState) (bool, int) {
	if ws, ok := state.Sys().(syscall.WaitStatus); ok && ws.Signaled() {
		return true, int(ws.Signal())
	}
	return false, 0
}
