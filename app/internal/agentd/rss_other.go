// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
//go:build !linux

package agentd

import "runtime"

// currentRSSBytes returns Go runtime system memory bytes on non-Linux hosts without cgo.
func currentRSSBytes() uint64 {
	var ms runtime.MemStats
	runtime.ReadMemStats(&ms)
	return ms.Sys
}
