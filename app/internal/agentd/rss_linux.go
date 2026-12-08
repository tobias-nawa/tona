// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
//go:build linux

package agentd

import (
	"os"
	"runtime"
	"strconv"
	"strings"
)

// currentRSSBytes reads resident set size from /proc/self/statm (zero cgo, zero dependencies).
func currentRSSBytes() uint64 {
	raw, err := os.ReadFile("/proc/self/statm")
	if err == nil {
		fields := strings.Fields(string(raw))
		if len(fields) >= 2 {
			if pages, err := strconv.ParseUint(fields[1], 10, 64); err == nil {
				return pages * uint64(os.Getpagesize())
			}
		}
	}
	var ms runtime.MemStats
	runtime.ReadMemStats(&ms)
	return ms.Sys
}
