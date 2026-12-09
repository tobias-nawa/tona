// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
//go:build windows

package sandbox

import (
	"testing"
	"unsafe"
)

func TestJobExtendedLimitInfoABI(t *testing.T) {
	// Win32 x64/arm64 ABI layout: 64-byte basic info + 48-byte IO counters + 32-byte memory fields = 144 bytes.
	if got := unsafe.Sizeof(jobBasicLimitInfo{}); got != 64 {
		t.Fatalf("sizeof(jobBasicLimitInfo) = %d, want 64", got)
	}
	if got := unsafe.Sizeof(ioCounters{}); got != 48 {
		t.Fatalf("sizeof(ioCounters) = %d, want 48", got)
	}
	if got := unsafe.Sizeof(jobExtendedLimitInfo{}); got != 144 {
		t.Fatalf("sizeof(jobExtendedLimitInfo) = %d, want 144", got)
	}
	lim := defaultJobLimits()
	if lim.BasicLimitInformation.ActiveProcessLimit != 1 || lim.ProcessMemoryLimit != limitProcessMemoryBytes {
		t.Fatalf("unexpected default job limits: %+v", lim)
	}
}
