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

func TestMandatoryLabelABI(t *testing.T) {
	if got := unsafe.Sizeof(mandatorySID{}); got != 12 {
		t.Fatalf("sizeof(mandatorySID) = %d, want 12", got)
	}
	if got := unsafe.Sizeof(tokenMandatoryLabel{}); got != 16 {
		t.Fatalf("sizeof(tokenMandatoryLabel) = %d, want 16", got)
	}
	buf := untrustedMandatoryLabel()
	if buf == nil {
		t.Fatal("untrustedMandatoryLabel returned nil")
	}
	if got, want := unsafe.Offsetof(buf.Sid), unsafe.Sizeof(buf.Label); got != want {
		t.Fatalf("offsetof(mandatoryLabelBuf.Sid) = %d, want %d", got, want)
	}
	if buf.Label.Label.Sid != &buf.Sid || buf.Label.Label.Attributes != seGroupIntegrity {
		t.Fatalf("unexpected mandatory label: %+v", buf)
	}
	if buf.Sid.Revision != 1 || buf.Sid.SubAuthorityCount != 1 || buf.Sid.IdentifierAuthority[5] != 16 || buf.Sid.SubAuthority[0] != 0 {
		t.Fatalf("unexpected untrusted SID: %+v", buf.Sid)
	}
}

func TestAppContainerABIAndSID(t *testing.T) {
	if unsafe.Sizeof(uintptr(0)) == 8 {
		if got := unsafe.Sizeof(acSecurityCapabilities{}); got != 24 {
			t.Fatalf("sizeof(acSecurityCapabilities) = %d, want 24", got)
		}
		if got := unsafe.Sizeof(acStartupInfoEx{}); got != 112 {
			t.Fatalf("sizeof(acStartupInfoEx) = %d, want 112", got)
		}
		if got := unsafe.Sizeof(acTrusteeW{}); got != 32 {
			t.Fatalf("sizeof(acTrusteeW) = %d, want 32", got)
		}
		if got := unsafe.Sizeof(acExplicitAccessW{}); got != 48 {
			t.Fatalf("sizeof(acExplicitAccessW) = %d, want 48", got)
		}
	}
	if isAppContainerProcess() {
		t.Fatal("test runner should not already be in an AppContainer")
	}
	sid, err := ensureAppContainerSID()
	if err != nil {
		t.Fatalf("ensureAppContainerSID: %v", err)
	}
	defer freeSID(sid)
	if sid == 0 {
		t.Fatal("expected non-zero AppContainer SID")
	}
}

func TestLoadSystemDLLRejectsPaths(t *testing.T) {
	for _, bad := range []string{"", `..\userenv.dll`, `C:\Windows\System32\userenv.dll`, "sub/userenv.dll"} {
		if _, err := loadSystemDLL(bad); err == nil {
			t.Fatalf("loadSystemDLL(%q) unexpectedly succeeded", bad)
		}
	}
	for _, dll := range []*lazySystemDLL{kernel32, advapi32, userenv} {
		if err := dll.Load(); err != nil {
			t.Fatalf("Load(%s): %v", dll.name, err)
		}
	}
}
