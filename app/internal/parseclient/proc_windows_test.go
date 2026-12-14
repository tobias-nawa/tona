// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
//go:build windows

package parseclient

import (
	"strings"
	"syscall"
	"testing"
	"unsafe"
)

func TestAppContainerWin32ABISizes(t *testing.T) {
	if unsafe.Sizeof(uintptr(0)) != 8 {
		t.Skip("64-bit Windows ABI size checks")
	}
	if got := unsafe.Sizeof(winSecurityCapabilities{}); got != 24 {
		t.Fatalf("sizeof(winSecurityCapabilities) = %d, want 24", got)
	}
	if got := unsafe.Sizeof(winStartupInfoEx{}); got != 112 {
		t.Fatalf("sizeof(winStartupInfoEx) = %d, want 112", got)
	}
	if got := unsafe.Sizeof(winTrusteeW{}); got != 32 {
		t.Fatalf("sizeof(winTrusteeW) = %d, want 32", got)
	}
	if got := unsafe.Sizeof(winExplicitAccessW{}); got != 48 {
		t.Fatalf("sizeof(winExplicitAccessW) = %d, want 48", got)
	}
	if got := unsafe.Sizeof(winJobBasicLimitInfo{}); got != 64 {
		t.Fatalf("sizeof(winJobBasicLimitInfo) = %d, want 64", got)
	}
	if got := unsafe.Sizeof(winIOCounters{}); got != 48 {
		t.Fatalf("sizeof(winIOCounters) = %d, want 48", got)
	}
	if got := unsafe.Sizeof(winJobExtendedLimitInfo{}); got != 144 {
		t.Fatalf("sizeof(winJobExtendedLimitInfo) = %d, want 144", got)
	}
}

func TestEnsureAppContainerSIDIdempotent(t *testing.T) {
	sid1, err := ensureAppContainerSID()
	if err != nil {
		t.Fatalf("ensureAppContainerSID first call: %v", err)
	}
	defer freeWinSID(sid1)
	if sid1 == 0 {
		t.Fatal("expected non-zero AppContainer SID")
	}

	sid2, err := ensureAppContainerSID()
	if err != nil {
		t.Fatalf("ensureAppContainerSID second call: %v", err)
	}
	defer freeWinSID(sid2)
	if sid2 == 0 {
		t.Fatal("expected non-zero derived AppContainer SID")
	}
}

func TestCreateSandboxJobObject(t *testing.T) {
	job, err := createSandboxJobObject()
	if err != nil {
		t.Fatalf("createSandboxJobObject: %v", err)
	}
	if job == 0 {
		t.Fatal("expected non-zero job handle")
	}
	if err := syscall.CloseHandle(job); err != nil {
		t.Fatalf("CloseHandle: %v", err)
	}
}

func TestBuildMinimalWindowsEnvStripsSecrets(t *testing.T) {
	t.Setenv("TONA_SECRET_TOKEN", "super-secret")
	raw := buildMinimalWindowsEnv()
	if len(raw) < 2 || raw[len(raw)-1] != 0 || raw[len(raw)-2] != 0 {
		t.Fatalf("environment block must be double-NUL terminated: %v", raw)
	}
	decoded := syscall.UTF16ToString(raw)
	if strings.Contains(decoded, "TONA_SECRET_TOKEN") {
		t.Fatalf("secret leaked into child environment: %q", decoded)
	}
}
