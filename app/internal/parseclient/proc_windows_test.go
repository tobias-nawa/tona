// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
//go:build windows

package parseclient

import (
	"syscall"
	"testing"
	"unsafe"
)

func TestCreateUntrustedToken(t *testing.T) {
	if got := unsafe.Sizeof(winMandatorySID{}); got != 12 {
		t.Fatalf("sizeof(winMandatorySID) = %d, want 12", got)
	}
	if got := unsafe.Sizeof(winTokenMandatoryLabel{}); got != 16 {
		t.Fatalf("sizeof(winTokenMandatoryLabel) = %d, want 16", got)
	}
	tok, err := createUntrustedToken()
	if err != nil {
		t.Fatalf("createUntrustedToken: %v", err)
	}
	if tok == 0 {
		t.Fatal("expected non-zero restricted token handle")
	}
	if err := syscall.CloseHandle(syscall.Handle(tok)); err != nil {
		t.Fatalf("CloseHandle: %v", err)
	}
}
