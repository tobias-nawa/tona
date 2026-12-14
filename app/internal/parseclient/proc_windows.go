// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
//go:build windows

package parseclient

import (
	"fmt"
	"os/exec"
	"runtime"
	"syscall"
	"unsafe"
)

const (
	// Win32 token access masks and restricted token flags (winnt.h).
	winTokenAssignPrimary  = 0x0001
	winTokenDuplicate      = 0x0002
	winTokenQuery          = 0x0008
	winTokenAdjustDefault  = 0x0080
	winDisableMaxPrivilege = 0x0001
	winTokenIntegrityLevel = 25
	winSEGroupIntegrity    = 0x00000020
)

// Win32 SID with one subauthority (12 bytes): S-1-16-0x0 (Untrusted Mandatory Level).
type winMandatorySID struct {
	Revision            byte
	SubAuthorityCount   byte
	IdentifierAuthority [6]byte
	SubAuthority        [1]uint32
}

type winSIDAndAttributes struct {
	Sid        *winMandatorySID
	Attributes uint32
}

type winTokenMandatoryLabel struct {
	Label winSIDAndAttributes
}

type winMandatoryLabelBuf struct {
	Label winTokenMandatoryLabel
	Sid   winMandatorySID
}

var (
	winKernel32              = syscall.NewLazyDLL("kernel32.dll")
	procWinGetCurrentProcess = winKernel32.NewProc("GetCurrentProcess")
	winAdvapi32              = syscall.NewLazyDLL("advapi32.dll")
	procWinOpenProcessToken  = winAdvapi32.NewProc("OpenProcessToken")
	procWinCreateRestricted  = winAdvapi32.NewProc("CreateRestrictedToken")
	procWinSetTokenInfo      = winAdvapi32.NewProc("SetTokenInformation")
)

// configureChildProcess attaches a restricted Untrusted-IL token so tona-parse.exe starts confined
// before executing its first instruction.
func configureChildProcess(cmd *exec.Cmd) (func(), error) {
	tok, err := createUntrustedToken()
	if err != nil {
		return nil, err
	}
	cmd.SysProcAttr = &syscall.SysProcAttr{
		Token:      tok,
		HideWindow: true,
	}
	return func() { _ = syscall.CloseHandle(syscall.Handle(tok)) }, nil
}

func createUntrustedToken() (syscall.Token, error) {
	self, _, _ := procWinGetCurrentProcess.Call()
	var curTok syscall.Handle
	access := uintptr(winTokenDuplicate | winTokenAssignPrimary | winTokenQuery | winTokenAdjustDefault)
	r, _, err := procWinOpenProcessToken.Call(self, access, uintptr(unsafe.Pointer(&curTok)))
	if r == 0 {
		return 0, fmt.Errorf("OpenProcessToken failed: %w", err)
	}
	defer func() { _ = syscall.CloseHandle(curTok) }()

	var restricted syscall.Handle
	r, _, err = procWinCreateRestricted.Call(
		uintptr(curTok),
		uintptr(winDisableMaxPrivilege),
		0, 0, 0, 0, 0, 0,
		uintptr(unsafe.Pointer(&restricted)),
	)
	if r == 0 {
		return 0, fmt.Errorf("CreateRestrictedToken failed: %w", err)
	}
	ok := false
	defer func() {
		if !ok {
			_ = syscall.CloseHandle(restricted)
		}
	}()

	buf := winMandatoryLabelBuf{
		Sid: winMandatorySID{
			Revision:            1,
			SubAuthorityCount:   1,
			IdentifierAuthority: [6]byte{0, 0, 0, 0, 0, 16}, // SECURITY_MANDATORY_LABEL_AUTHORITY
			SubAuthority:        [1]uint32{0},               // SECURITY_MANDATORY_UNTRUSTED_RID
		},
	}
	buf.Label.Label.Sid = &buf.Sid
	buf.Label.Label.Attributes = winSEGroupIntegrity
	r, _, err = procWinSetTokenInfo.Call(
		uintptr(restricted),
		uintptr(winTokenIntegrityLevel),
		uintptr(unsafe.Pointer(&buf.Label)),
		unsafe.Sizeof(buf.Label)+unsafe.Sizeof(buf.Sid),
	)
	runtime.KeepAlive(&buf)
	if r == 0 {
		return 0, fmt.Errorf("SetTokenInformation(TokenIntegrityLevel) failed: %w", err)
	}
	ok = true
	return syscall.Token(restricted), nil
}
