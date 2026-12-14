// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
//go:build windows

package sandbox

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"sync"
	"syscall"
	"unsafe"
)

const (
	acProfileName = "Tona.Parse.Sandbox"
	acDisplayName = "Tona Document Parser Sandbox"
	acDescription = "Zero-capability sandbox for tona-parse"

	// HRESULT_FROM_WIN32(ERROR_ALREADY_EXISTS) from CreateAppContainerProfile (userenv.h).
	acHResultAlreadyExists  = uint32(0x800700B7)
	acErrInsufficientBuffer = syscall.Errno(122)

	// Win32 ACL constants (accctrl.h, winnt.h).
	acSEFileObject      = 1
	acDACLSecurityInfo  = 0x00000004
	acGrantAccess       = 1
	acNoInheritance     = 0
	acNoMultipleTrustee = 0
	acTrusteeIsSID      = 0
	acTrusteeIsUnknown  = 0
	acFileReadExec      = 0x001200A9 // FILE_GENERIC_READ | FILE_GENERIC_EXECUTE

	// Win32 process creation and attribute list constants (winbase.h).
	acProcThreadAttrHandleList   = 0x00020002
	acProcThreadAttrSecurityCap  = 0x00020009
	acCreateSuspended            = 0x00000004
	acCreateUnicodeEnv           = 0x00000400
	acExtendedStartupInfoPresent = 0x00080000
	acCreateNoWindow             = 0x08000000
	acHandleFlagInherit          = 0x00000001
	acStartFUseShowWindow        = 0x00000001
	acStartFUseStdHandles        = 0x00000100
	acSWHide                     = 0
)

// Win32 SECURITY_CAPABILITIES (winnt.h, 24 bytes on 64-bit Windows).
type acSecurityCapabilities struct {
	AppContainerSid uintptr
	Capabilities    uintptr
	CapabilityCount uint32
	Reserved        uint32
}

// Win32 STARTUPINFOEXW (winbase.h, 112 bytes on 64-bit Windows).
type acStartupInfoEx struct {
	syscall.StartupInfo
	AttributeList *uintptr
}

// Win32 TRUSTEE_W (accctrl.h, 32 bytes on 64-bit Windows).
type acTrusteeW struct {
	MultipleTrustee          uintptr
	MultipleTrusteeOperation uint32
	TrusteeForm              uint32
	TrusteeType              uint32
	Name                     uintptr
}

// Win32 EXPLICIT_ACCESS_W (accctrl.h, 48 bytes on 64-bit Windows).
type acExplicitAccessW struct {
	AccessPermissions uint32
	AccessMode        uint32
	Inheritance       uint32
	Trustee           acTrusteeW
}

var (
	userenv             = syscall.NewLazyDLL("userenv.dll")
	procCreateACProfile = userenv.NewProc("CreateAppContainerProfile")
	procDeriveACSID     = userenv.NewProc("DeriveAppContainerSidFromAppContainerName")

	procFreeSid          = advapi32.NewProc("FreeSid")
	procGetNamedSecInfoW = advapi32.NewProc("GetNamedSecurityInfoW")
	procSetEntriesInAclW = advapi32.NewProc("SetEntriesInAclW")
	procSetNamedSecInfoW = advapi32.NewProc("SetNamedSecurityInfoW")

	procCreateProcessW     = kernel32.NewProc("CreateProcessW")
	procInitProcAttrList   = kernel32.NewProc("InitializeProcThreadAttributeList")
	procUpdateProcAttr     = kernel32.NewProc("UpdateProcThreadAttribute")
	procDeleteProcAttrList = kernel32.NewProc("DeleteProcThreadAttributeList")
	procSetHandleInfo      = kernel32.NewProc("SetHandleInformation")
	procResumeThread       = kernel32.NewProc("ResumeThread")
	procTerminateJobObject = kernel32.NewProc("TerminateJobObject")

	acGrantMu    sync.Mutex
	acGrantCache = map[string]bool{}
)

func ensureAppContainerSID() (uintptr, error) {
	name, err := syscall.UTF16PtrFromString(acProfileName)
	if err != nil {
		return 0, err
	}
	display, err := syscall.UTF16PtrFromString(acDisplayName)
	if err != nil {
		return 0, err
	}
	desc, err := syscall.UTF16PtrFromString(acDescription)
	if err != nil {
		return 0, err
	}
	var sid uintptr
	r, _, _ := procCreateACProfile.Call(
		uintptr(unsafe.Pointer(name)),
		uintptr(unsafe.Pointer(display)),
		uintptr(unsafe.Pointer(desc)),
		0, 0,
		uintptr(unsafe.Pointer(&sid)),
	)
	hr := uint32(r)
	if hr == 0 {
		if sid == 0 {
			return 0, errors.New("CreateAppContainerProfile returned nil SID")
		}
		return sid, nil
	}
	if hr != acHResultAlreadyExists {
		return 0, fmt.Errorf("CreateAppContainerProfile failed: HRESULT 0x%08x", hr)
	}
	r, _, _ = procDeriveACSID.Call(uintptr(unsafe.Pointer(name)), uintptr(unsafe.Pointer(&sid)))
	if uint32(r) != 0 || sid == 0 {
		return 0, fmt.Errorf("DeriveAppContainerSidFromAppContainerName failed: HRESULT 0x%08x", uint32(r))
	}
	return sid, nil
}

func freeSID(sid uintptr) {
	if sid != 0 {
		_, _, _ = procFreeSid.Call(sid)
	}
}

func grantBinaryReadExec(binary string, acSid uintptr) error {
	targets := []string{binary}
	pdfium := filepath.Join(filepath.Dir(binary), "pdfium.dll")
	if info, err := os.Stat(pdfium); err == nil && info.Mode().IsRegular() {
		targets = append(targets, pdfium)
	}
	acGrantMu.Lock()
	defer acGrantMu.Unlock()
	for _, target := range targets {
		clean := filepath.Clean(target)
		if acGrantCache[clean] {
			continue
		}
		info, err := os.Stat(clean)
		if err != nil || !info.Mode().IsRegular() {
			continue
		}
		if err := grantFileACL(clean, acSid); err != nil && !errors.Is(err, errAccessDenied) {
			return fmt.Errorf("grant AppContainer read/execute on %s: %w", filepath.Base(clean), err)
		}
		acGrantCache[clean] = true
	}
	return nil
}

func grantFileACL(path string, sid uintptr) error {
	pathUTF16, err := syscall.UTF16FromString(path)
	if err != nil {
		return err
	}
	var oldDacl, secDesc uintptr
	r, _, _ := procGetNamedSecInfoW.Call(
		uintptr(unsafe.Pointer(&pathUTF16[0])),
		acSEFileObject, acDACLSecurityInfo,
		0, 0,
		uintptr(unsafe.Pointer(&oldDacl)), 0,
		uintptr(unsafe.Pointer(&secDesc)),
	)
	if r != 0 {
		return syscall.Errno(r)
	}
	if secDesc != 0 {
		defer func() { _, _ = syscall.LocalFree(syscall.Handle(secDesc)) }()
	}
	ea := acExplicitAccessW{
		AccessPermissions: acFileReadExec,
		AccessMode:        acGrantAccess,
		Inheritance:       acNoInheritance,
		Trustee: acTrusteeW{
			MultipleTrusteeOperation: acNoMultipleTrustee,
			TrusteeForm:              acTrusteeIsSID,
			TrusteeType:              acTrusteeIsUnknown,
			Name:                     sid,
		},
	}
	var newDacl uintptr
	r, _, _ = procSetEntriesInAclW.Call(1, uintptr(unsafe.Pointer(&ea)), oldDacl, uintptr(unsafe.Pointer(&newDacl)))
	runtime.KeepAlive(&ea)
	if r != 0 {
		return syscall.Errno(r)
	}
	if newDacl != 0 {
		defer func() { _, _ = syscall.LocalFree(syscall.Handle(newDacl)) }()
	}
	r, _, _ = procSetNamedSecInfoW.Call(
		uintptr(unsafe.Pointer(&pathUTF16[0])),
		acSEFileObject, acDACLSecurityInfo,
		0, 0, newDacl, 0,
	)
	runtime.KeepAlive(pathUTF16)
	if r != 0 {
		return syscall.Errno(r)
	}
	return nil
}

func createParentJobObject() (syscall.Handle, error) {
	h, _, err := procCreateJobObjectW.Call(0, 0)
	if h == 0 {
		return 0, fmt.Errorf("CreateJobObjectW failed: %w", err)
	}
	ok := false
	defer func() {
		if !ok {
			_ = syscall.CloseHandle(syscall.Handle(h))
		}
	}()
	info := defaultJobLimits()
	r, _, err := procSetInformationJobObject.Call(h, uintptr(jobObjectExtendedLimitInformation), uintptr(unsafe.Pointer(&info)), unsafe.Sizeof(info))
	if r == 0 {
		return 0, fmt.Errorf("SetInformationJobObject(extended) failed: %w", err)
	}
	ui := jobBasicUIRestrictions{UIRestrictionsClass: jobUILimitAll}
	r, _, err = procSetInformationJobObject.Call(h, uintptr(jobObjectBasicUIRestrictions), uintptr(unsafe.Pointer(&ui)), unsafe.Sizeof(ui))
	if r == 0 {
		return 0, fmt.Errorf("SetInformationJobObject(UI) failed: %w", err)
	}
	ok = true
	return syscall.Handle(h), nil
}
