// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
//go:build windows

package parseclient

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"sync"
	"syscall"
	"unsafe"

	"golang.org/x/sys/windows"
)

const (
	winAppContainerProfileName = "Tona.Parse.Sandbox"
	winAppContainerDisplayName = "Tona Document Parser Sandbox"
	winAppContainerDescription = "Zero-capability sandbox for tona-parse"

	// HRESULT_FROM_WIN32(ERROR_ALREADY_EXISTS) from CreateAppContainerProfile (userenv.h).
	winHResultAlreadyExists  = uint32(0x800700B7)
	winErrAccessDenied       = syscall.Errno(5)
	winErrInsufficientBuffer = syscall.Errno(122)

	// Win32 ACL constants (accctrl.h, winnt.h).
	winSEFileObject      = 1
	winDACLSecurityInfo  = 0x00000004
	winGrantAccess       = 1
	winNoInheritance     = 0
	winNoMultipleTrustee = 0
	winTrusteeIsSID      = 0
	winTrusteeIsUnknown  = 0
	// FILE_GENERIC_READ (0x00120089) | FILE_GENERIC_EXECUTE (0x001200A0).
	winFileReadExec = 0x001200A9

	// Win32 process creation and startup attribute constants (winbase.h).
	winProcThreadAttrHandleList   = 0x00020002
	winProcThreadAttrSecurityCap  = 0x00020009
	winCreateSuspended            = 0x00000004
	winCreateUnicodeEnv           = 0x00000400
	winExtendedStartupInfoPresent = 0x00080000
	winCreateNoWindow             = 0x08000000
	winHandleFlagInherit          = 0x00000001
	winStartFUseShowWindow        = 0x00000001
	winStartFUseStdHandles        = 0x00000100
	winSWHide                     = 0

	// Win32 Job Object limits matching app/parse/internal/sandbox/sandbox_windows.go (winnt.h).
	winJobBasicUIRestrictionsClass = 4
	winJobExtendedLimitInfoClass   = 9
	winJobLimitProcessTime         = 0x00000002
	winJobLimitActiveProcess       = 0x00000008
	winJobLimitProcessMemory       = 0x00000100
	winJobLimitDieOnUnhandled      = 0x00000400
	winJobLimitKillOnJobClose      = 0x00002000
	winJobUILimitAll               = 0x000000FF
	winLimitProcessMemoryBytes     = uintptr(2) << 30
	winLimitProcessUserTime100     = int64(55) * 10_000_000
)

// Win32 SECURITY_CAPABILITIES (winnt.h, 24 bytes on 64-bit Windows).
type winSecurityCapabilities struct {
	AppContainerSid uintptr
	Capabilities    uintptr
	CapabilityCount uint32
	Reserved        uint32
}

// Win32 STARTUPINFOEXW (winbase.h, 112 bytes on 64-bit Windows).
type winStartupInfoEx struct {
	syscall.StartupInfo
	AttributeList *uintptr
}

// Win32 TRUSTEE_W (accctrl.h, 32 bytes on 64-bit Windows).
type winTrusteeW struct {
	MultipleTrustee          uintptr
	MultipleTrusteeOperation uint32
	TrusteeForm              uint32
	TrusteeType              uint32
	Name                     uintptr
}

// Win32 EXPLICIT_ACCESS_W (accctrl.h, 48 bytes on 64-bit Windows).
type winExplicitAccessW struct {
	AccessPermissions uint32
	AccessMode        uint32
	Inheritance       uint32
	Trustee           winTrusteeW
}

// Win32 JOBOBJECT_BASIC_LIMIT_INFORMATION (winnt.h, 64 bytes on 64-bit Windows).
type winJobBasicLimitInfo struct {
	PerProcessUserTimeLimit int64
	PerJobUserTimeLimit     int64
	LimitFlags              uint32
	MinimumWorkingSetSize   uintptr
	MaximumWorkingSetSize   uintptr
	ActiveProcessLimit      uint32
	Affinity                uintptr
	PriorityClass           uint32
	SchedulingClass         uint32
}

// Win32 IO_COUNTERS (winnt.h, 48 bytes).
type winIOCounters struct {
	ReadOperationCount  uint64
	WriteOperationCount uint64
	OtherOperationCount uint64
	ReadTransferCount   uint64
	WriteTransferCount  uint64
	OtherTransferCount  uint64
}

// Win32 JOBOBJECT_EXTENDED_LIMIT_INFORMATION (winnt.h, 144 bytes on 64-bit Windows).
type winJobExtendedLimitInfo struct {
	BasicLimitInformation winJobBasicLimitInfo
	IoInfo                winIOCounters
	ProcessMemoryLimit    uintptr
	JobMemoryLimit        uintptr
	PeakProcessMemoryUsed uintptr
	PeakJobMemoryUsed     uintptr
}

// Win32 JOBOBJECT_BASIC_UI_RESTRICTIONS (winnt.h).
type winJobBasicUIRestrictions struct {
	UIRestrictionsClass uint32
}

var (
	winUserenv             = windows.NewLazySystemDLL("userenv.dll")
	procWinCreateACProfile = winUserenv.NewProc("CreateAppContainerProfile")
	procWinDeriveACSID     = winUserenv.NewProc("DeriveAppContainerSidFromAppContainerName")

	winAdvapi32             = windows.NewLazySystemDLL("advapi32.dll")
	procWinFreeSid          = winAdvapi32.NewProc("FreeSid")
	procWinGetNamedSecInfoW = winAdvapi32.NewProc("GetNamedSecurityInfoW")
	procWinSetEntriesInAclW = winAdvapi32.NewProc("SetEntriesInAclW")
	procWinSetNamedSecInfoW = winAdvapi32.NewProc("SetNamedSecurityInfoW")

	winKernel32               = windows.NewLazySystemDLL("kernel32.dll")
	procWinCreateProcessW     = winKernel32.NewProc("CreateProcessW")
	procWinInitProcAttrList   = winKernel32.NewProc("InitializeProcThreadAttributeList")
	procWinUpdateProcAttr     = winKernel32.NewProc("UpdateProcThreadAttribute")
	procWinDeleteProcAttrList = winKernel32.NewProc("DeleteProcThreadAttributeList")
	procWinSetHandleInfo      = winKernel32.NewProc("SetHandleInformation")
	procWinResumeThread       = winKernel32.NewProc("ResumeThread")
	procWinCreateJobObjectW   = winKernel32.NewProc("CreateJobObjectW")
	procWinSetInfoJobObject   = winKernel32.NewProc("SetInformationJobObject")
	procWinAssignProcessJob   = winKernel32.NewProc("AssignProcessToJobObject")
	procWinTerminateJob       = winKernel32.NewProc("TerminateJobObject")

	acACLGuard     sync.Mutex
	acGrantedFiles = map[string]bool{}
)

// ensureAppContainerSID creates or derives the deterministic zero-capability AppContainer SID.
// The caller must free the returned PSID with freeWinSID.
func ensureAppContainerSID() (uintptr, error) {
	name, err := syscall.UTF16PtrFromString(winAppContainerProfileName)
	if err != nil {
		return 0, err
	}
	display, err := syscall.UTF16PtrFromString(winAppContainerDisplayName)
	if err != nil {
		return 0, err
	}
	desc, err := syscall.UTF16PtrFromString(winAppContainerDescription)
	if err != nil {
		return 0, err
	}
	var sid uintptr
	r, _, _ := procWinCreateACProfile.Call(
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
	if hr != winHResultAlreadyExists {
		return 0, fmt.Errorf("CreateAppContainerProfile failed: HRESULT 0x%08x", hr)
	}
	r, _, _ = procWinDeriveACSID.Call(
		uintptr(unsafe.Pointer(name)),
		uintptr(unsafe.Pointer(&sid)),
	)
	if uint32(r) != 0 || sid == 0 {
		return 0, fmt.Errorf("DeriveAppContainerSidFromAppContainerName failed: HRESULT 0x%08x", uint32(r))
	}
	return sid, nil
}

func freeWinSID(sid uintptr) {
	if sid != 0 {
		_, _, _ = procWinFreeSid.Call(sid)
	}
}

// grantAppContainerReadExec grants FILE_GENERIC_READ | FILE_GENERIC_EXECUTE to acSid on ONLY the
// parser executable file itself and an adjacent pdfium.dll (if present), never on parent directories.
func grantAppContainerReadExec(binary string, acSid uintptr) error {
	targets := []string{binary}
	pdfium := filepath.Join(filepath.Dir(binary), "pdfium.dll")
	if info, err := os.Stat(pdfium); err == nil && info.Mode().IsRegular() {
		targets = append(targets, pdfium)
	}
	acACLGuard.Lock()
	defer acACLGuard.Unlock()
	for _, target := range targets {
		clean := filepath.Clean(target)
		if acGrantedFiles[clean] {
			continue
		}
		info, err := os.Stat(clean)
		if err != nil || !info.Mode().IsRegular() {
			continue
		}
		if err := grantFileReadExecToSID(clean, acSid); err != nil {
			if errors.Is(err, winErrAccessDenied) {
				// System install directories (such as Program Files) already grant ALL APPLICATION PACKAGES RX.
				acGrantedFiles[clean] = true
				continue
			}
			return fmt.Errorf("grant AppContainer read/execute on %s: %w", filepath.Base(clean), err)
		}
		acGrantedFiles[clean] = true
	}
	return nil
}

func grantFileReadExecToSID(path string, sid uintptr) error {
	pathUTF16, err := syscall.UTF16FromString(path)
	if err != nil {
		return err
	}
	var oldDacl, secDesc uintptr
	r, _, _ := procWinGetNamedSecInfoW.Call(
		uintptr(unsafe.Pointer(&pathUTF16[0])),
		winSEFileObject,
		winDACLSecurityInfo,
		0, 0,
		uintptr(unsafe.Pointer(&oldDacl)),
		0,
		uintptr(unsafe.Pointer(&secDesc)),
	)
	if r != 0 {
		return syscall.Errno(r)
	}
	if secDesc != 0 {
		defer func() { _, _ = syscall.LocalFree(syscall.Handle(secDesc)) }()
	}

	ea := winExplicitAccessW{
		AccessPermissions: winFileReadExec,
		AccessMode:        winGrantAccess,
		Inheritance:       winNoInheritance,
		Trustee: winTrusteeW{
			MultipleTrusteeOperation: winNoMultipleTrustee,
			TrusteeForm:              winTrusteeIsSID,
			TrusteeType:              winTrusteeIsUnknown,
			Name:                     sid,
		},
	}
	var newDacl uintptr
	r, _, _ = procWinSetEntriesInAclW.Call(
		1,
		uintptr(unsafe.Pointer(&ea)),
		oldDacl,
		uintptr(unsafe.Pointer(&newDacl)),
	)
	runtime.KeepAlive(&ea)
	if r != 0 {
		return syscall.Errno(r)
	}
	if newDacl != 0 {
		defer func() { _, _ = syscall.LocalFree(syscall.Handle(newDacl)) }()
	}

	r, _, _ = procWinSetNamedSecInfoW.Call(
		uintptr(unsafe.Pointer(&pathUTF16[0])),
		winSEFileObject,
		winDACLSecurityInfo,
		0, 0,
		newDacl,
		0,
	)
	runtime.KeepAlive(pathUTF16)
	if r != 0 {
		return syscall.Errno(r)
	}
	return nil
}

func createSandboxJobObject() (syscall.Handle, error) {
	h, _, err := procWinCreateJobObjectW.Call(0, 0)
	if h == 0 {
		return 0, fmt.Errorf("CreateJobObjectW failed: %w", err)
	}
	ok := false
	defer func() {
		if !ok {
			_ = syscall.CloseHandle(syscall.Handle(h))
		}
	}()
	info := winJobExtendedLimitInfo{
		BasicLimitInformation: winJobBasicLimitInfo{
			PerProcessUserTimeLimit: winLimitProcessUserTime100,
			LimitFlags: winJobLimitProcessTime |
				winJobLimitActiveProcess |
				winJobLimitProcessMemory |
				winJobLimitDieOnUnhandled |
				winJobLimitKillOnJobClose,
			ActiveProcessLimit: 1,
		},
		ProcessMemoryLimit: winLimitProcessMemoryBytes,
	}
	r, _, err := procWinSetInfoJobObject.Call(
		h,
		winJobExtendedLimitInfoClass,
		uintptr(unsafe.Pointer(&info)),
		unsafe.Sizeof(info),
	)
	if r == 0 {
		return 0, fmt.Errorf("SetInformationJobObject(extended) failed: %w", err)
	}
	ui := winJobBasicUIRestrictions{UIRestrictionsClass: winJobUILimitAll}
	r, _, err = procWinSetInfoJobObject.Call(
		h,
		winJobBasicUIRestrictionsClass,
		uintptr(unsafe.Pointer(&ui)),
		unsafe.Sizeof(ui),
	)
	if r == 0 {
		return 0, fmt.Errorf("SetInformationJobObject(UI) failed: %w", err)
	}
	ok = true
	return syscall.Handle(h), nil
}
