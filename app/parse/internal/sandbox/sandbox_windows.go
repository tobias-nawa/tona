// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
//go:build windows

// Package sandbox applies Windows process confinement for tona-parse before any untrusted document bytes are read:
//   - disables OS crash dialogs via SetErrorMode;
//   - assigns the current process to a Win32 Job Object capping committed memory (2 GiB), user CPU time (55 s),
//     and active processes (1, preventing child process creation), with kill-on-close and die-on-unhandled-exception;
//   - enables Job Object UI restrictions blocking clipboard, desktop, and cross-window handle access;
//   - strips token privileges and lowers the process token to Untrusted integrity (S-1-16-0x0), preventing writes
//     to user files, HKCU registry keys, and higher-integrity processes;
//   - applies process mitigation policies (no dynamic code, strict handle checks, no extension points, no remote
//     or low-integrity image loads);
//   - clears all inherited environment variables.
package sandbox

import (
	"errors"
	"fmt"
	"os"
	"runtime"
	"sync"
	"syscall"
	"unsafe"
)

const (
	// Win32 Job Object information classes and flags (winnt.h).
	jobObjectBasicUIRestrictions      = 4
	jobObjectExtendedLimitInformation = 9

	jobLimitProcessTime             = 0x00000002
	jobLimitActiveProcess           = 0x00000008
	jobLimitProcessMemory           = 0x00000100
	jobLimitDieOnUnhandledException = 0x00000400
	jobLimitKillOnJobClose          = 0x00002000

	// All 8 JOB_OBJECT_UILIMIT_* flags (handles, clipboard, system params, display, atoms, desktop, exit).
	jobUILimitAll = 0x000000FF

	// Win32 SetErrorMode flags (errhandlingapi.h): fail fast without interactive error dialogs.
	semFailCriticalErrors = 0x0001
	semNoGPFaultErrorBox  = 0x0002
	semNoOpenFileErrorBox = 0x8000

	// Win32 token access masks and integrity constants (winnt.h).
	tokenQuery            = 0x0008
	tokenAdjustPrivileges = 0x0020
	tokenAdjustDefault    = 0x0080
	tokenIntegrityLevel   = 25
	tokenIsAppContainer   = 29
	seGroupIntegrity      = 0x00000020
	errAccessDenied       = syscall.Errno(5)

	// Win32 PROCESS_MITIGATION_POLICY enum values and flags (winnt.h).
	processDynamicCodePolicy           = 2
	processStrictHandleCheckPolicy     = 3
	processExtensionPointDisablePolicy = 6
	processImageLoadPolicy             = 10

	mitigationProhibitDynamicCode    = 0x00000001
	mitigationStrictHandlePermanent  = 0x00000003 // RaiseExceptionOnInvalidHandleReference | HandleExceptionsPermanentlyEnabled
	mitigationDisableExtensionPoints = 0x00000001
	mitigationNoRemoteOrLowImages    = 0x00000003 // NoRemoteImages | NoLowMandatoryLabelImages

	// Resource caps match sandbox_linux.c: 2 GiB memory limit, 55 s CPU backstop (in 100 ns Win32 ticks).
	limitProcessMemoryBytes = uintptr(2) << 30
	limitProcessUserTime100 = int64(55) * 10_000_000
	exitSandbox             = 3
)

// Win32 JOBOBJECT_BASIC_LIMIT_INFORMATION (winnt.h, 64 bytes on 64-bit Windows).
type jobBasicLimitInfo struct {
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
type ioCounters struct {
	ReadOperationCount  uint64
	WriteOperationCount uint64
	OtherOperationCount uint64
	ReadTransferCount   uint64
	WriteTransferCount  uint64
	OtherTransferCount  uint64
}

// Win32 JOBOBJECT_EXTENDED_LIMIT_INFORMATION (winnt.h, 144 bytes on 64-bit Windows).
type jobExtendedLimitInfo struct {
	BasicLimitInformation jobBasicLimitInfo
	IoInfo                ioCounters
	ProcessMemoryLimit    uintptr
	JobMemoryLimit        uintptr
	PeakProcessMemoryUsed uintptr
	PeakJobMemoryUsed     uintptr
}

// Win32 JOBOBJECT_BASIC_UI_RESTRICTIONS (winnt.h).
type jobBasicUIRestrictions struct {
	UIRestrictionsClass uint32
}

// Win32 SID with one subauthority (12 bytes): S-1-16-0x0 (Untrusted Mandatory Level).
type mandatorySID struct {
	Revision            byte
	SubAuthorityCount   byte
	IdentifierAuthority [6]byte
	SubAuthority        [1]uint32
}

// Win32 SID_AND_ATTRIBUTES (16 bytes on 64-bit Windows).
type sidAndAttributes struct {
	Sid        *mandatorySID
	Attributes uint32
}

// Win32 TOKEN_MANDATORY_LABEL (16 bytes on 64-bit Windows).
type tokenMandatoryLabel struct {
	Label sidAndAttributes
}

// mandatoryLabelBuf keeps TOKEN_MANDATORY_LABEL and its SID in one contiguous allocation.
type mandatoryLabelBuf struct {
	Label tokenMandatoryLabel
	Sid   mandatorySID
}

var (
	kernel32                       = syscall.NewLazyDLL("kernel32.dll")
	procCreateJobObjectW           = kernel32.NewProc("CreateJobObjectW")
	procSetInformationJobObject    = kernel32.NewProc("SetInformationJobObject")
	procAssignProcessToJobObject   = kernel32.NewProc("AssignProcessToJobObject")
	procIsProcessInJob             = kernel32.NewProc("IsProcessInJob")
	procGetCurrentProcess          = kernel32.NewProc("GetCurrentProcess")
	procSetErrorMode               = kernel32.NewProc("SetErrorMode")
	procSetProcessMitigationPolicy = kernel32.NewProc("SetProcessMitigationPolicy")

	advapi32                  = syscall.NewLazyDLL("advapi32.dll")
	procOpenProcessToken      = advapi32.NewProc("OpenProcessToken")
	procGetTokenInformation   = advapi32.NewProc("GetTokenInformation")
	procAdjustTokenPrivileges = advapi32.NewProc("AdjustTokenPrivileges")
	procSetTokenInformation   = advapi32.NewProc("SetTokenInformation")

	applyOnce sync.Once
	// Keep the Job Object handle open until process exit; closing it triggers JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE.
	jobHandle syscall.Handle
	status    = "none"
)

// Apply installs Windows confinement before any untrusted document bytes are read. When launched inside a
// zero-capability AppContainer, it keeps process mitigations, clears the environment, and attaches a Job Object
// only if the parent has not already assigned one. Direct invocations apply a Job Object and Untrusted IL.
func Apply() {
	applyOnce.Do(func() {
		_, _, _ = procSetErrorMode.Call(uintptr(semFailCriticalErrors | semNoGPFaultErrorBox | semNoOpenFileErrorBox))
		if isAppContainerProcess() {
			applyAppContainerHardening()
			return
		}
		if err := applyJobObject(); err != nil {
			fmt.Fprintf(os.Stderr, "tona-parse: sandbox: %v\n", err)
			os.Exit(exitSandbox)
		}
		if err := lowerTokenIntegrity(); err != nil {
			fmt.Fprintf(os.Stderr, "tona-parse: sandbox: %v\n", err)
			os.Exit(exitSandbox)
		}
		mitigations := applyProcessMitigations()
		os.Clearenv()
		if mitigations > 0 {
			status = "job-object+untrusted-il+mitigations+stdio"
		} else {
			status = "job-object+untrusted-il+stdio"
		}
	})
}

func applyAppContainerHardening() {
	if !isInJobObject() {
		if err := applyJobObject(); err != nil && !errors.Is(err, errAccessDenied) {
			fmt.Fprintf(os.Stderr, "tona-parse: sandbox: %v\n", err)
			os.Exit(exitSandbox)
		}
	}
	mitigations := applyProcessMitigations()
	os.Clearenv()
	if mitigations > 0 {
		status = "appcontainer+job-object+mitigations+stdio"
	} else {
		status = "appcontainer+job-object+stdio"
	}
}

func isAppContainerProcess() bool {
	self, _, _ := procGetCurrentProcess.Call()
	var tok syscall.Handle
	r, _, _ := procOpenProcessToken.Call(self, uintptr(tokenQuery), uintptr(unsafe.Pointer(&tok)))
	if r == 0 {
		return false
	}
	defer func() { _ = syscall.CloseHandle(tok) }()
	var isAC uint32
	var retLen uint32
	r, _, _ = procGetTokenInformation.Call(
		uintptr(tok),
		uintptr(tokenIsAppContainer),
		uintptr(unsafe.Pointer(&isAC)),
		unsafe.Sizeof(isAC),
		uintptr(unsafe.Pointer(&retLen)),
	)
	return r != 0 && isAC != 0
}

func isInJobObject() bool {
	self, _, _ := procGetCurrentProcess.Call()
	var inJob int32
	r, _, _ := procIsProcessInJob.Call(self, 0, uintptr(unsafe.Pointer(&inJob)))
	return r != 0 && inJob != 0
}

func applyJobObject() error {
	h, _, err := procCreateJobObjectW.Call(0, 0)
	if h == 0 {
		return fmt.Errorf("CreateJobObjectW failed: %w", err)
	}
	ok := false
	defer func() {
		if !ok {
			_ = syscall.CloseHandle(syscall.Handle(h))
		}
	}()
	info := defaultJobLimits()
	r, _, err := procSetInformationJobObject.Call(
		h,
		uintptr(jobObjectExtendedLimitInformation),
		uintptr(unsafe.Pointer(&info)),
		unsafe.Sizeof(info),
	)
	if r == 0 {
		return fmt.Errorf("SetInformationJobObject(extended limits) failed: %w", err)
	}
	ui := jobBasicUIRestrictions{UIRestrictionsClass: jobUILimitAll}
	r, _, err = procSetInformationJobObject.Call(
		h,
		uintptr(jobObjectBasicUIRestrictions),
		uintptr(unsafe.Pointer(&ui)),
		unsafe.Sizeof(ui),
	)
	if r == 0 {
		return fmt.Errorf("SetInformationJobObject(UI limits) failed: %w", err)
	}
	self, _, _ := procGetCurrentProcess.Call()
	r, _, err = procAssignProcessToJobObject.Call(h, self)
	if r == 0 {
		return fmt.Errorf("AssignProcessToJobObject failed: %w", err)
	}
	ok = true
	jobHandle = syscall.Handle(h)
	return nil
}

// lowerTokenIntegrity disables all privileges on the current process token and drops its mandatory integrity
// level to Untrusted (S-1-16-0x0), which is always permitted unprivileged when lowering one's own token.
func lowerTokenIntegrity() error {
	self, _, _ := procGetCurrentProcess.Call()
	var tok syscall.Handle
	access := uintptr(tokenQuery | tokenAdjustPrivileges | tokenAdjustDefault)
	r, _, err := procOpenProcessToken.Call(self, access, uintptr(unsafe.Pointer(&tok)))
	if r == 0 {
		return fmt.Errorf("OpenProcessToken failed: %w", err)
	}
	defer func() { _ = syscall.CloseHandle(tok) }()

	r, _, err = procAdjustTokenPrivileges.Call(uintptr(tok), 1, 0, 0, 0, 0)
	if r == 0 {
		return fmt.Errorf("AdjustTokenPrivileges failed: %w", err)
	}
	buf := untrustedMandatoryLabel()
	r, _, err = procSetTokenInformation.Call(
		uintptr(tok),
		uintptr(tokenIntegrityLevel),
		uintptr(unsafe.Pointer(&buf.Label)),
		unsafe.Sizeof(buf.Label)+unsafe.Sizeof(buf.Sid),
	)
	runtime.KeepAlive(buf)
	if r == 0 {
		return fmt.Errorf("SetTokenInformation(TokenIntegrityLevel) failed: %w", err)
	}
	return nil
}

func untrustedMandatoryLabel() *mandatoryLabelBuf {
	buf := &mandatoryLabelBuf{
		Sid: mandatorySID{
			Revision:            1,
			SubAuthorityCount:   1,
			IdentifierAuthority: [6]byte{0, 0, 0, 0, 0, 16}, // SECURITY_MANDATORY_LABEL_AUTHORITY
			SubAuthority:        [1]uint32{0},               // SECURITY_MANDATORY_UNTRUSTED_RID
		},
	}
	buf.Label.Label.Sid = &buf.Sid
	buf.Label.Label.Attributes = seGroupIntegrity
	return buf
}

// applyProcessMitigations enables Win32 exploit mitigations when supported by the host Windows build.
func applyProcessMitigations() int {
	if procSetProcessMitigationPolicy.Find() != nil {
		return 0
	}
	policies := []struct {
		policy uint32
		flags  uint32
	}{
		{processDynamicCodePolicy, mitigationProhibitDynamicCode},
		{processStrictHandleCheckPolicy, mitigationStrictHandlePermanent},
		{processExtensionPointDisablePolicy, mitigationDisableExtensionPoints},
		{processImageLoadPolicy, mitigationNoRemoteOrLowImages},
	}
	applied := 0
	for _, p := range policies {
		flags := p.flags
		r, _, _ := procSetProcessMitigationPolicy.Call(
			uintptr(p.policy),
			uintptr(unsafe.Pointer(&flags)),
			unsafe.Sizeof(flags),
		)
		if r != 0 {
			applied++
		}
	}
	return applied
}

func defaultJobLimits() jobExtendedLimitInfo {
	return jobExtendedLimitInfo{
		BasicLimitInformation: jobBasicLimitInfo{
			PerProcessUserTimeLimit: limitProcessUserTime100,
			LimitFlags: jobLimitProcessTime |
				jobLimitActiveProcess |
				jobLimitProcessMemory |
				jobLimitDieOnUnhandledException |
				jobLimitKillOnJobClose,
			ActiveProcessLimit: 1,
		},
		ProcessMemoryLimit: limitProcessMemoryBytes,
	}
}

// Active reports whether Windows confinement restrictions are active.
func Active() bool { return status != "" && status != "none" }

// Status names the active Windows restrictions.
func Status() string { return status }
