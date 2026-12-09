// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
//go:build windows

// Package sandbox applies Windows process restrictions for tona-parse before any untrusted document bytes are read:
//   - disables OS crash dialogs via SetErrorMode;
//   - assigns the current process to a Win32 Job Object capping committed memory (2 GiB), user CPU time (55 s),
//     and active processes (1, preventing child process creation), with kill-on-close and die-on-unhandled-exception;
//   - enables Job Object UI restrictions blocking clipboard, desktop, and cross-window handle access;
//   - clears all inherited environment variables.
package sandbox

import (
	"fmt"
	"os"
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

var (
	kernel32                     = syscall.NewLazyDLL("kernel32.dll")
	procCreateJobObjectW         = kernel32.NewProc("CreateJobObjectW")
	procSetInformationJobObject  = kernel32.NewProc("SetInformationJobObject")
	procAssignProcessToJobObject = kernel32.NewProc("AssignProcessToJobObject")
	procGetCurrentProcess        = kernel32.NewProc("GetCurrentProcess")
	procSetErrorMode             = kernel32.NewProc("SetErrorMode")

	applyOnce sync.Once
	// Keep the Job Object handle open until process exit; closing it triggers JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE.
	jobHandle syscall.Handle
	status    = "none"
)

// Apply installs Windows Job Object limits, suppresses error dialogs, and clears inherited environment variables.
// Any failure terminates the process with exit code 3 before untrusted input is read.
func Apply() {
	applyOnce.Do(func() {
		_, _, _ = procSetErrorMode.Call(uintptr(semFailCriticalErrors | semNoGPFaultErrorBox | semNoOpenFileErrorBox))
		if err := applyJobObject(); err != nil {
			fmt.Fprintf(os.Stderr, "tona-parse: sandbox: %v\n", err)
			os.Exit(exitSandbox)
		}
		os.Clearenv()
		status = "job-object+stdio"
	})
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

// Active reports whether Windows Job Object restrictions are active.
func Active() bool { return status != "" && status != "none" }

// Status names the active Windows restrictions.
func Status() string { return status }
