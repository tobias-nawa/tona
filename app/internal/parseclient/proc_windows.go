// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
//go:build windows

package parseclient

import (
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"runtime"
	"strings"
	"syscall"
	"time"
	"unsafe"
)

type childExitError struct {
	code int
}

func (e childExitError) Error() string { return fmt.Sprintf("exit status %d", e.code) }
func (e childExitError) ExitCode() int { return e.code }

type childIO struct {
	stdin  []byte
	stdout io.Writer
	stderr io.Writer
}

type childPipes struct {
	stdinR, stdinW   *os.File
	stdoutR, stdoutW *os.File
	stderrR, stderrW *os.File
}

func openChildPipes() (*childPipes, error) {
	inR, inW, err := os.Pipe()
	if err != nil {
		return nil, err
	}
	outR, outW, err := os.Pipe()
	if err != nil {
		_ = inR.Close()
		_ = inW.Close()
		return nil, err
	}
	errR, errW, err := os.Pipe()
	if err != nil {
		_ = inR.Close()
		_ = inW.Close()
		_ = outR.Close()
		_ = outW.Close()
		return nil, err
	}
	p := &childPipes{stdinR: inR, stdinW: inW, stdoutR: outR, stdoutW: outW, stderrR: errR, stderrW: errW}
	for _, f := range []*os.File{p.stdinR, p.stdoutW, p.stderrW} {
		r, _, callErr := procWinSetHandleInfo.Call(f.Fd(), winHandleFlagInherit, winHandleFlagInherit)
		if r == 0 {
			p.closeAll()
			return nil, fmt.Errorf("SetHandleInformation failed: %w", callErr)
		}
	}
	return p, nil
}

func (p *childPipes) closeChildEnds() {
	_ = p.stdinR.Close()
	_ = p.stdoutW.Close()
	_ = p.stderrW.Close()
}

func (p *childPipes) closeParentEnds() {
	_ = p.stdinW.Close()
	_ = p.stdoutR.Close()
	_ = p.stderrR.Close()
}

func (p *childPipes) closeAll() {
	p.closeChildEnds()
	p.closeParentEnds()
}

// runChildProcess launches tona-parse.exe inside a zero-capability Windows AppContainer with
// explicit stdio handle inheritance and a parent-owned Job Object attached before thread resume.
func runChildProcess(ctx context.Context, binary string, args []string, stdin []byte, stdout, stderr io.Writer) error {
	acSid, err := ensureAppContainerSID()
	if err != nil {
		return fmt.Errorf("configure document reader sandbox: %w", err)
	}
	defer freeWinSID(acSid)

	if err := grantAppContainerReadExec(binary, acSid); err != nil {
		return fmt.Errorf("configure document reader sandbox: %w", err)
	}
	job, err := createSandboxJobObject()
	if err != nil {
		return fmt.Errorf("configure document reader sandbox: %w", err)
	}
	defer func() { _ = syscall.CloseHandle(job) }()

	pipes, err := openChildPipes()
	if err != nil {
		return err
	}
	pi, err := createAppContainerProcess(binary, args, acSid, pipes)
	if err != nil {
		pipes.closeAll()
		return err
	}
	pipes.closeChildEnds()
	defer func() { _ = syscall.CloseHandle(pi.Process) }()

	if err := attachJobAndResume(job, pi); err != nil {
		pipes.closeParentEnds()
		return fmt.Errorf("configure document reader sandbox: %w", err)
	}
	return waitAndDrainChild(ctx, job, pi.Process, pipes, childIO{stdin: stdin, stdout: stdout, stderr: stderr})
}

func createAppContainerProcess(binary string, args []string, acSid uintptr, pipes *childPipes) (*syscall.ProcessInformation, error) {
	appName, err := syscall.UTF16PtrFromString(binary)
	if err != nil {
		return nil, err
	}
	cmdLine, err := syscall.UTF16FromString(buildWindowsCmdLine(binary, args))
	if err != nil {
		return nil, err
	}
	envBlock := buildMinimalWindowsEnv()
	secCap := &winSecurityCapabilities{AppContainerSid: acSid}
	handles := []syscall.Handle{
		syscall.Handle(pipes.stdinR.Fd()),
		syscall.Handle(pipes.stdoutW.Fd()),
		syscall.Handle(pipes.stderrW.Fd()),
	}
	attrBuf, err := buildProcThreadAttrList(secCap, handles)
	if err != nil {
		return nil, err
	}
	defer func() {
		_, _, _ = procWinDeleteProcAttrList.Call(uintptr(unsafe.Pointer(&attrBuf[0])))
		runtime.KeepAlive(secCap)
		runtime.KeepAlive(handles)
		runtime.KeepAlive(attrBuf)
	}()

	si := winStartupInfoEx{
		StartupInfo: syscall.StartupInfo{
			Flags:      winStartFUseStdHandles | winStartFUseShowWindow,
			ShowWindow: winSWHide,
			StdInput:   handles[0],
			StdOutput:  handles[1],
			StdErr:     handles[2],
		},
		AttributeList: &attrBuf[0],
	}
	si.Cb = uint32(unsafe.Sizeof(si))

	var pi syscall.ProcessInformation
	flags := uintptr(winExtendedStartupInfoPresent | winCreateSuspended | winCreateNoWindow | winCreateUnicodeEnv)
	r, _, callErr := procWinCreateProcessW.Call(
		uintptr(unsafe.Pointer(appName)),
		uintptr(unsafe.Pointer(&cmdLine[0])),
		0, 0,
		1, // bInheritHandles = TRUE (restricted by PROC_THREAD_ATTRIBUTE_HANDLE_LIST)
		flags,
		uintptr(unsafe.Pointer(&envBlock[0])),
		0,
		uintptr(unsafe.Pointer(&si)),
		uintptr(unsafe.Pointer(&pi)),
	)
	runtime.KeepAlive(appName)
	runtime.KeepAlive(cmdLine)
	runtime.KeepAlive(envBlock)
	runtime.KeepAlive(&si)
	runtime.KeepAlive(pipes)
	if r == 0 {
		return nil, fmt.Errorf("CreateProcessW failed: %w", callErr)
	}
	return &pi, nil
}

func buildProcThreadAttrList(secCap *winSecurityCapabilities, handles []syscall.Handle) ([]uintptr, error) {
	var size uintptr
	r, _, err := procWinInitProcAttrList.Call(0, 2, 0, uintptr(unsafe.Pointer(&size)))
	if r != 0 {
		return nil, errors.New("InitializeProcThreadAttributeList unexpectedly succeeded with nil buffer")
	}
	if !errors.Is(err, winErrInsufficientBuffer) || size == 0 {
		return nil, fmt.Errorf("InitializeProcThreadAttributeList(size) failed: %w", err)
	}
	wordSize := unsafe.Sizeof(uintptr(0))
	buf := make([]uintptr, (size+wordSize-1)/wordSize)
	r, _, err = procWinInitProcAttrList.Call(uintptr(unsafe.Pointer(&buf[0])), 2, 0, uintptr(unsafe.Pointer(&size)))
	if r == 0 {
		return nil, fmt.Errorf("InitializeProcThreadAttributeList failed: %w", err)
	}
	if err := updateProcAttr(buf, winProcThreadAttrSecurityCap, unsafe.Pointer(secCap), unsafe.Sizeof(*secCap)); err != nil {
		_, _, _ = procWinDeleteProcAttrList.Call(uintptr(unsafe.Pointer(&buf[0])))
		return nil, fmt.Errorf("UpdateProcThreadAttribute(SECURITY_CAPABILITIES) failed: %w", err)
	}
	handleBytes := uintptr(len(handles)) * unsafe.Sizeof(handles[0])
	if err := updateProcAttr(buf, winProcThreadAttrHandleList, unsafe.Pointer(&handles[0]), handleBytes); err != nil {
		_, _, _ = procWinDeleteProcAttrList.Call(uintptr(unsafe.Pointer(&buf[0])))
		return nil, fmt.Errorf("UpdateProcThreadAttribute(HANDLE_LIST) failed: %w", err)
	}
	return buf, nil
}

func updateProcAttr(buf []uintptr, attr uintptr, val unsafe.Pointer, size uintptr) error {
	r, _, err := procWinUpdateProcAttr.Call(
		uintptr(unsafe.Pointer(&buf[0])),
		0,
		attr,
		uintptr(val),
		size,
		0, 0,
	)
	if r == 0 {
		return err
	}
	return nil
}

func attachJobAndResume(job syscall.Handle, pi *syscall.ProcessInformation) error {
	defer func() { _ = syscall.CloseHandle(pi.Thread) }()
	r, _, err := procWinAssignProcessJob.Call(uintptr(job), uintptr(pi.Process))
	if r == 0 {
		_ = syscall.TerminateProcess(pi.Process, 1)
		return fmt.Errorf("AssignProcessToJobObject failed: %w", err)
	}
	r, _, err = procWinResumeThread.Call(uintptr(pi.Thread))
	if uint32(r) == 0xFFFFFFFF {
		_ = syscall.TerminateProcess(pi.Process, 1)
		return fmt.Errorf("ResumeThread failed: %w", err)
	}
	return nil
}

func waitAndDrainChild(ctx context.Context, job, proc syscall.Handle, pipes *childPipes, cio childIO) error {
	stdinDone := make(chan struct{})
	go func() {
		defer close(stdinDone)
		if len(cio.stdin) > 0 {
			_, _ = pipes.stdinW.Write(cio.stdin)
		}
		_ = pipes.stdinW.Close()
	}()
	stdoutDone := make(chan struct{})
	go func() {
		defer close(stdoutDone)
		_, _ = io.Copy(cio.stdout, pipes.stdoutR)
		_ = pipes.stdoutR.Close()
	}()
	stderrDone := make(chan struct{})
	go func() {
		defer close(stderrDone)
		_, _ = io.Copy(cio.stderr, pipes.stderrR)
		_ = pipes.stderrR.Close()
	}()
	procDone := make(chan struct{})
	go func() {
		defer close(procDone)
		_, _ = syscall.WaitForSingleObject(proc, syscall.INFINITE)
	}()

	select {
	case <-procDone:
	case <-ctx.Done():
		_, _, _ = procWinTerminateJob.Call(uintptr(job), 1)
		_ = syscall.TerminateProcess(proc, 1)
		<-procDone
	}

	var exitCode uint32
	if err := syscall.GetExitCodeProcess(proc, &exitCode); err != nil {
		pipes.closeParentEnds()
		return fmt.Errorf("GetExitCodeProcess failed: %w", err)
	}

	waitPipeDone(stdoutDone, pipes.stdoutR)
	waitPipeDone(stderrDone, pipes.stderrR)
	waitPipeDone(stdinDone, pipes.stdinW)
	if exitCode != 0 {
		return childExitError{code: int(exitCode)}
	}
	return nil
}

func waitPipeDone(done <-chan struct{}, f *os.File) {
	select {
	case <-done:
	case <-time.After(2 * time.Second):
		_ = f.Close()
		<-done
	}
}

func buildWindowsCmdLine(binary string, args []string) string {
	parts := make([]string, 0, len(args)+1)
	parts = append(parts, syscall.EscapeArg(binary))
	for _, a := range args {
		parts = append(parts, syscall.EscapeArg(a))
	}
	return strings.Join(parts, " ")
}

// buildMinimalWindowsEnv returns the environment block for the AppContainer child: SYSTEMROOT (as os/exec
// addCriticalEnv does) so DLL loading works, plus LOCALAPPDATA. CreateProcessW with a SECURITY_CAPABILITIES
// attribute fails with ERROR_ENVVAR_NOT_FOUND (203) when the block has no LOCALAPPDATA, because Windows
// rewrites LOCALAPPDATA, TEMP and TMP to the container's own folders and needs the variable to rewrite.
// The child sees the container path, never the user's value (verified by TestAppContainerChildEnvironment).
// Sources: https://github.com/janhq/jan/issues/9101, https://github.com/altqx/hikari/pull/1404,
// https://learn.microsoft.com/en-us/windows/win32/secauthz/appcontainer-isolation.
// Tokens, secrets and every other user variable stay out.
func buildMinimalWindowsEnv() []uint16 {
	return encodeWindowsEnv([]string{
		"SYSTEMROOT=" + os.Getenv("SYSTEMROOT"),
		"LOCALAPPDATA=" + os.Getenv("LOCALAPPDATA"),
	})
}

// encodeWindowsEnv builds a UTF-16 environment block ("A=b\0C=d\0\0"), skipping entries with an empty value.
func encodeWindowsEnv(entries []string) []uint16 {
	var block []uint16
	for _, e := range entries {
		if strings.HasSuffix(e, "=") {
			continue
		}
		u, err := syscall.UTF16FromString(e)
		if err != nil {
			continue
		}
		block = append(block, u...)
	}
	if len(block) == 0 {
		return []uint16{0, 0}
	}
	return append(block, 0)
}
