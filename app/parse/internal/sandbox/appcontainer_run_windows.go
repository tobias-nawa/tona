// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
//go:build windows

package sandbox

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

// AppContainerRequest configures one zero-capability AppContainer child run.
type AppContainerRequest struct {
	Binary string
	Args   []string
	Stdin  []byte
	Stdout io.Writer
	Stderr io.Writer
}

type acPipes struct {
	stdinR, stdinW   *os.File
	stdoutR, stdoutW *os.File
	stderrR, stderrW *os.File
}

// RunInAppContainer launches req.Binary in a zero-capability AppContainer with a parent Job Object
// and explicit stdio handle inheritance, returning the child exit code.
func RunInAppContainer(ctx context.Context, req AppContainerRequest) (int, error) {
	acSid, err := ensureAppContainerSID()
	if err != nil {
		return -1, err
	}
	defer freeSID(acSid)

	if err := grantBinaryReadExec(req.Binary, acSid); err != nil {
		return -1, err
	}
	job, err := createParentJobObject()
	if err != nil {
		return -1, err
	}
	defer func() { _ = syscall.CloseHandle(job) }()

	pipes, err := openACPipes()
	if err != nil {
		return -1, err
	}
	pi, err := createACProcess(req.Binary, req.Args, acSid, pipes)
	if err != nil {
		pipes.closeAll()
		return -1, err
	}
	pipes.closeChildEnds()
	defer func() { _ = syscall.CloseHandle(pi.Process) }()

	if err := assignJobAndResume(job, pi); err != nil {
		pipes.closeParentEnds()
		return -1, err
	}
	return waitACProcess(ctx, job, pi.Process, pipes, req)
}

func openACPipes() (*acPipes, error) {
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
	p := &acPipes{stdinR: inR, stdinW: inW, stdoutR: outR, stdoutW: outW, stderrR: errR, stderrW: errW}
	for _, f := range []*os.File{p.stdinR, p.stdoutW, p.stderrW} {
		r, _, callErr := procSetHandleInfo.Call(f.Fd(), acHandleFlagInherit, acHandleFlagInherit)
		if r == 0 {
			p.closeAll()
			return nil, fmt.Errorf("SetHandleInformation failed: %w", callErr)
		}
	}
	return p, nil
}

func (p *acPipes) closeChildEnds() {
	_ = p.stdinR.Close()
	_ = p.stdoutW.Close()
	_ = p.stderrW.Close()
}

func (p *acPipes) closeParentEnds() {
	_ = p.stdinW.Close()
	_ = p.stdoutR.Close()
	_ = p.stderrR.Close()
}

func (p *acPipes) closeAll() {
	p.closeChildEnds()
	p.closeParentEnds()
}

func createACProcess(binary string, args []string, acSid uintptr, pipes *acPipes) (*syscall.ProcessInformation, error) {
	appName, err := syscall.UTF16PtrFromString(binary)
	if err != nil {
		return nil, err
	}
	cmdLine, err := syscall.UTF16FromString(buildACCmdLine(binary, args))
	if err != nil {
		return nil, err
	}
	envBlock := buildACMinimalEnv()
	secCap := &acSecurityCapabilities{AppContainerSid: acSid}
	handles := []syscall.Handle{
		syscall.Handle(pipes.stdinR.Fd()),
		syscall.Handle(pipes.stdoutW.Fd()),
		syscall.Handle(pipes.stderrW.Fd()),
	}
	attrBuf, err := initACAttrList(secCap, handles)
	if err != nil {
		return nil, err
	}
	defer func() {
		_, _, _ = procDeleteProcAttrList.Call(uintptr(unsafe.Pointer(&attrBuf[0])))
		runtime.KeepAlive(secCap)
		runtime.KeepAlive(handles)
		runtime.KeepAlive(attrBuf)
	}()

	si := acStartupInfoEx{
		StartupInfo: syscall.StartupInfo{
			Flags:      acStartFUseStdHandles | acStartFUseShowWindow,
			ShowWindow: acSWHide,
			StdInput:   handles[0],
			StdOutput:  handles[1],
			StdErr:     handles[2],
		},
		AttributeList: &attrBuf[0],
	}
	si.Cb = uint32(unsafe.Sizeof(si))

	var pi syscall.ProcessInformation
	flags := uintptr(acExtendedStartupInfoPresent | acCreateSuspended | acCreateNoWindow | acCreateUnicodeEnv)
	r, _, callErr := procCreateProcessW.Call(
		uintptr(unsafe.Pointer(appName)),
		uintptr(unsafe.Pointer(&cmdLine[0])),
		0, 0, 1, flags,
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

func initACAttrList(secCap *acSecurityCapabilities, handles []syscall.Handle) ([]uintptr, error) {
	var size uintptr
	r, _, err := procInitProcAttrList.Call(0, 2, 0, uintptr(unsafe.Pointer(&size)))
	if r != 0 {
		return nil, errors.New("InitializeProcThreadAttributeList unexpectedly succeeded with nil buffer")
	}
	if !errors.Is(err, acErrInsufficientBuffer) || size == 0 {
		return nil, fmt.Errorf("InitializeProcThreadAttributeList(size) failed: %w", err)
	}
	wordSize := unsafe.Sizeof(uintptr(0))
	buf := make([]uintptr, (size+wordSize-1)/wordSize)
	r, _, err = procInitProcAttrList.Call(uintptr(unsafe.Pointer(&buf[0])), 2, 0, uintptr(unsafe.Pointer(&size)))
	if r == 0 {
		return nil, fmt.Errorf("InitializeProcThreadAttributeList failed: %w", err)
	}
	r, _, err = procUpdateProcAttr.Call(
		uintptr(unsafe.Pointer(&buf[0])), 0, acProcThreadAttrSecurityCap,
		uintptr(unsafe.Pointer(secCap)), unsafe.Sizeof(*secCap), 0, 0,
	)
	if r == 0 {
		_, _, _ = procDeleteProcAttrList.Call(uintptr(unsafe.Pointer(&buf[0])))
		return nil, fmt.Errorf("UpdateProcThreadAttribute(SECURITY_CAPABILITIES) failed: %w", err)
	}
	r, _, err = procUpdateProcAttr.Call(
		uintptr(unsafe.Pointer(&buf[0])), 0, acProcThreadAttrHandleList,
		uintptr(unsafe.Pointer(&handles[0])), uintptr(len(handles))*unsafe.Sizeof(handles[0]), 0, 0,
	)
	if r == 0 {
		_, _, _ = procDeleteProcAttrList.Call(uintptr(unsafe.Pointer(&buf[0])))
		return nil, fmt.Errorf("UpdateProcThreadAttribute(HANDLE_LIST) failed: %w", err)
	}
	return buf, nil
}

func assignJobAndResume(job syscall.Handle, pi *syscall.ProcessInformation) error {
	defer func() { _ = syscall.CloseHandle(pi.Thread) }()
	r, _, err := procAssignProcessToJobObject.Call(uintptr(job), uintptr(pi.Process))
	if r == 0 {
		_ = syscall.TerminateProcess(pi.Process, 1)
		return fmt.Errorf("AssignProcessToJobObject failed: %w", err)
	}
	r, _, err = procResumeThread.Call(uintptr(pi.Thread))
	if uint32(r) == 0xFFFFFFFF {
		_ = syscall.TerminateProcess(pi.Process, 1)
		return fmt.Errorf("ResumeThread failed: %w", err)
	}
	return nil
}

func waitACProcess(ctx context.Context, job, proc syscall.Handle, pipes *acPipes, req AppContainerRequest) (int, error) {
	stdinDone := make(chan struct{})
	go func() {
		defer close(stdinDone)
		if len(req.Stdin) > 0 {
			_, _ = pipes.stdinW.Write(req.Stdin)
		}
		_ = pipes.stdinW.Close()
	}()
	stdoutDone := make(chan struct{})
	go func() {
		defer close(stdoutDone)
		if req.Stdout != nil {
			_, _ = io.Copy(req.Stdout, pipes.stdoutR)
		}
		_ = pipes.stdoutR.Close()
	}()
	stderrDone := make(chan struct{})
	go func() {
		defer close(stderrDone)
		if req.Stderr != nil {
			_, _ = io.Copy(req.Stderr, pipes.stderrR)
		}
		_ = pipes.stderrR.Close()
	}()
	procDone := make(chan struct{})
	go func() {
		defer close(procDone)
		_, _ = syscall.WaitForSingleObject(proc, syscall.INFINITE)
	}()

	timedOut := false
	select {
	case <-procDone:
	case <-ctx.Done():
		timedOut = true
		_, _, _ = procTerminateJobObject.Call(uintptr(job), 1)
		_ = syscall.TerminateProcess(proc, 1)
		<-procDone
	}

	var exitCode uint32
	if err := syscall.GetExitCodeProcess(proc, &exitCode); err != nil {
		pipes.closeParentEnds()
		return -1, fmt.Errorf("GetExitCodeProcess failed: %w", err)
	}
	waitACPipe(stdoutDone, pipes.stdoutR)
	waitACPipe(stderrDone, pipes.stderrR)
	waitACPipe(stdinDone, pipes.stdinW)
	if timedOut {
		return int(exitCode), ctx.Err()
	}
	return int(exitCode), nil
}

func waitACPipe(done <-chan struct{}, f *os.File) {
	select {
	case <-done:
	case <-time.After(2 * time.Second):
		_ = f.Close()
		<-done
	}
}

func buildACCmdLine(binary string, args []string) string {
	parts := make([]string, 0, len(args)+1)
	parts = append(parts, syscall.EscapeArg(binary))
	for _, a := range args {
		parts = append(parts, syscall.EscapeArg(a))
	}
	return strings.Join(parts, " ")
}

// buildACMinimalEnv passes SYSTEMROOT and LOCALAPPDATA only. CreateProcessW with an AppContainer
// SECURITY_CAPABILITIES attribute fails with ERROR_ENVVAR_NOT_FOUND (203) without LOCALAPPDATA, which Windows
// rewrites (with TEMP and TMP) to the container's own folders. See app/internal/parseclient/proc_windows.go.
func buildACMinimalEnv() []uint16 {
	var block []uint16
	for _, name := range []string{"SYSTEMROOT", "LOCALAPPDATA"} {
		v := os.Getenv(name)
		if v == "" {
			continue
		}
		u, err := syscall.UTF16FromString(name + "=" + v)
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
