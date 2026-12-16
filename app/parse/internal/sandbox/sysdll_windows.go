// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
//go:build windows

package sandbox

import (
	"fmt"
	"runtime"
	"strings"
	"sync"
	"syscall"
	"unsafe"
)

// LOAD_LIBRARY_SEARCH_SYSTEM32 (libloaderapi.h): restrict DLL lookup strictly to
// %SystemRoot%\System32 so the app directory, CWD, and PATH are never searched (CWE-427).
const loadLibrarySearchSystem32 = 0x00000800

var (
	loadLibExOnce sync.Once
	loadLibExAddr uintptr
	loadLibExErr  error
)

// resolveLoadLibraryExW fetches LoadLibraryExW from kernel32.dll, a Windows KnownDLL
// already mapped into every process before main starts.
func resolveLoadLibraryExW() (uintptr, error) {
	loadLibExOnce.Do(func() {
		h, err := syscall.LoadLibrary("kernel32.dll")
		if err != nil {
			loadLibExErr = fmt.Errorf("load kernel32.dll: %w", err)
			return
		}
		addr, err := syscall.GetProcAddress(h, "LoadLibraryExW")
		if err != nil {
			loadLibExErr = fmt.Errorf("resolve LoadLibraryExW: %w", err)
			return
		}
		loadLibExAddr = addr
	})
	return loadLibExAddr, loadLibExErr
}

// loadSystemDLL loads a bare Windows system DLL filename strictly from %SystemRoot%\System32.
func loadSystemDLL(name string) (syscall.Handle, error) {
	if name == "" || strings.ContainsAny(name, `/\`) {
		return 0, fmt.Errorf("loadSystemDLL: invalid system DLL name %q", name)
	}
	loadLibEx, err := resolveLoadLibraryExW()
	if err != nil {
		return 0, err
	}
	nameUTF16, err := syscall.UTF16PtrFromString(name)
	if err != nil {
		return 0, err
	}
	h, _, callErr := syscall.SyscallN(loadLibEx, uintptr(unsafe.Pointer(nameUTF16)), 0, loadLibrarySearchSystem32)
	runtime.KeepAlive(nameUTF16)
	if h == 0 {
		if callErr != 0 {
			return 0, fmt.Errorf("LoadLibraryExW(%s): %w", name, callErr)
		}
		return 0, fmt.Errorf("LoadLibraryExW(%s) returned NULL", name)
	}
	return syscall.Handle(h), nil
}

type lazySystemDLL struct {
	name   string
	once   sync.Once
	handle syscall.Handle
	err    error
}

func newLazySystemDLL(name string) *lazySystemDLL {
	return &lazySystemDLL{name: name}
}

func (d *lazySystemDLL) Load() error {
	d.once.Do(func() {
		d.handle, d.err = loadSystemDLL(d.name)
	})
	return d.err
}

func (d *lazySystemDLL) NewProc(name string) *lazySystemProc {
	return &lazySystemProc{dll: d, name: name}
}

type lazySystemProc struct {
	dll  *lazySystemDLL
	name string
	once sync.Once
	addr uintptr
	err  error
}

func (p *lazySystemProc) Find() error {
	p.once.Do(func() {
		if err := p.dll.Load(); err != nil {
			p.err = err
			return
		}
		p.addr, p.err = syscall.GetProcAddress(p.dll.handle, p.name)
	})
	return p.err
}

func (p *lazySystemProc) Call(a ...uintptr) (r1, r2 uintptr, lastErr error) {
	if err := p.Find(); err != nil {
		panic(err)
	}
	r1, r2, errno := syscall.SyscallN(p.addr, a...)
	return r1, r2, errno
}
