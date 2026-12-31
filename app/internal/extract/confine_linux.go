// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
//go:build linux

package extract

import (
	"context"
	"fmt"
	"os"
	"os/exec"
	"runtime"
	"syscall"
	"unsafe"
)

// The decoder for HEIC photos (heif-convert) parses untrusted bytes, so it never runs unconfined. The app starts a copy
// of itself in a helper mode; the helper applies the kernel protections to its own thread and then replaces itself with
// the decoder (execve keeps them): no_new_privs, Landlock (read only below the system library paths and the one staged
// input, write only in the output folder, no TCP when the kernel can), a seccomp filter that refuses socket creation,
// and resource limits. The rules
// are listed in data/contracts/confinement.json; confine_linux_test.go compares this file with it.

const confineHelperArg = "--tona-confined-exec"

// exitCannotConfine is the helper's exit status when a required protection is missing; nothing was run.
const exitCannotConfine = 125

var confineReadPaths = []string{"/usr", "/lib", "/lib64", "/bin", "/sbin", "/etc/ld.so.cache", "/etc/ld.so.conf", "/etc/ld.so.conf.d"}

var confineDeniedSyscalls = []uintptr{syscall.SYS_SOCKET, syscall.SYS_SOCKETPAIR}

const (
	confineAddressSpace = 4 << 30
	confineOpenFiles    = 64
	// heifConvertFileSize bounds each output file of heif-convert (maxConvertedPNGBytes plus headroom).
	heifConvertFileSize = 40 << 20
)

const (
	sysLandlockCreate   = 444
	sysLandlockAdd      = 445
	sysLandlockRestrict = 446
	sysCloseRange       = 436

	fsExecute   = 1 << 0
	fsWriteFile = 1 << 1
	fsReadFile  = 1 << 2
	fsReadDir   = 1 << 3
	fsMakeReg   = 1 << 8
	fsTruncate  = 1 << 14

	prSetNoNewPrivs = 38
	prSetSeccomp    = 22
	seccompFilter   = 2
)

type landlockRuleset struct{ fs, net uint64 }

type landlockPath struct {
	allowed uint64
	fd      int32
	_       [4]byte
}

func init() {
	if len(os.Args) >= 5 && os.Args[1] == confineHelperArg {
		runConfinedHelper(os.Args[2:])
	}
}

// confinedCommand returns the command that runs tool with args under the confinement. in is the staged input file,
// outDir the folder the tool writes its output files to.
func confinedCommand(ctx context.Context, tool string, args []string, in, outDir string) (*exec.Cmd, error) {
	if !confineConverters {
		return exec.CommandContext(ctx, tool, args...), nil
	}
	self, err := os.Executable()
	if err != nil {
		return nil, fmt.Errorf("cannot start the confined helper: %w", err)
	}
	full := append([]string{confineHelperArg, in, outDir, tool}, args...)
	return exec.CommandContext(ctx, self, full...), nil
}

// confineError reports a helper that stopped before the tool ran.
func confineError(exit int, out string) error {
	if exit == exitCannotConfine {
		return fmt.Errorf("%w: %s", errCannotConfine, out)
	}
	return nil
}

func helperFail(format string, a ...any) {
	fmt.Fprintf(os.Stderr, format+"\n", a...)
	os.Exit(exitCannotConfine)
}

func runConfinedHelper(a []string) {
	in, outDir, tool, args := a[0], a[1], a[2], a[3:]
	runtime.LockOSThread()
	_, _, _ = syscall.Syscall(sysCloseRange, 3, ^uintptr(0), 4) // CLOSE_RANGE_CLOEXEC
	for res, v := range map[int]uint64{
		syscall.RLIMIT_AS: confineAddressSpace, syscall.RLIMIT_NOFILE: confineOpenFiles,
		syscall.RLIMIT_FSIZE: heifConvertFileSize, syscall.RLIMIT_CORE: 0, syscall.RLIMIT_CPU: 60,
	} {
		if err := syscall.Setrlimit(res, &syscall.Rlimit{Cur: v, Max: v}); err != nil {
			helperFail("resource limits: %v", err)
		}
	}
	if _, _, e := syscall.Syscall6(syscall.SYS_PRCTL, prSetNoNewPrivs, 1, 0, 0, 0, 0); e != 0 {
		helperFail("no_new_privs: %v", e)
	}
	if err := applyLandlock(in, outDir, tool); err != nil {
		helperFail("Landlock: %v", err)
	}
	if err := applySeccomp(); err != nil {
		helperFail("seccomp: %v", err)
	}
	env := []string{"PATH=/usr/bin:/bin", "LANG=C", "LC_ALL=C", "HOME=" + outDir, "TMPDIR=" + outDir}
	err := syscall.Exec(tool, append([]string{tool}, args...), env)
	fmt.Fprintf(os.Stderr, "exec %s: %v\n", tool, err)
	os.Exit(127)
}

func handledFS(abi int) uint64 {
	r := uint64(1<<13 - 1)
	if abi >= 2 {
		r |= 1 << 13
	}
	if abi >= 3 {
		r |= 1 << 14
	}
	if abi >= 5 {
		r |= 1 << 15
	}
	return r
}

func applyLandlock(in, outDir, tool string) error {
	abi, _, e := syscall.Syscall(sysLandlockCreate, 0, 0, 1)
	if e != 0 || int(abi) < 1 {
		return fmt.Errorf("not available in this kernel")
	}
	handled := handledFS(int(abi))
	attr := landlockRuleset{fs: handled}
	if abi >= 4 {
		attr.net = 3 // bind and connect TCP, no rule: all denied
	}
	fd, _, e := syscall.Syscall(sysLandlockCreate, uintptr(unsafe.Pointer(&attr)), unsafe.Sizeof(attr), 0)
	if e != 0 {
		return fmt.Errorf("ruleset: %v", e)
	}
	defer syscall.Close(int(fd))
	rules := []struct {
		path   string
		dir    bool
		access uint64
	}{{in, false, fsReadFile}, {outDir, true, fsWriteFile | fsMakeReg | fsTruncate}, {tool, false, fsReadFile | fsExecute}}
	for _, p := range confineReadPaths {
		rules = append(rules, struct {
			path   string
			dir    bool
			access uint64
		}{p, true, fsReadFile | fsReadDir | fsExecute})
	}
	for _, r := range rules {
		if err := landlockAdd(int(fd), r.path, r.access&handled, r.dir); err != nil {
			return err
		}
	}
	if _, _, e := syscall.Syscall(sysLandlockRestrict, fd, 0, 0); e != 0 {
		return fmt.Errorf("restrict: %v", e)
	}
	return nil
}

func landlockAdd(ruleset int, path string, access uint64, dir bool) error {
	pfd, err := syscall.Open(path, 0x200000|syscall.O_CLOEXEC, 0) // O_PATH
	if err != nil {
		if os.IsNotExist(err) && dir && path != "" {
			return nil // a system path this distribution does not have
		}
		return fmt.Errorf("%s: %v", path, err)
	}
	defer syscall.Close(pfd)
	var st syscall.Stat_t
	if syscall.Fstat(pfd, &st) == nil && st.Mode&syscall.S_IFMT != syscall.S_IFDIR {
		access &= fsExecute | fsWriteFile | fsReadFile | fsTruncate // file rules carry file rights only
	}
	rule := landlockPath{allowed: access, fd: int32(pfd)}
	if _, _, e := syscall.Syscall6(sysLandlockAdd, uintptr(ruleset), 1, uintptr(unsafe.Pointer(&rule)), 0, 0, 0); e != 0 {
		return fmt.Errorf("%s: %v", path, e)
	}
	return nil
}

type sockFilter struct {
	code uint16
	jt   uint8
	jf   uint8
	k    uint32
}

type sockFprog struct {
	length uint16
	_      [6]byte
	filter *sockFilter
}

// applySeccomp installs a filter that returns EACCES for socket creation, kills a foreign architecture, allows the rest.
func applySeccomp() error {
	var arch uint32
	switch runtime.GOARCH {
	case "amd64":
		arch = 0xC000003E
	case "arm64":
		arch = 0xC00000B7
	default:
		return fmt.Errorf("no filter for %s", runtime.GOARCH)
	}
	const (
		ldAbs  = 0x20
		jeq    = 0x15
		ret    = 0x06
		allow  = 0x7fff0000
		kill   = 0x80000000
		errnoR = 0x00050000 | 13 // EACCES
	)
	prog := []sockFilter{
		{ldAbs, 0, 0, 4}, // seccomp_data.arch
		{jeq, 1, 0, arch},
		{ret, 0, 0, kill},
		{ldAbs, 0, 0, 0}, // seccomp_data.nr
	}
	for i, nr := range confineDeniedSyscalls {
		prog = append(prog, sockFilter{jeq, uint8(len(confineDeniedSyscalls) - i), 0, uint32(nr)})
	}
	prog = append(prog, sockFilter{ret, 0, 0, allow}, sockFilter{ret, 0, 0, errnoR})
	fp := sockFprog{length: uint16(len(prog)), filter: &prog[0]}
	if _, _, e := syscall.Syscall6(syscall.SYS_PRCTL, prSetSeccomp, seccompFilter, uintptr(unsafe.Pointer(&fp)), 0, 0, 0); e != 0 {
		return e
	}
	return nil
}
