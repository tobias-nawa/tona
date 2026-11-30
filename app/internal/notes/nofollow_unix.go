//go:build !windows

package notes

import "syscall"

// openFlags: no symbolic link as the last component, and never block on a pipe that replaced a file.
const openFlags = syscall.O_NOFOLLOW | syscall.O_NONBLOCK
