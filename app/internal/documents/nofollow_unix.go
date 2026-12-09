// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
//go:build !windows

package documents

import "syscall"

// openFlags rejects a symbolic link as the final path component and avoids blocking on FIFOs.
const openFlags = syscall.O_NOFOLLOW | syscall.O_NONBLOCK
