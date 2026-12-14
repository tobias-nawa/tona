// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
//go:build probe && linux && arm64

package main

import "syscall"

const sysNewfstatat = syscall.SYS_FSTATAT
