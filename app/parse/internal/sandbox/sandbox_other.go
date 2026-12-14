// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
//go:build !(linux && cgo) && !(darwin && cgo) && !windows

// Package sandbox reports the restrictions tona-parse put on itself. This system has none yet, so tona-parse
// refuses to read a file here.
package sandbox

// Apply is a no-op on unsupported platforms; Active remains false so tona-parse refuses to read input.
func Apply() {}

// Active reports whether the process is sandboxed.
func Active() bool { return false }

// Status names the active restrictions.
func Status() string { return "none" }
