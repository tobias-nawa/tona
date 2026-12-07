// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
//go:build !(linux && cgo)

// Package sandbox reports the restrictions tona-parse put on itself. This system has none yet, so tona-parse
// refuses to read a file here.
package sandbox

// Active reports whether the process is sandboxed.
func Active() bool { return false }

// Status names the active restrictions.
func Status() string { return "none" }
