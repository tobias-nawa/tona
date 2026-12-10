// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
//go:build windows && cgo

package integration

import "os"

func extractSignal(*os.ProcessState) (bool, int) { return false, 0 }
