// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
//go:build !windows

package parseclient

import "os/exec"

func configureChildProcess(*exec.Cmd) (func(), error) {
	return func() {}, nil
}
