// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
//go:build unix

package batchjobs

import (
	"os"
	"syscall"
)

func openRootFileNoFollow(root *os.Root, rel string) (*os.File, error) {
	return root.OpenFile(rel, os.O_RDONLY|syscall.O_NOFOLLOW|syscall.O_NONBLOCK, 0)
}
