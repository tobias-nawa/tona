// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
//go:build !unix

package batchjobs

import "os"

func openRootFileNoFollow(root *os.Root, rel string) (*os.File, error) {
	return root.Open(rel)
}
