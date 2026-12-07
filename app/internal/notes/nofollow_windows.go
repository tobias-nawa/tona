// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
//go:build windows

package notes

// openFlags: Windows has no O_NOFOLLOW; the Lstat checks of fsx.go and os.Root's own rules apply.
const openFlags = 0
