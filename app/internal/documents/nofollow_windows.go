// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
//go:build windows

package documents

// openFlags: Windows lacks O_NOFOLLOW; Lstat component checks and os.Root confinement apply.
const openFlags = 0
