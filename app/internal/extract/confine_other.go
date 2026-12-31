// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
//go:build !linux

package extract

import (
	"context"
	"os/exec"
)

// confinedCommand starts the tool directly: macOS runs sips, a system program, and Windows uses WIC in process.
func confinedCommand(ctx context.Context, tool string, args []string, _, _ string) (*exec.Cmd, error) {
	return exec.CommandContext(ctx, tool, args...), nil
}

func confineError(int, string) error { return nil }
