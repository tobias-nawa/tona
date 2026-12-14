// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
//go:build !windows

package parseclient

import (
	"bytes"
	"context"
	"io"
	"os/exec"
	"time"
)

func runChildProcess(ctx context.Context, binary string, args []string, stdin []byte, stdout, stderr io.Writer) error {
	cmd := exec.CommandContext(ctx, binary, args...)
	cmd.Env = []string{} // nothing is inherited: no tokens, no paths
	cmd.Stdin = bytes.NewReader(stdin)
	cmd.Stdout, cmd.Stderr = stdout, stderr
	cmd.WaitDelay = 2 * time.Second
	return cmd.Run()
}
