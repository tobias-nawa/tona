// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
//go:build windows && cgo

package integration

import (
	"bytes"
	"context"
	"testing"
	"time"

	"github.com/tobias-nawa/tona/parse/internal/sandbox"
)

func startProcess(t *testing.T, bin string, stdin []byte, args ...string) outcome {
	t.Helper()
	ctx, cancel := context.WithTimeout(context.Background(), 40*time.Second)
	defer cancel()
	var so, se bytes.Buffer
	code, err := sandbox.RunInAppContainer(ctx, sandbox.AppContainerRequest{
		Binary: bin,
		Args:   args,
		Stdin:  stdin,
		Stdout: &so,
		Stderr: &se,
	})
	if err != nil {
		t.Fatalf("RunInAppContainer(%v) failed: %v (stdout=%q stderr=%q)", args, err, so.String(), se.String())
	}
	return outcome{
		stdout: so.String(),
		stderr: se.String(),
		code:   code,
	}
}
