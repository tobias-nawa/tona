// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
//go:build windows

package parseclient

import (
	"bytes"
	"context"
	"io"
	"os"
	"strings"
	"testing"
)

// TestAppContainerChildEnvironment starts a real zero-capability AppContainer child through
// runChildProcess. It fails with CreateProcessW error 203 when the environment block lacks what
// Windows needs, and checks that no user path reaches the child.
func TestAppContainerChildEnvironment(t *testing.T) {
	child := clientFor(t, "envdump").Binary
	t.Setenv("TONA_SECRET_TOKEN", "super-secret")
	var out, errOut bytes.Buffer
	err := runChildProcess(context.Background(), child, []string{"--kind", "pdf"}, nil, &out, io.Writer(&errOut))
	if err != nil {
		t.Fatalf("runChildProcess: %v (stderr %q)", err, errOut.String())
	}
	env := out.String()
	if strings.Contains(env, "super-secret") || strings.Contains(env, "TONA_SECRET_TOKEN") {
		t.Fatalf("secret leaked into the child: %q", env)
	}
	host := os.Getenv("LOCALAPPDATA")
	for _, line := range strings.Split(env, "\n") {
		k, v, _ := strings.Cut(strings.TrimSpace(line), "=")
		switch strings.ToUpper(k) {
		case "LOCALAPPDATA", "TEMP", "TMP", "USERPROFILE":
			if host != "" && strings.EqualFold(v, host) {
				t.Fatalf("child sees the host value for %s: %q", k, v)
			}
		}
	}
	t.Logf("child environment:\n%s", env)
}
