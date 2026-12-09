// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
//go:build darwin

package sandbox

import (
	"syscall"
	"testing"
)

func TestClampRlimitNeverRaisesHardLimit(t *testing.T) {
	cur := syscall.Rlimit{Cur: 32, Max: 40}
	got := clampRlimit(cur, 64, 64)
	if got.Cur != 40 || got.Max != 40 {
		t.Fatalf("clampRlimit(%+v, 64, 64) = %+v, want {40 40}", cur, got)
	}

	got = clampRlimit(syscall.Rlimit{Cur: 1024, Max: 10240}, 50, 55)
	if got.Cur != 50 || got.Max != 55 {
		t.Fatalf("got %+v, want {50 55}", got)
	}
}
