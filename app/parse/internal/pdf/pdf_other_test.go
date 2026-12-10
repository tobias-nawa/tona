// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
//go:build !((linux || darwin || windows) && cgo)

package pdf

import (
	"errors"
	"testing"
	"time"
)

func TestRenderPageUnsupportedWithoutCGO(t *testing.T) {
	if _, err := RenderPage([]byte("%PDF-1.4"), 1, 800, time.Now().Add(time.Second)); !errors.Is(err, ErrRenderUnsupported) {
		t.Fatalf("got err=%v, want ErrRenderUnsupported", err)
	}
}
