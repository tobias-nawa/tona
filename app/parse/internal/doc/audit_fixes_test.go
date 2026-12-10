// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package doc

import (
	"strings"
	"testing"
	"unsafe"
)

func TestClipClonesShortenedString(t *testing.T) {
	big := strings.Repeat("a", MaxCellBytes+4096)
	clipped, didClip := Clip(big)
	if !didClip || len(clipped) != MaxCellBytes {
		t.Fatalf("Clip = len %d clipped=%v; want %d true", len(clipped), didClip, MaxCellBytes)
	}
	if unsafe.StringData(clipped) == unsafe.StringData(big) {
		t.Fatal("Clip returned a subslice aliasing the original large string backing buffer")
	}
}
