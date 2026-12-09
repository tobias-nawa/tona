// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package extract

import (
	"bytes"
	"context"
	"encoding/binary"
	"image"
	"image/color"
	"image/gif"
	"runtime"
	"strings"
	"testing"
	"time"
)

type syntheticGIFSpec struct {
	canvasW, canvasH uint16
	left, top        uint16
	frameW, frameH   uint16
	frames           int
	disposal         byte
}

// buildSyntheticMultiFrameGIF builds a tiny valid GIF header + N image descriptors with minimal
// empty LZW sub-blocks so prescanGIF can be tested on huge cumulative pixel/frame counts.
func buildSyntheticMultiFrameGIF(spec syntheticGIFSpec) []byte {
	var buf bytes.Buffer
	buf.WriteString("GIF89a")
	_ = binary.Write(&buf, binary.LittleEndian, spec.canvasW)
	_ = binary.Write(&buf, binary.LittleEndian, spec.canvasH)
	// Global color table flag=1, size=0 (2 colors = 6 bytes).
	buf.Write([]byte{0x80, 0x00, 0x00})
	buf.Write([]byte{0xFF, 0xFF, 0xFF, 0x00, 0x00, 0x00})
	packedGCE := (spec.disposal & 0x07) << 2
	for i := 0; i < spec.frames; i++ {
		// Graphic Control Extension (4-byte sub-block + terminator).
		buf.Write([]byte{0x21, 0xF9, 0x04, packedGCE, 0x0A, 0x00, 0x00, 0x00})
		// Image Descriptor.
		buf.WriteByte(0x2C)
		_ = binary.Write(&buf, binary.LittleEndian, spec.left)
		_ = binary.Write(&buf, binary.LittleEndian, spec.top)
		_ = binary.Write(&buf, binary.LittleEndian, spec.frameW)
		_ = binary.Write(&buf, binary.LittleEndian, spec.frameH)
		buf.WriteByte(0x00) // no local color table
		// LZW minimum code size + minimal clear/EOI sub-block + terminator.
		buf.Write([]byte{0x02, 0x02, 0x4C, 0x01, 0x00})
	}
	buf.WriteByte(0x3B) // Trailer
	return buf.Bytes()
}

func TestGIFPrescanRejectsCumulativePixelBombBeforeDecode(t *testing.T) {
	// 20 frames * 2000 * 2000 = 80,000,000 pixels > maxGIFTotalPixels (64,000,000),
	// yet the crafted input is under 1 KiB.
	bomb := buildSyntheticMultiFrameGIF(syntheticGIFSpec{
		canvasW: 2000, canvasH: 2000, frameW: 2000, frameH: 2000, frames: 20,
	})
	if len(bomb) > 4096 {
		t.Fatalf("expected tiny bomb input, got %d bytes", len(bomb))
	}
	runtime.GC()
	var before, after runtime.MemStats
	runtime.ReadMemStats(&before)
	_, err := Extract(context.Background(), "bomb.gif", bomb)
	runtime.ReadMemStats(&after)
	if err == nil || !strings.Contains(err.Error(), "cumulative pixels") {
		t.Fatalf("expected cumulative pixel limit error, got %v", err)
	}
	if alloc := after.TotalAlloc - before.TotalAlloc; alloc > 1<<20 {
		t.Fatalf("prescan allocated %d bytes, expected < 1 MiB (DecodeAll must not run)", alloc)
	}
}

func TestGIFPrescanRejectsExcessiveFramesAndBounds(t *testing.T) {
	tooMany := buildSyntheticMultiFrameGIF(syntheticGIFSpec{
		canvasW: 4, canvasH: 4, frameW: 1, frameH: 1, frames: maxGIFFrames + 1,
	})
	if _, err := Extract(context.Background(), "many.gif", tooMany); err == nil || !strings.Contains(err.Error(), "frames") {
		t.Fatalf("expected frame limit error, got %v", err)
	}

	outOfBounds := buildSyntheticMultiFrameGIF(syntheticGIFSpec{
		canvasW: 16, canvasH: 16, left: 16000, frameW: 1000, frameH: 16, frames: 1,
	})
	if _, err := Extract(context.Background(), "wide.gif", outOfBounds); err == nil || !strings.Contains(err.Error(), "exceed safe limit") {
		t.Fatalf("expected dimension limit error, got %v", err)
	}
}

func TestGIFLargeCanvasDisposalPreviousBoundedMemory(t *testing.T) {
	// 8000x8000 canvas with 20 1x1 DisposalPrevious frames must be rejected quickly in prescan without OOM.
	bomb := buildSyntheticMultiFrameGIF(syntheticGIFSpec{
		canvasW: 8000, canvasH: 8000, frameW: 1, frameH: 1, frames: 20, disposal: gif.DisposalPrevious,
	})
	runtime.GC()
	var before, after runtime.MemStats
	runtime.ReadMemStats(&before)
	start := time.Now()
	_, err := Extract(context.Background(), "big-canvas.gif", bomb)
	took := time.Since(start)
	runtime.ReadMemStats(&after)
	if err == nil {
		t.Fatal("expected animated canvas amplification limit error")
	}
	if took > 2*time.Second {
		t.Fatalf("prescan took too long: %v", took)
	}
	if alloc := after.TotalAlloc - before.TotalAlloc; alloc > 2<<20 {
		t.Fatalf("prescan allocated %d bytes, expected < 2 MiB", alloc)
	}

	// Valid animated DisposalPrevious GIF (1024x1024, 20 1x1 frames) must downscale tiles immediately
	// and reuse dirty-region backup without cloning 16+ full 4 MiB canvases.
	pal := color.Palette{color.RGBA{255, 255, 255, 255}, color.RGBA{200, 30, 30, 255}}
	g := &gif.GIF{Config: image.Config{Width: 1024, Height: 1024, ColorModel: pal}}
	for i := 0; i < 20; i++ {
		fr := image.NewPaletted(image.Rect(0, 0, 1, 1), pal)
		fr.SetColorIndex(0, 0, uint8(i%2))
		g.Image = append(g.Image, fr)
		g.Delay = append(g.Delay, 10)
		g.Disposal = append(g.Disposal, gif.DisposalPrevious)
	}
	want := map[int][]int{}
	indices := sampleGIFIndices(len(g.Image), SampleGIFFrameCount(len(g.Image)))
	for pos, idx := range indices {
		want[idx] = append(want[idx], pos)
	}
	tileW, tileH := fitTileSize(1024, 1024, gifMaxTileDim)
	runtime.GC()
	runtime.ReadMemStats(&before)
	tiles := compositeSampledGIFFrames(g, image.Pt(1024, 1024), image.Pt(tileW, tileH), len(indices), want)
	runtime.ReadMemStats(&after)
	for i, tile := range tiles {
		if tile == nil || tile.Bounds().Dx() > gifMaxTileDim || tile.Bounds().Dy() > gifMaxTileDim {
			t.Fatalf("tile %d not downscaled: %v", i, tile)
		}
	}
	// 1 canvas (4 MiB) + <= 5 tiles (5 * 576 KiB < 3 MiB) + 4B dirty prev << 20 MiB
	if alloc := after.TotalAlloc - before.TotalAlloc; alloc > 20<<20 {
		t.Fatalf("compositing allocated %d bytes, expected < 20 MiB", alloc)
	}
}
