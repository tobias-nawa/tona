// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package extract

import (
	"bytes"
	"context"
	"encoding/binary"
	"errors"
	"strings"
	"testing"
	"time"
)

// buildStripTIFF writes a one-page 8-bit grayscale TIFF whose strip table lists the given
// offsets and counts, relative to the start of payload.
func buildStripTIFF(w, h uint32, comp uint32, payload []byte, offs, counts []uint32) []byte {
	bo := binary.LittleEndian
	const payloadOff = 8
	tableOff := uint32(payloadOff + len(payload))
	countsOff := tableOff + uint32(4*len(offs))
	ifdOff := countsOff + uint32(4*len(counts))

	var buf bytes.Buffer
	buf.WriteString("II")
	_ = binary.Write(&buf, bo, uint16(42))
	_ = binary.Write(&buf, bo, ifdOff)
	buf.Write(payload)
	for _, o := range offs {
		_ = binary.Write(&buf, bo, o+payloadOff)
	}
	_ = binary.Write(&buf, bo, counts)

	offVal, cntVal := tableOff, countsOff
	if len(offs) == 1 {
		offVal, cntVal = offs[0]+payloadOff, counts[0]
	}
	entries := [][4]uint32{
		{256, 4, 1, w},
		{257, 4, 1, h},
		{258, 3, 1, 8},
		{259, 3, 1, comp},
		{262, 3, 1, 1},
		{273, 4, uint32(len(offs)), offVal},
		{278, 4, 1, 1},
		{279, 4, uint32(len(counts)), cntVal},
	}
	_ = binary.Write(&buf, bo, uint16(len(entries)))
	for _, e := range entries {
		_ = binary.Write(&buf, bo, uint16(e[0]))
		_ = binary.Write(&buf, bo, uint16(e[1]))
		_ = binary.Write(&buf, bo, e[2])
		_ = binary.Write(&buf, bo, e[3])
	}
	_ = binary.Write(&buf, bo, uint32(0))
	return buf.Bytes()
}

func TestExtractTIFFOverlappingNoOpStripsFailFast(t *testing.T) {
	// 65536 strips all point at one 256 KiB block of PackBits no-op bytes: about 1.7e10
	// decoder steps without output if strip input is not bounded.
	block := bytes.Repeat([]byte{0x80}, 256<<10)
	const strips = 65536
	offs := make([]uint32, strips)
	counts := make([]uint32, strips)
	for i := range counts {
		counts[i] = uint32(len(block))
	}
	data := buildStripTIFF(4096, 4096, tiffCompPack, block, offs, counts)

	start := time.Now()
	_, err := Extract(context.Background(), "overlap.tiff", data)
	took := time.Since(start)
	if err == nil || !strings.Contains(err.Error(), "more bytes than the file holds") {
		t.Fatalf("expected strip input error, got %v", err)
	}
	if took > 500*time.Millisecond {
		t.Fatalf("overlapping strips took %v, want well under 1 s", took)
	}
}

func TestExtractTIFFStopsAtRasterSize(t *testing.T) {
	// The first strip already holds the 2x2 raster; the second is a truncated literal run
	// that is never needed.
	payload := []byte{0xFD, 0xCC, 0x05, 0x01}
	data := buildStripTIFF(2, 2, tiffCompPack, payload, []uint32{0, 2}, []uint32{2, 2})
	res, err := Extract(context.Background(), "extra.tiff", data)
	if err != nil {
		t.Fatal(err)
	}
	if len(res.Pages) != 1 {
		t.Fatalf("expected 1 page, got %d", len(res.Pages))
	}
}

func TestExtractTIFFUncompressedMultiStrip(t *testing.T) {
	payload := []byte{10, 20, 30, 40}
	data := buildStripTIFF(2, 2, tiffCompNone, payload, []uint32{0, 2}, []uint32{2, 2})
	res, err := Extract(context.Background(), "rows.tiff", data)
	if err != nil {
		t.Fatal(err)
	}
	if len(res.Pages) != 1 || !res.Pages[0].NeedsOCR {
		t.Fatalf("unexpected pages: %+v", res.Pages)
	}
}

func TestExtractTIFFHonorsCanceledContext(t *testing.T) {
	payload := []byte{10, 20, 30, 40}
	data := buildStripTIFF(2, 2, tiffCompNone, payload, []uint32{0, 2}, []uint32{2, 2})
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := extractTIFF(ctx, data); !errors.Is(err, context.Canceled) {
		t.Fatalf("expected context.Canceled, got %v", err)
	}
}

func TestTIFFRasterBytesSaturates(t *testing.T) {
	ifd := tiffIFD{width: 16384, height: 16384, spp: 1 << 30, bps: []uint32{1 << 31}}
	if got := tiffRasterBytes(ifd); got != maxTIFFStripSz {
		t.Fatalf("tiffRasterBytes = %d, want saturation at %d", got, maxTIFFStripSz)
	}
	ifd = tiffIFD{width: 9, height: 3, spp: 1, bps: []uint32{1}}
	if got := tiffRasterBytes(ifd); got != 6 {
		t.Fatalf("tiffRasterBytes bilevel = %d, want 6", got)
	}
}

func TestTIFFStripInputBudgetAcrossPages(t *testing.T) {
	data := make([]byte, 1000)
	ifd := tiffIFD{stripCounts: []uint32{600, 300}}
	var st tiffExtractState
	for page := 1; page <= 2; page++ {
		if err := st.chargeStripInput(data, ifd); err != nil {
			t.Fatalf("page %d: %v", page, err)
		}
	}
	if err := st.chargeStripInput(data, ifd); err == nil {
		t.Fatal("expected the third page to exceed two file lengths of strip input")
	}
	if err := (&tiffExtractState{}).chargeStripInput(data, tiffIFD{stripCounts: []uint32{900, 101}}); err == nil {
		t.Fatal("expected one page reading more than the file to fail")
	}
}
