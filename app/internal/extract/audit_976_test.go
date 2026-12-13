// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package extract

import (
	"bytes"
	"context"
	"encoding/binary"
	"errors"
	"runtime"
	"strings"
	"testing"
	"time"
)

func buildCraftedIFDTIFF(entries [][4]uint32, payloadSize int) []byte {
	bo := binary.LittleEndian
	const payloadOff = 8
	ifdOff := uint32(payloadOff + payloadSize)

	var buf bytes.Buffer
	buf.WriteString("II")
	_ = binary.Write(&buf, bo, uint16(42))
	_ = binary.Write(&buf, bo, ifdOff)
	buf.Write(make([]byte, payloadSize))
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

func TestExtractTIFFHugeIFDEntriesFailFast(t *testing.T) {
	// 65,535 IFD entries each claiming 65,536 LONG values pointing at offset 8 (~1 MiB file).
	const numEntries = 65535
	entries := make([][4]uint32, numEntries)
	for i := range entries {
		entries[i] = [4]uint32{273, 4, 65536, 8}
	}
	data := buildCraftedIFDTIFF(entries, 256<<10)

	runtime.GC()
	var before, after runtime.MemStats
	runtime.ReadMemStats(&before)
	start := time.Now()
	_, err := Extract(context.Background(), "bomb.tiff", data)
	took := time.Since(start)
	runtime.ReadMemStats(&after)

	if err == nil || !strings.Contains(err.Error(), "too many entries") {
		t.Fatalf("expected too many entries error, got %v", err)
	}
	if took > 50*time.Millisecond {
		t.Fatalf("65535-entry TIFF took %v, want < 50ms", took)
	}
	if allocBytes := after.TotalAlloc - before.TotalAlloc; allocBytes > 1<<20 {
		t.Fatalf("65535-entry TIFF allocated %d bytes, want < 1 MiB", allocBytes)
	}
}

func TestExtractTIFFUnknownDuplicateAndOversizedTagsBounded(t *testing.T) {
	// 256 entries: 200 unknown tags, 50 duplicate StripOffsets, and oversized scalar ImageWidth.
	entries := make([][4]uint32, 0, maxTIFFIFDEntries)
	for i := 0; i < 200; i++ {
		entries = append(entries, [4]uint32{uint32(40000 + i), 4, 65536, 8})
	}
	for i := 0; i < 50; i++ {
		entries = append(entries, [4]uint32{273, 4, 65536, 8})
	}
	entries = append(entries,
		[4]uint32{256, 4, 65536, 8},
		[4]uint32{257, 4, 65536, 8},
		[4]uint32{258, 3, 65536, 8},
		[4]uint32{320, 3, 65536, 8},
	)
	data := buildCraftedIFDTIFF(entries, 256<<10)

	runtime.GC()
	var before, after runtime.MemStats
	runtime.ReadMemStats(&before)
	start := time.Now()
	_, err := Extract(context.Background(), "dup-tags.tiff", data)
	took := time.Since(start)
	runtime.ReadMemStats(&after)

	if err == nil {
		t.Fatal("expected invalid dimensions error for oversized scalar tags")
	}
	if took > 50*time.Millisecond {
		t.Fatalf("crafted 256-entry TIFF took %v, want < 50ms", took)
	}
	// At most one StripOffsets slice (256 KiB) plus minor overhead should be allocated.
	if allocBytes := after.TotalAlloc - before.TotalAlloc; allocBytes > 2<<20 {
		t.Fatalf("crafted 256-entry TIFF allocated %d bytes, want < 2 MiB", allocBytes)
	}
}

func TestExtractTIFFIgnoresUnknownAndDuplicateTagsOnValidImage(t *testing.T) {
	payload := []byte{10, 20, 30, 40}
	const payloadOff = 8
	ifdOff := uint32(payloadOff + len(payload))
	entries := [][4]uint32{
		{40001, 4, 65536, payloadOff}, // unknown tag with huge count must be skipped
		{256, 4, 1, 2},                // valid width = 2
		{256, 4, 1, 99999},            // duplicate width must be ignored
		{257, 4, 1, 2},                // height = 2
		{258, 3, 1, 8},                // bps = 8
		{259, 3, 1, tiffCompNone},     // uncompressed
		{262, 3, 1, tiffPhotoMinB},    // grayscale
		{273, 4, 1, payloadOff},       // strip offset
		{278, 4, 1, 2},                // rows per strip
		{279, 4, 1, 4},                // strip byte count
	}
	bo := binary.LittleEndian
	var buf bytes.Buffer
	buf.WriteString("II")
	_ = binary.Write(&buf, bo, uint16(42))
	_ = binary.Write(&buf, bo, ifdOff)
	buf.Write(payload)
	_ = binary.Write(&buf, bo, uint16(len(entries)))
	for _, e := range entries {
		_ = binary.Write(&buf, bo, uint16(e[0]))
		_ = binary.Write(&buf, bo, uint16(e[1]))
		_ = binary.Write(&buf, bo, e[2])
		_ = binary.Write(&buf, bo, e[3])
	}
	_ = binary.Write(&buf, bo, uint32(0))

	res, err := Extract(context.Background(), "valid-dup.tiff", buf.Bytes())
	if err != nil {
		t.Fatalf("expected valid TIFF to decode, got %v", err)
	}
	if len(res.Pages) != 1 || !res.Pages[0].NeedsOCR {
		t.Fatalf("unexpected pages: %+v", res.Pages)
	}
}

func TestReadTIFFIFDHonorsCanceledContext(t *testing.T) {
	data := buildStripTIFF(2, 2, tiffCompNone, []byte{1, 2, 3, 4}, []uint32{0}, []uint32{4})
	bo, firstIFD, err := parseTIFFHeader(data)
	if err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, _, err := readTIFFIFD(ctx, data, bo, firstIFD); !errors.Is(err, context.Canceled) {
		t.Fatalf("expected context.Canceled, got %v", err)
	}
}
