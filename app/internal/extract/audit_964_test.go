// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package extract

import (
	"bytes"
	"context"
	"encoding/binary"
	"strings"
	"testing"
)

func makeISOBMFFBox(boxType string, payload []byte) []byte {
	out := make([]byte, 8+len(payload))
	binary.BigEndian.PutUint32(out[0:4], uint32(len(out)))
	copy(out[4:8], boxType)
	copy(out[8:], payload)
	return out
}

func makeISOBMFFBox64(boxType string, payload []byte) []byte {
	out := make([]byte, 16+len(payload))
	binary.BigEndian.PutUint32(out[0:4], 1)
	copy(out[4:8], boxType)
	binary.BigEndian.PutUint64(out[8:16], uint64(len(out)))
	copy(out[16:], payload)
	return out
}

func TestISOBMFFDimensionPreCheckFailsClosed(t *testing.T) {
	t.Run("2048 free boxes before oversized ispe rejected", func(t *testing.T) {
		var buf bytes.Buffer
		freeBox := makeISOBMFFBox("free", nil)
		for i := 0; i < maxISOBMFFBoxes; i++ {
			buf.Write(freeBox)
		}
		buf.Write(buildISOBMFFWithISPE(uint32(maxImageDim+500), 100))

		origNative := nativeImageDecoder
		origLookup := lookupImageConverter
		t.Cleanup(func() {
			nativeImageDecoder = origNative
			lookupImageConverter = origLookup
		})
		nativeImageDecoder = func(context.Context, string, []byte) ([]byte, error) {
			t.Fatal("native decoder must not run after box budget exhaustion")
			return nil, nil
		}
		lookupImageConverter = func() (string, func(in, out string) []string) {
			t.Fatal("external converter must not run after box budget exhaustion")
			return "", nil
		}
		_, err := extractConvertibleImage(context.Background(), ".heic", buf.Bytes())
		if err == nil || !strings.Contains(err.Error(), "box count exceeds") {
			t.Fatalf("expected box count limit error, got %v", err)
		}
	})

	t.Run("excessive nesting depth rejected", func(t *testing.T) {
		inner := buildISOBMFFWithISPE(uint32(maxImageDim+500), 100)
		nested := inner
		for i := 0; i <= maxISOBMFFDepth; i++ {
			nested = makeISOBMFFBox("iprp", nested)
		}
		err := checkISOBMFFDimensions(nested)
		if err == nil || !strings.Contains(err.Error(), "depth limit") {
			t.Fatalf("expected depth limit error, got %v", err)
		}
	})

	t.Run("truncated and malformed box headers rejected", func(t *testing.T) {
		cases := []struct {
			name string
			data []byte
		}{
			{"short container", []byte("short")},
			{"trailing truncated header", append(makeISOBMFFBox("ftyp", []byte("heic")), 0, 0, 0)},
			{"truncated extended size header", []byte{0, 0, 0, 1, 'f', 'r', 'e', 'e', 0, 0, 0, 0}},
			{"size smaller than header", []byte{0, 0, 0, 4, 'f', 'r', 'e', 'e'}},
			{"size exceeds remaining buffer", []byte{0, 0, 0, 40, 'f', 'r', 'e', 'e', 1, 2, 3, 4}},
			{"extended size smaller than 16", []byte{0, 0, 0, 1, 'f', 'r', 'e', 'e', 0, 0, 0, 0, 0, 0, 0, 12}},
			{"truncated ispe payload", makeISOBMFFBox("meta", append([]byte{0, 0, 0, 0}, makeISOBMFFBox("iprp", makeISOBMFFBox("ipco", makeISOBMFFBox("ispe", []byte{0, 0, 0, 0, 0, 1})))...))},
			{"truncated meta payload", makeISOBMFFBox("meta", []byte{0, 0})},
		}
		for _, tc := range cases {
			if err := checkISOBMFFDimensions(tc.data); err == nil {
				t.Errorf("%s: checkISOBMFFDimensions succeeded, want error", tc.name)
			}
		}
	})

	t.Run("valid container with 64-bit extended box size passes", func(t *testing.T) {
		valid := append(makeISOBMFFBox64("ftyp", []byte("heic")), buildISOBMFFWithISPE(640, 480)...)
		if err := checkISOBMFFDimensions(valid); err != nil {
			t.Fatalf("valid ISOBMFF container failed: %v", err)
		}
	})
}
