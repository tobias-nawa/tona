// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package extract

import (
	"bytes"
	"context"
	"encoding/binary"
	"hash/crc32"
	"image"
	"image/png"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
)

func buildPNGHeaderOnly(w, h uint32) []byte {
	var buf bytes.Buffer
	buf.Write([]byte{0x89, 'P', 'N', 'G', '\r', '\n', 0x1A, '\n'})
	var ihdr [13]byte
	binary.BigEndian.PutUint32(ihdr[0:4], w)
	binary.BigEndian.PutUint32(ihdr[4:8], h)
	ihdr[8] = 8 // bit depth
	ihdr[9] = 2 // RGB
	_ = binary.Write(&buf, binary.BigEndian, uint32(len(ihdr)))
	buf.WriteString("IHDR")
	buf.Write(ihdr[:])
	crc := crc32.NewIEEE()
	_, _ = crc.Write([]byte("IHDR"))
	_, _ = crc.Write(ihdr[:])
	_ = binary.Write(&buf, binary.BigEndian, crc.Sum32())
	return buf.Bytes()
}

func TestReadValidatedConvertedPNGRejectsOversizedAndHugeDimensions(t *testing.T) {
	dir := t.TempDir()

	oversized := filepath.Join(dir, "big.png")
	f, err := os.Create(oversized)
	if err != nil {
		t.Fatal(err)
	}
	if err := f.Truncate(maxConvertedPNGBytes + 1); err != nil {
		_ = f.Close()
		t.Fatal(err)
	}
	_ = f.Close()
	if _, err := readValidatedConvertedPNG(oversized, ".heic"); err == nil || !strings.Contains(err.Error(), "exceeds") {
		t.Fatalf("expected oversized PNG error, got %v", err)
	}

	hugeDim := filepath.Join(dir, "huge.png")
	if err := os.WriteFile(hugeDim, buildPNGHeaderOnly(maxImageDim+1, 100), 0o600); err != nil {
		t.Fatal(err)
	}
	if _, err := readValidatedConvertedPNG(hugeDim, ".avif"); err == nil || !strings.Contains(err.Error(), "exceed safe limit") {
		t.Fatalf("expected dimension limit error, got %v", err)
	}

	valid := filepath.Join(dir, "ok.png")
	var validBuf bytes.Buffer
	if err := png.Encode(&validBuf, image.NewRGBA(image.Rect(0, 0, 4, 4))); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(valid, validBuf.Bytes(), 0o600); err != nil {
		t.Fatal(err)
	}
	got, err := readValidatedConvertedPNG(valid, ".heic")
	if err != nil || len(got) == 0 {
		t.Fatalf("valid converted PNG failed: err=%v len=%d", err, len(got))
	}
}

func TestExtractConvertibleImageUsesAbsolutePathsAndChecksBounds(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("shell script fake converter is POSIX-only")
	}
	dir := t.TempDir()
	fixture := filepath.Join(dir, "fixture.png")
	if err := os.WriteFile(fixture, buildPNGHeaderOnly(20000, 20000), 0o600); err != nil {
		t.Fatal(err)
	}
	script := filepath.Join(dir, "fake-convert.sh")
	body := "#!/bin/sh\n" +
		"case \"$1\" in /*) ;; *) echo 'non-abs-in' >&2; exit 2;; esac\n" +
		"case \"$2\" in /*) ;; *) echo 'non-abs-out' >&2; exit 3;; esac\n" +
		"cp " + fixture + " \"$2\"\n"
	if err := os.WriteFile(script, []byte(body), 0o700); err != nil {
		t.Fatal(err)
	}

	orig := lookupImageConverter
	t.Cleanup(func() { lookupImageConverter = orig })
	lookupImageConverter = func() (string, func(in, out string) []string) {
		return script, func(in, out string) []string { return []string{in, out} }
	}
	_, err := Extract(context.Background(), "photo.heic", []byte("fake-heic"))
	if err == nil || !strings.Contains(err.Error(), "exceed safe limit") {
		t.Fatalf("expected dimension rejection from fake converter, got %v", err)
	}
}
