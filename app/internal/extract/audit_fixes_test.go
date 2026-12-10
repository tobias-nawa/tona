// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package extract

import (
	"archive/zip"
	"bytes"
	"context"
	"encoding/binary"
	"image"
	"image/color"
	"image/png"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
)

func buildISOBMFFWithISPE(w, h uint32) []byte {
	ispe := make([]byte, 20)
	binary.BigEndian.PutUint32(ispe[0:4], 20)
	copy(ispe[4:8], "ispe")
	binary.BigEndian.PutUint32(ispe[12:16], w)
	binary.BigEndian.PutUint32(ispe[16:20], h)

	ipco := make([]byte, 8+len(ispe))
	binary.BigEndian.PutUint32(ipco[0:4], uint32(len(ipco)))
	copy(ipco[4:8], "ipco")
	copy(ipco[8:], ispe)

	iprp := make([]byte, 8+len(ipco))
	binary.BigEndian.PutUint32(iprp[0:4], uint32(len(iprp)))
	copy(iprp[4:8], "iprp")
	copy(iprp[8:], ipco)

	// meta is a FullBox: 8-byte box header + 4-byte version/flags + child boxes.
	meta := make([]byte, 12+len(iprp))
	binary.BigEndian.PutUint32(meta[0:4], uint32(len(meta)))
	copy(meta[4:8], "meta")
	copy(meta[12:], iprp)
	return meta
}

func TestISOBMFFDimensionPreCheckRejectsBombBeforeConverter(t *testing.T) {
	origNative := nativeImageDecoder
	origLookup := lookupImageConverter
	t.Cleanup(func() {
		nativeImageDecoder = origNative
		lookupImageConverter = origLookup
	})
	called := false
	nativeImageDecoder = func(context.Context, string, []byte) ([]byte, error) {
		called = true
		return nil, errNativeDecoderUnavailable
	}
	lookupImageConverter = func() (string, func(in, out string) []string) {
		called = true
		return "should-not-run", nil
	}

	bomb := buildISOBMFFWithISPE(uint32(maxImageDim+500), 100)
	if _, err := extractConvertibleImage(context.Background(), ".heic", bomb); err == nil {
		t.Fatal("expected pixel bomb error from ISOBMFF ispe pre-check")
	}
	if called {
		t.Fatal("decoder/converter must not be invoked after ispe pre-check failure")
	}
}

func TestConvertViaExternalToolMultiFrameAndCleanup(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("shell script fake converter uses POSIX sh")
	}
	var pngBuf bytes.Buffer
	img := image.NewRGBA(image.Rect(0, 0, 2, 2))
	img.Set(0, 0, color.RGBA{R: 255, A: 255})
	if err := png.Encode(&pngBuf, img); err != nil {
		t.Fatal(err)
	}
	samplePNG := filepath.Join(t.TempDir(), "sample.png")
	if err := os.WriteFile(samplePNG, pngBuf.Bytes(), 0o600); err != nil {
		t.Fatal(err)
	}
	scriptPath := filepath.Join(t.TempDir(), "fake-heif.sh")
	dirRecord := filepath.Join(t.TempDir(), "staged-dir.txt")
	script := "#!/bin/sh\nout=\"$2\"\ndir=$(dirname \"$out\")\necho \"$dir\" > " + dirRecord + "\ncp " + samplePNG + " \"$dir/out-1.png\"\ncp " + samplePNG + " \"$dir/out-2.png\"\n"
	if err := os.WriteFile(scriptPath, []byte(script), 0o700); err != nil {
		t.Fatal(err)
	}

	res, err := convertViaExternalTool(
		context.Background(),
		scriptPath,
		func(in, out string) []string { return []string{in, out} },
		".heic",
		buildISOBMFFWithISPE(2, 2),
	)
	if err != nil {
		t.Fatalf("convertViaExternalTool multi-frame: %v", err)
	}
	if len(res.Pages) != 1 || res.Pages[0].ImageMime != "image/png" {
		t.Fatalf("unexpected result: %+v", res)
	}
	rawDir, err := os.ReadFile(dirRecord)
	if err != nil {
		t.Fatal(err)
	}
	stagedDir := strings.TrimSpace(string(rawDir))
	if _, err := os.Stat(stagedDir); !os.IsNotExist(err) {
		t.Fatalf("staging dir %q leaked after conversion (err=%v)", stagedDir, err)
	}
}

func TestOpenSafeZipClampsForgedCompressedSize64(t *testing.T) {
	// Build a valid small zip whose entry inflates past zipBombFloor with a high ratio,
	// then forge CompressedSize in the central directory to a huge value to try to bypass the ratio check.
	var buf bytes.Buffer
	zw := zip.NewWriter(&buf)
	w, err := zw.Create("word/document.xml")
	if err != nil {
		t.Fatal(err)
	}
	if _, err := w.Write(bytes.Repeat([]byte("A"), zipBombFloor+1<<20)); err != nil {
		t.Fatal(err)
	}
	if err := zw.Close(); err != nil {
		t.Fatal(err)
	}
	raw := buf.Bytes()
	// Patch central directory header (PK\x01\x02) compressed size (offset +20) to 0x7FFFFFFF.
	cd := bytes.Index(raw, []byte{0x50, 0x4b, 0x01, 0x02})
	if cd < 0 || cd+24 > len(raw) {
		t.Fatal("central directory header not found")
	}
	binary.LittleEndian.PutUint32(raw[cd+20:cd+24], 0x7FFFFFFF)
	if _, err := OpenSafeZip(raw); err == nil {
		t.Fatal("expected ErrZipBomb even with forged huge CompressedSize64")
	}
}
