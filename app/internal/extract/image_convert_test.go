// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package extract

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/binary"
	"errors"
	"hash/crc32"
	"image"
	"image/color"
	"image/png"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"

	"github.com/gen2brain/gav1d/avif"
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

func makeSmallPNGBytes(t *testing.T, w, h int) []byte {
	t.Helper()
	img := image.NewNRGBA(image.Rect(0, 0, w, h))
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			img.SetNRGBA(x, y, color.NRGBA{R: 40, G: 120, B: 200, A: 255})
		}
	}
	var buf bytes.Buffer
	if err := png.Encode(&buf, img); err != nil {
		t.Fatal(err)
	}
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
	if err := os.WriteFile(valid, makeSmallPNGBytes(t, 4, 4), 0o600); err != nil {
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

	origNative := nativeImageDecoder
	origLookup := lookupImageConverter
	t.Cleanup(func() {
		nativeImageDecoder = origNative
		lookupImageConverter = origLookup
	})
	nativeImageDecoder = func(context.Context, string, []byte) ([]byte, error) {
		return nil, errNativeDecoderUnavailable
	}
	lookupImageConverter = func() (string, func(in, out string) []string) {
		return script, func(in, out string) []string { return []string{in, out} }
	}
	_, err := Extract(context.Background(), "photo.heic", buildISOBMFFWithISPE(6, 4))
	if err == nil || !strings.Contains(err.Error(), "exceed safe limit") {
		t.Fatalf("expected dimension rejection from fake converter, got %v", err)
	}
}

func TestExtractNativeAVIFInProcessWithoutExternalTool(t *testing.T) {
	src := image.NewNRGBA(image.Rect(0, 0, 16, 12))
	for y := 0; y < 12; y++ {
		for x := 0; x < 16; x++ {
			src.SetNRGBA(x, y, color.NRGBA{R: 200, G: 80, B: 40, A: 255})
		}
	}
	var avifBuf bytes.Buffer
	if err := avif.Encode(&avifBuf, src, avif.EncodeOptions{Quality: 80, Speed: 8}); err != nil {
		t.Fatalf("encode test avif: %v", err)
	}

	origNative := nativeImageDecoder
	origLookup := lookupImageConverter
	t.Cleanup(func() {
		nativeImageDecoder = origNative
		lookupImageConverter = origLookup
	})
	nativeImageDecoder = func(context.Context, string, []byte) ([]byte, error) {
		t.Fatal("OS native decoder should not run for valid pure-Go AVIF")
		return nil, nil
	}
	lookupImageConverter = func() (string, func(in, out string) []string) {
		t.Fatal("external converter should not run for valid pure-Go AVIF")
		return "", nil
	}

	res, err := Extract(context.Background(), "scan.avif", avifBuf.Bytes())
	if err != nil {
		t.Fatalf("Extract AVIF failed: %v", err)
	}
	if res.Category != CategoryImage || res.Mime != "image/png" || len(res.Pages) != 1 || !res.Pages[0].NeedsOCR {
		t.Fatalf("unexpected AVIF result: %+v", res)
	}
	pngBytes, err := base64.StdEncoding.DecodeString(res.Pages[0].ImageBase64)
	if err != nil {
		t.Fatalf("decode base64 PNG: %v", err)
	}
	cfg, err := png.DecodeConfig(bytes.NewReader(pngBytes))
	if err != nil {
		t.Fatalf("decode converted PNG config: %v", err)
	}
	if cfg.Width != 16 || cfg.Height != 12 {
		t.Fatalf("decoded AVIF size = %dx%d, want 16x12", cfg.Width, cfg.Height)
	}
}

func TestExtractInvalidAVIFDoesNotFallbackToExternalTool(t *testing.T) {
	origLookup := lookupImageConverter
	t.Cleanup(func() { lookupImageConverter = origLookup })
	lookupImageConverter = func() (string, func(in, out string) []string) {
		t.Fatal("external converter must not be invoked for corrupt AVIF")
		return "", nil
	}
	if _, err := Extract(context.Background(), "broken.avif", []byte("not-an-avif")); err == nil {
		t.Fatal("expected error for corrupt AVIF")
	}
}

func TestExtractConvertibleImageFallbackOrder(t *testing.T) {
	origNative := nativeImageDecoder
	origLookup := lookupImageConverter
	t.Cleanup(func() {
		nativeImageDecoder = origNative
		lookupImageConverter = origLookup
	})

	t.Run("native succeeds without CLI lookup", func(t *testing.T) {
		wantPNG := makeSmallPNGBytes(t, 6, 4)
		nativeImageDecoder = func(context.Context, string, []byte) ([]byte, error) {
			return wantPNG, nil
		}
		lookupImageConverter = func() (string, func(in, out string) []string) {
			t.Fatal("CLI lookup must not run when native OS decoder succeeds")
			return "", nil
		}
		res, err := Extract(context.Background(), "photo.heic", buildISOBMFFWithISPE(6, 4))
		if err != nil || len(res.Pages) != 1 || res.Pages[0].ImageMime != "image/png" {
			t.Fatalf("native decode failed: res=%+v err=%v", res, err)
		}
	})

	t.Run("native bounds error stops without CLI fallback", func(t *testing.T) {
		nativeImageDecoder = func(context.Context, string, []byte) ([]byte, error) {
			return nil, checkImageBounds(maxImageDim+1, 10)
		}
		lookupImageConverter = func() (string, func(in, out string) []string) {
			t.Fatal("CLI fallback must not run after native bounds rejection")
			return "", nil
		}
		_, err := Extract(context.Background(), "bomb.heic", buildISOBMFFWithISPE(6, 4))
		if err == nil || !strings.Contains(err.Error(), "exceed safe limit") {
			t.Fatalf("expected bounds rejection, got %v", err)
		}
	})

	t.Run("native codec missing returns actionable error without CLI", func(t *testing.T) {
		nativeImageDecoder = func(context.Context, string, []byte) ([]byte, error) {
			return nil, wicCheckHR("WIC.CreateDecoderFromStream", hrWICComponentNotFound)
		}
		lookupImageConverter = func() (string, func(in, out string) []string) {
			return "", nil
		}
		_, err := Extract(context.Background(), "photo.heic", buildISOBMFFWithISPE(6, 4))
		if err == nil || !strings.Contains(err.Error(), "HEIF Image Extensions") {
			t.Fatalf("expected Windows HEIF Image Extensions guidance, got %v", err)
		}
	})

	t.Run("native bad header does not fall back to CLI", func(t *testing.T) {
		nativeImageDecoder = func(context.Context, string, []byte) ([]byte, error) {
			return nil, wicCheckHR("WIC.CreateDecoderFromStream", hrWICBadHeader)
		}
		lookupImageConverter = func() (string, func(in, out string) []string) {
			t.Fatal("CLI fallback must not run on corrupt header")
			return "", nil
		}
		_, err := Extract(context.Background(), "corrupt.heic", buildISOBMFFWithISPE(6, 4))
		if err == nil || !strings.Contains(err.Error(), "invalid or corrupt") {
			t.Fatalf("expected corrupt header error, got %v", err)
		}
	})

	t.Run("native oversized PNG dimensions rejected", func(t *testing.T) {
		nativeImageDecoder = func(context.Context, string, []byte) ([]byte, error) {
			return buildPNGHeaderOnly(maxImageDim+1, 10), nil
		}
		lookupImageConverter = func() (string, func(in, out string) []string) {
			t.Fatal("CLI fallback must not run on oversized native PNG")
			return "", nil
		}
		_, err := Extract(context.Background(), "huge.heic", buildISOBMFFWithISPE(6, 4))
		if err == nil || !strings.Contains(err.Error(), "exceed safe limit") {
			t.Fatalf("expected dimension error, got %v", err)
		}
	})
}

func TestWICPixelBufferSize(t *testing.T) {
	w, h, stride, bufSize, err := wicPixelBufferSize(100, 50)
	if err != nil || w != 100 || h != 50 || stride != 400 || bufSize != 20000 {
		t.Fatalf("wicPixelBufferSize(100, 50) = (%d,%d,%d,%d,%v)", w, h, stride, bufSize, err)
	}
	for _, tc := range []struct {
		name string
		w, h uint32
	}{
		{"zero width", 0, 10},
		{"zero height", 10, 0},
		{"over maxImageDim", maxImageDim + 1, 10},
		{"over maxImagePixels", 10000, 10000},
		{"uint32 max", math.MaxUint32, 2},
	} {
		if _, _, _, _, err := wicPixelBufferSize(tc.w, tc.h); err == nil {
			t.Errorf("wicPixelBufferSize(%s: %d,%d) succeeded, want error", tc.name, tc.w, tc.h)
		}
	}
}

func TestWICCheckHRAndCOMInit(t *testing.T) {
	if err := wicCheckHR("ok", hrOK); err != nil {
		t.Errorf("wicCheckHR(S_OK) = %v", err)
	}
	if err := wicCheckHR("false", hrFalse); err != nil {
		t.Errorf("wicCheckHR(S_FALSE) = %v", err)
	}
	if err := wicCheckHR("dec", hrWICComponentNotFound); !errors.Is(err, errWICCodecMissing) {
		t.Errorf("wicCheckHR(COMPONENTNOTFOUND) = %v, want errWICCodecMissing", err)
	}
	if err := wicCheckHR("dec", hrWICBadHeader); err == nil || !strings.Contains(err.Error(), "invalid or corrupt") {
		t.Errorf("wicCheckHR(BADHEADER) = %v", err)
	}
	if err := wicCheckHR("dec", 0x80004005); err == nil || !strings.Contains(err.Error(), "0x80004005") {
		t.Errorf("wicCheckHR(E_FAIL) = %v", err)
	}
	for _, tc := range []struct {
		hr         uint32
		wantOK     bool
		wantUninit bool
	}{
		{hrOK, true, true},
		{hrFalse, true, true},
		{hrRPCChangedMode, true, false},
		{0x8007000E, false, false},
	} {
		if ok, uninit := wicShouldUninitCOM(tc.hr); ok != tc.wantOK || uninit != tc.wantUninit {
			t.Errorf("wicShouldUninitCOM(0x%08x) = (%v,%v), want (%v,%v)", tc.hr, ok, uninit, tc.wantOK, tc.wantUninit)
		}
	}
}

func TestMissingConverterErrorMessages(t *testing.T) {
	for _, tc := range []struct {
		goos      string
		nativeErr error
		wantSub   string
	}{
		{"windows", errWICCodecMissing, "HEIF Image Extensions"},
		{"darwin", errNativeDecoderUnavailable, "sips"},
		{"linux", errNativeDecoderUnavailable, "heif-convert"},
		{"linux", errNativeDecoderUnavailable, "AVIF"},
	} {
		msg := missingConverterError(tc.goos, ".heic", tc.nativeErr).Error()
		if !strings.Contains(msg, tc.wantSub) {
			t.Errorf("missingConverterError(%s) = %q, want substring %q", tc.goos, msg, tc.wantSub)
		}
	}
}
