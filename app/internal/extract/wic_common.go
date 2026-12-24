// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package extract

import (
	"errors"
	"fmt"
	"math"
	"strings"
)

// Windows COM / WIC HRESULT values (from Windows SDK winerror.h and mferror.h).
const (
	hrOK                      uint32 = 0x00000000
	hrFalse                   uint32 = 0x00000001
	hrRPCChangedMode          uint32 = 0x80010106
	hrWICUnknownImageFormat   uint32 = 0x88982F07
	hrWICComponentNotFound    uint32 = 0x88982F50
	hrWICBadHeader            uint32 = 0x88982F61
	hrWICComponentInitFailure uint32 = 0x88982F8B
	hrMFTopoCodecNotFound     uint32 = 0xC00D5212

	// maxWICPixelBytes bounds the 32bpp RGBA pixel buffer allocated before PNG encoding (64M pixels * 4 bytes = 256 MiB).
	maxWICPixelBytes int64 = maxImagePixels * 4
)

var (
	errNativeDecoderUnavailable = errors.New("native image decoder unavailable")
	errWICCodecMissing          = errors.New("windows WIC codec not installed")
)

// wicPixelBufferSize validates decoded frame dimensions and computes the RGBA stride and buffer length
// without integer overflow, rejecting decompression bombs before allocating pixel memory.
func wicPixelBufferSize(w, h uint32) (width, height, stride, bufSize int, err error) {
	if w == 0 || h == 0 {
		return 0, 0, 0, 0, errors.New("image has invalid dimensions")
	}
	if uint64(w) > maxImageDim || uint64(h) > maxImageDim {
		return 0, 0, 0, 0, fmt.Errorf("image dimensions %dx%d exceed safe limit", w, h)
	}
	if err := checkImageBounds(int(w), int(h)); err != nil {
		return 0, 0, 0, 0, err
	}
	stride64 := int64(w) * 4
	buf64 := stride64 * int64(h)
	if buf64 <= 0 || buf64 > maxWICPixelBytes || buf64 > math.MaxUint32 {
		return 0, 0, 0, 0, fmt.Errorf("image pixel buffer %d bytes exceeds safe limit", buf64)
	}
	return int(w), int(h), int(stride64), int(buf64), nil
}

// wicCheckHR converts a COM/WIC HRESULT into a Go error. Positive/zero values indicate success.
func wicCheckHR(step string, hr uint32) error {
	if int32(hr) >= 0 {
		return nil
	}
	switch hr {
	case hrWICComponentNotFound, hrWICComponentInitFailure, hrWICUnknownImageFormat, hrMFTopoCodecNotFound:
		return fmt.Errorf("%s: %w (HRESULT 0x%08x)", step, errWICCodecMissing, hr)
	case hrWICBadHeader:
		return fmt.Errorf("%s: invalid or corrupt image header (HRESULT 0x%08x)", step, hr)
	default:
		return fmt.Errorf("%s failed (HRESULT 0x%08x)", step, hr)
	}
}

// wicShouldUninitCOM interprets CoInitializeEx return codes.
// RPC_E_CHANGED_MODE means COM is already initialized in another apartment mode on this thread:
// COM calls can proceed, and CoUninitialize must not be called.
func wicShouldUninitCOM(hr uint32) (ok, needUninit bool) {
	switch hr {
	case hrOK, hrFalse:
		return true, true
	case hrRPCChangedMode:
		return true, false
	default:
		return int32(hr) >= 0, int32(hr) >= 0
	}
}

// shouldFallbackFromNative reports whether a native decoder error means the platform lacks a decoder
// and an external fallback tool (such as macOS sips or PATH heif-convert) may be tried.
// Security rejections (dimensions, size) and corrupt-header errors never fall back.
func shouldFallbackFromNative(err error) bool {
	return errors.Is(err, errNativeDecoderUnavailable) || errors.Is(err, errWICCodecMissing)
}

func missingConverterError(goos, ext string, nativeErr error) error {
	label := strings.ToUpper(strings.TrimPrefix(ext, "."))
	if goos == "windows" || errors.Is(nativeErr, errWICCodecMissing) {
		return fmt.Errorf(
			"%s images on Windows require HEIF Image Extensions and HEVC Video Extensions from Microsoft Store (or heif-convert on PATH); or convert to PNG, JPEG, or AVIF",
			label,
		)
	}
	if goos == "darwin" {
		return fmt.Errorf(
			"%s images require macOS sips or heif-convert on PATH; convert to PNG, JPEG, or AVIF",
			label,
		)
	}
	return fmt.Errorf("%s", linuxHEICMessage(label))
}

// linuxHEICMessage is the one sentence shown on Linux when no working HEIC decoder is available. HEIC photos use
// HEVC video coding, which Fedora leaves out of its default libheif for patent reasons (RPM Fusion provides it).
func linuxHEICMessage(label string) string {
	return label + " photos need a decoder that is not installed: install heif-convert (sudo apt install libheif-examples, " +
		"or on Fedora sudo dnf install libheif-tools libheif-freeworld with RPM Fusion enabled), or convert the photo to PNG, JPEG, or AVIF."
}

// isMissingHEVCOutput reports whether heif-convert output says the HEVC decoder plugin is missing, so the user gets
// the install sentence instead of the raw tool text.
func isMissingHEVCOutput(msg string) bool {
	m := strings.ToLower(msg)
	return strings.Contains(m, "unsupported") || strings.Contains(m, "no decoder") || strings.Contains(m, "decoder plugin") ||
		strings.Contains(m, "hevc") && strings.Contains(m, "not")
}
