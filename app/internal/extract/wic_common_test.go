// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package extract

import (
	"errors"
	"strings"
	"testing"
)

func TestWICCheckHRMapsMissingHEVCHResultsToCodecMissing(t *testing.T) {
	for _, tc := range []struct {
		name string
		hr   uint32
	}{
		{"WINCODEC_ERR_COMPONENTNOTFOUND", hrWICComponentNotFound},
		{"WINCODEC_ERR_COMPONENTINITIALIZEFAILURE", hrWICComponentInitFailure},
		{"WINCODEC_ERR_UNKNOWNIMAGEFORMAT", hrWICUnknownImageFormat},
		{"MF_E_TOPO_CODEC_NOT_FOUND", hrMFTopoCodecNotFound},
	} {
		err := wicCheckHR("WIC.CreateDecoderFromStream", tc.hr)
		if !errors.Is(err, errWICCodecMissing) {
			t.Errorf("%s (0x%08x): got %v, want errWICCodecMissing", tc.name, tc.hr, err)
		}
		if !shouldFallbackFromNative(err) {
			t.Errorf("%s (0x%08x): expected shouldFallbackFromNative == true", tc.name, tc.hr)
		}
	}
}

func TestMissingConverterErrorMentionsBothHEIFAndHEVCOnWindows(t *testing.T) {
	msg := missingConverterError("windows", ".heic", errWICCodecMissing).Error()
	for _, want := range []string{"HEIF Image Extensions", "HEVC Video Extensions"} {
		if !strings.Contains(msg, want) {
			t.Errorf("missingConverterError(windows) = %q, want substring %q", msg, want)
		}
	}
}

func TestLinuxHEICMessageNamesTheInstallStep(t *testing.T) {
	msg := missingConverterError("linux", ".heic", errNativeDecoderUnavailable).Error()
	for _, want := range []string{"HEIC photos", "libheif-examples", "libheif-freeworld", "PNG, JPEG, or AVIF"} {
		if !strings.Contains(msg, want) {
			t.Errorf("linux message %q lacks %q", msg, want)
		}
	}
	if strings.Count(msg, ". ") != 0 {
		t.Errorf("must be one sentence: %q", msg)
	}
	for _, out := range []string{"Unsupported codec: HEVC", "No decoder available for HEVC", "decoder plugin not found"} {
		if !isMissingHEVCOutput(out) {
			t.Errorf("%q should be read as a missing decoder", out)
		}
	}
	if isMissingHEVCOutput("Input file is corrupt") {
		t.Error("a corrupt file is not a missing decoder")
	}
}
