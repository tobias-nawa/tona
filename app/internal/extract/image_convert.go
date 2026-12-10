// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package extract

import (
	"bytes"
	"context"
	"encoding/xml"
	"errors"
	"fmt"
	"image/png"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"time"

	"github.com/gen2brain/gav1d/avif"
)

const maxConvertedPNGBytes = 32 << 20

var (
	lookupImageConverter = findImageConverter
	nativeImageDecoder   = decodeOSImage
)

type svgCollector struct {
	lines []string
	cur   strings.Builder
	depth int
}

// extractSVG pulls readable text directly from <title>, <desc>, <text>, and <tspan> XML elements without OCR.
func extractSVG(data []byte) (*Result, error) {
	x := newSafeXML(data)
	c := &svgCollector{}
	for {
		tok, err := x.next()
		if errors.Is(err, io.EOF) {
			break
		}
		if err != nil {
			return nil, fmt.Errorf("parse svg xml: %w", err)
		}
		c.step(tok)
	}
	return &Result{
		Category: CategoryImage,
		Mime:     MimeOf(".svg"),
		Pages:    []Page{{N: 1, Text: clipText(strings.Join(c.lines, "\n"), maxExtractedText)}},
	}, nil
}

func (c *svgCollector) step(tok xml.Token) {
	switch v := tok.(type) {
	case xml.StartElement:
		if !isSVGTextTag(v.Name.Local) {
			return
		}
		if c.depth == 0 {
			c.cur.Reset()
		} else if c.cur.Len() > 0 && !strings.HasSuffix(c.cur.String(), " ") {
			c.cur.WriteByte(' ')
		}
		c.depth++
	case xml.CharData:
		if c.depth > 0 {
			c.cur.Write(v)
		}
	case xml.EndElement:
		if !isSVGTextTag(v.Name.Local) || c.depth == 0 {
			return
		}
		c.depth--
		if c.depth == 0 {
			if txt := strings.TrimSpace(c.cur.String()); txt != "" {
				c.lines = append(c.lines, txt)
			}
			c.cur.Reset()
		}
	}
}

func isSVGTextTag(local string) bool {
	switch local {
	case "title", "desc", "text", "tspan":
		return true
	default:
		return false
	}
}

// extractConvertibleImage decodes AVIF natively in pure Go on all platforms, and decodes
// HEIC/HEIF (or unsupported AVIF variants) via the native OS decoder (Windows WIC) first,
// then macOS sips or PATH heif-convert when available.
func extractConvertibleImage(ctx context.Context, ext string, data []byte) (*Result, error) {
	if ext == ".avif" {
		pngBytes, err := decodeNativeAVIF(data)
		if err == nil {
			return singlePNGOCRResult(pngBytes, ""), nil
		}
		if !errors.Is(err, avif.ErrUnsupported) {
			return nil, fmt.Errorf("decode %s: %w", ext, err)
		}
	}

	pngBytes, nativeErr := nativeImageDecoder(ctx, ext, data)
	if nativeErr == nil {
		if err := validateConvertedPNGBytes(pngBytes, ext); err != nil {
			return nil, err
		}
		return singlePNGOCRResult(pngBytes, ""), nil
	}
	if !shouldFallbackFromNative(nativeErr) {
		return nil, nativeErr
	}

	tool, argsFn := lookupImageConverter()
	if tool == "" {
		return nil, missingConverterError(runtime.GOOS, ext, nativeErr)
	}
	return convertViaExternalTool(ctx, tool, argsFn, ext, data)
}

func convertViaExternalTool(
	ctx context.Context,
	tool string,
	argsFn func(in, out string) []string,
	ext string,
	data []byte,
) (*Result, error) {
	inPath, outPath, cleanup, err := stageImageConversionFiles(ext, data)
	if err != nil {
		return nil, err
	}
	defer cleanup()

	cctx, cancel := context.WithTimeout(ctx, 20*time.Second)
	defer cancel()
	cmd := exec.CommandContext(cctx, tool, argsFn(inPath, outPath)...)
	if out, err := cmd.CombinedOutput(); err != nil {
		return nil, fmt.Errorf("convert %s via %s failed: %s", ext, tool, strings.TrimSpace(string(out)))
	}
	pngBytes, err := readValidatedConvertedPNG(outPath, ext)
	if err != nil {
		return nil, err
	}
	return singlePNGOCRResult(pngBytes, ""), nil
}

func stageImageConversionFiles(ext string, data []byte) (inPath, outPath string, cleanup func(), err error) {
	inFile, err := os.CreateTemp("", "tona-img-in-*"+ext)
	if err != nil {
		return "", "", nil, err
	}
	inPath, err = filepath.Abs(inFile.Name())
	if err != nil {
		_ = inFile.Close()
		_ = os.Remove(inFile.Name())
		return "", "", nil, err
	}
	if _, err := inFile.Write(data); err != nil {
		_ = inFile.Close()
		_ = os.Remove(inPath)
		return "", "", nil, err
	}
	if err := inFile.Close(); err != nil {
		_ = os.Remove(inPath)
		return "", "", nil, err
	}
	outFile, err := os.CreateTemp("", "tona-img-out-*.png")
	if err != nil {
		_ = os.Remove(inPath)
		return "", "", nil, err
	}
	outPath, err = filepath.Abs(outFile.Name())
	_ = outFile.Close()
	if err != nil {
		_ = os.Remove(inPath)
		_ = os.Remove(outFile.Name())
		return "", "", nil, err
	}
	cleanup = func() {
		_ = os.Remove(inPath)
		_ = os.Remove(outPath)
	}
	return inPath, outPath, cleanup, nil
}

func readValidatedConvertedPNG(outPath, ext string) ([]byte, error) {
	f, err := os.Open(outPath)
	if err != nil {
		return nil, fmt.Errorf("convert %s produced no PNG output", ext)
	}
	defer f.Close()
	pngBytes, err := io.ReadAll(io.LimitReader(f, maxConvertedPNGBytes+1))
	if err != nil || len(pngBytes) == 0 {
		return nil, fmt.Errorf("convert %s produced no PNG output", ext)
	}
	if err := validateConvertedPNGBytes(pngBytes, ext); err != nil {
		return nil, err
	}
	return pngBytes, nil
}

func validateConvertedPNGBytes(pngBytes []byte, ext string) error {
	if len(pngBytes) == 0 {
		return fmt.Errorf("convert %s produced no PNG output", ext)
	}
	if len(pngBytes) > maxConvertedPNGBytes {
		return fmt.Errorf("converted %s PNG exceeds %d MiB limit", ext, maxConvertedPNGBytes>>20)
	}
	cfg, err := png.DecodeConfig(bytes.NewReader(pngBytes))
	if err != nil {
		return fmt.Errorf("converted %s is not a valid PNG: %w", ext, err)
	}
	return checkImageBounds(cfg.Width, cfg.Height)
}

func findImageConverter() (string, func(in, out string) []string) {
	if runtime.GOOS == "darwin" {
		if p, err := exec.LookPath("sips"); err == nil {
			return p, func(in, out string) []string {
				return []string{"-s", "format", "png", in, "--out", out}
			}
		}
	}
	if p, err := exec.LookPath("heif-convert"); err == nil {
		return p, func(in, out string) []string {
			return []string{"-q", "90", "--", in, out}
		}
	}
	return "", nil
}
