// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package extract

import (
	"bytes"
	"context"
	"encoding/binary"
	"encoding/xml"
	"errors"
	"fmt"
	"image/png"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"sort"
	"strings"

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
	if err := checkISOBMFFDimensions(data); err != nil {
		return nil, err
	}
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
	tmpDir, inPath, outPath, cleanup, err := stageImageConversionDir(ext, data)
	if err != nil {
		return nil, err
	}
	defer cleanup()

	if err := runImageConverter(ctx, tool, argsFn(inPath, outPath), tmpDir, inPath, filepath.Dir(outPath)); err != nil {
		if errors.Is(err, errCannotConfine) {
			return nil, fmt.Errorf("%s photos need heif-convert, but this system cannot isolate it (%v), so Tona does not run it: convert the photo to PNG, JPEG, or AVIF", strings.ToUpper(strings.TrimPrefix(ext, ".")), err)
		}
		if runtime.GOOS == "linux" && isMissingHEVCOutput(err.Error()) {
			return nil, fmt.Errorf("%s", linuxHEICMessage(strings.ToUpper(strings.TrimPrefix(ext, "."))))
		}
		return nil, fmt.Errorf("convert %s via %s failed: %w", ext, tool, err)
	}
	picked := pickConvertedPNGPath(filepath.Dir(outPath), outPath)
	pngBytes, err := readValidatedConvertedPNG(picked, ext)
	if err != nil {
		return nil, err
	}
	return singlePNGOCRResult(pngBytes, ""), nil
}

func stageImageConversionDir(ext string, data []byte) (tmpDir, inPath, outPath string, cleanup func(), err error) {
	tmpDir, err = os.MkdirTemp(converterTempRoot(), "tona-img-*")
	if err != nil {
		return "", "", "", nil, err
	}
	if runtime.GOOS != "windows" {
		_ = os.Chmod(tmpDir, 0o700)
	}
	absDir, err := filepath.Abs(tmpDir)
	if err != nil {
		_ = os.RemoveAll(tmpDir)
		return "", "", "", nil, err
	}
	// The input and the output live in separate folders: the confined decoder may read the one and write the other.
	inDir, outDir := filepath.Join(absDir, "in"), filepath.Join(absDir, "out")
	for _, d := range []string{inDir, outDir} {
		if err := os.Mkdir(d, 0o700); err != nil {
			_ = os.RemoveAll(absDir)
			return "", "", "", nil, err
		}
	}
	inPath = filepath.Join(inDir, "in"+ext)
	if err := os.WriteFile(inPath, data, 0o600); err != nil {
		_ = os.RemoveAll(absDir)
		return "", "", "", nil, err
	}
	outPath = filepath.Join(outDir, "out.png")
	cleanup = func() { _ = os.RemoveAll(absDir) }
	return absDir, inPath, outPath, cleanup, nil
}

func isNonEmptyRegularFile(path string) bool {
	info, err := os.Stat(path)
	return err == nil && info.Mode().IsRegular() && info.Size() > 0
}

// pickConvertedPNGPath selects out.png when non-empty, or the first numbered frame (e.g. out-1.png)
// produced by multi-frame heif-convert runs inside the private staging directory.
func pickConvertedPNGPath(tmpDir, outPath string) string {
	for _, cand := range []string{outPath, filepath.Join(tmpDir, "out-1.png")} {
		if isNonEmptyRegularFile(cand) {
			return cand
		}
	}
	entries, err := os.ReadDir(tmpDir)
	if err != nil {
		return outPath
	}
	var names []string
	for _, e := range entries {
		if !e.IsDir() && strings.HasPrefix(e.Name(), "out-") && strings.HasSuffix(e.Name(), ".png") {
			names = append(names, e.Name())
		}
	}
	sort.Strings(names)
	for _, name := range names {
		if cand := filepath.Join(tmpDir, name); isNonEmptyRegularFile(cand) {
			return cand
		}
	}
	return outPath
}

const (
	maxISOBMFFBoxes = 2048
	maxISOBMFFDepth = 8
)

// checkISOBMFFDimensions scans ISO BMFF container boxes (meta -> iprp -> ipco -> ispe) in HEIC/HEIF/AVIF
// inputs and rejects pixel bombs or malformed containers before invoking OS or external decoders.
func checkISOBMFFDimensions(data []byte) error {
	if len(data) < 8 {
		return fmt.Errorf("invalid ISOBMFF image: truncated container header")
	}
	budget := maxISOBMFFBoxes
	return scanISOBMFFBoxes(data, 0, &budget)
}

func scanISOBMFFBoxes(buf []byte, depth int, budget *int) error {
	if depth > maxISOBMFFDepth {
		return fmt.Errorf("invalid ISOBMFF image: box nesting exceeds depth limit %d", maxISOBMFFDepth)
	}
	for off := 0; off < len(buf); {
		if *budget <= 0 {
			return fmt.Errorf("invalid ISOBMFF image: box count exceeds limit %d", maxISOBMFFBoxes)
		}
		if off+8 > len(buf) {
			return fmt.Errorf("invalid ISOBMFF image: truncated box header")
		}
		*budget--
		size := uint64(binary.BigEndian.Uint32(buf[off : off+4]))
		boxType := string(buf[off+4 : off+8])
		hdrLen := uint64(8)
		if size == 1 {
			if off+16 > len(buf) {
				return fmt.Errorf("invalid ISOBMFF image: truncated extended box header")
			}
			size = binary.BigEndian.Uint64(buf[off+8 : off+16])
			hdrLen = 16
		} else if size == 0 {
			size = uint64(len(buf) - off)
		}
		if size < hdrLen || size > uint64(len(buf)-off) {
			return fmt.Errorf("invalid ISOBMFF image: malformed box size")
		}
		payload := buf[off+int(hdrLen) : off+int(size)]
		if err := checkISOBMFFBox(boxType, payload, depth, budget); err != nil {
			return err
		}
		off += int(size)
	}
	return nil
}

func checkISOBMFFBox(boxType string, payload []byte, depth int, budget *int) error {
	switch boxType {
	case "ispe":
		// ISO/IEC 23008-12 ImageSpatialExtentsProperty: 4-byte FullBox version/flags + uint32 width + uint32 height.
		if len(payload) < 12 {
			return fmt.Errorf("invalid ISOBMFF image: truncated ispe box")
		}
		w := binary.BigEndian.Uint32(payload[4:8])
		h := binary.BigEndian.Uint32(payload[8:12])
		if w > uint32(maxImageDim) || h > uint32(maxImageDim) {
			return checkImageBounds(maxImageDim+1, 1)
		}
		return checkImageBounds(int(w), int(h))
	case "meta":
		if len(payload) < 4 {
			return fmt.Errorf("invalid ISOBMFF image: truncated meta box")
		}
		return scanISOBMFFBoxes(payload[4:], depth+1, budget)
	case "iprp", "ipco":
		return scanISOBMFFBoxes(payload, depth+1, budget)
	default:
		return nil
	}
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
