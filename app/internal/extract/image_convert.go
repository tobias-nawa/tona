// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package extract

import (
	"context"
	"encoding/xml"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"runtime"
	"strings"
	"time"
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

// extractConvertibleImage converts HEIC/HEIF/AVIF to PNG using macOS sips or PATH heif-convert when available.
func extractConvertibleImage(ctx context.Context, ext string, data []byte) (*Result, error) {
	tool, argsFn := findImageConverter()
	if tool == "" {
		return nil, fmt.Errorf(
			"%s images require sips (macOS) or heif-convert on PATH; convert to PNG or JPEG, or install libheif-examples",
			strings.ToUpper(strings.TrimPrefix(ext, ".")),
		)
	}
	inFile, err := os.CreateTemp("", "tona-img-in-*"+ext)
	if err != nil {
		return nil, err
	}
	inPath := inFile.Name()
	defer os.Remove(inPath)
	if _, err := inFile.Write(data); err != nil {
		_ = inFile.Close()
		return nil, err
	}
	if err := inFile.Close(); err != nil {
		return nil, err
	}
	outFile, err := os.CreateTemp("", "tona-img-out-*.png")
	if err != nil {
		return nil, err
	}
	outPath := outFile.Name()
	_ = outFile.Close()
	defer os.Remove(outPath)

	cctx, cancel := context.WithTimeout(ctx, 20*time.Second)
	defer cancel()
	cmd := exec.CommandContext(cctx, tool, argsFn(inPath, outPath)...)
	if out, err := cmd.CombinedOutput(); err != nil {
		return nil, fmt.Errorf("convert %s via %s failed: %s", ext, tool, strings.TrimSpace(string(out)))
	}
	pngBytes, err := os.ReadFile(outPath)
	if err != nil || len(pngBytes) == 0 {
		return nil, fmt.Errorf("convert %s produced no PNG output", ext)
	}
	return singlePNGOCRResult(pngBytes, ""), nil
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
			return []string{"-q", "90", in, out}
		}
	}
	return "", nil
}
