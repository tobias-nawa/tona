// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package documents

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"strings"

	"github.com/tobias-nawa/tona/app/internal/parseclient"
)

const (
	// PreviewMaxDim bounds the longest edge of Page-1 visual thumbnails in the detail pane.
	PreviewMaxDim = 900
	// ViewerMaxDim bounds the longest edge of full-page renders inside the Document Viewer.
	ViewerMaxDim = parseclient.DefaultRenderDim
	// MaxViewerPage caps the 1-based page number accepted by page rendering routes.
	MaxViewerPage = 200_000
)

var (
	// ErrNoPreview reports that a document format has no raster image preview (e.g. Office, Markdown, EML, text).
	ErrNoPreview = errors.New("document has no raster preview")
	// ErrNotPDF reports that a page-render request targeted a non-PDF document.
	ErrNotPDF = errors.New("document is not a PDF")
	// ErrPageOutOfRange reports that the requested 1-based page index is invalid or beyond page_count.
	ErrPageOutOfRange = errors.New("page number out of range")
	// ErrPreviewUnavailable reports that sandboxed PDF rendering (tona-parse) is unavailable.
	ErrPreviewUnavailable = errors.New("PDF renderer is not available")
)

var (
	pngHeader  = []byte{0x89, 'P', 'N', 'G', '\r', '\n', 0x1a, '\n'}
	jpegHeader = []byte{0xff, 0xd8, 0xff}
	riffHeader = []byte("RIFF")
	webpHeader = []byte("WEBP")
)

// PreviewData holds validated raster preview or rendered PDF page bytes ready to serve with nosniff.
type PreviewData struct {
	Data      []byte
	Mime      string
	Page      int
	PageCount int
	Width     int
	Height    int
}

// Preview returns Page-1 visual preview bytes for PDFs (rendered via sandboxed tona-parse at PreviewMaxDim and cached
// under .tona/thumbs/) and validated raster images (PNG, JPEG, WebP). Documents without a raster preview return
// ErrNoPreview so the HTTP layer can answer 204 No Content cleanly.
func (s *Store) Preview(ctx context.Context, id string, renderer parseclient.PDFRenderer) (*PreviewData, error) {
	d, err := s.Get(id)
	if err != nil {
		return nil, err
	}
	if d.State == StateFailed {
		return nil, ErrNoPreview
	}
	if isPDFName(d.OrigName) {
		return s.renderPDFPageForDoc(ctx, d, 1, PreviewMaxDim, renderer)
	}
	if mime, ok := safeRasterPreviewMime(d.OrigName); ok {
		return s.readValidatedRasterPreview(d, mime)
	}
	return nil, ErrNoPreview
}

// RenderPDFPage renders 1-based page n of a PDF document at maxDim (default ViewerMaxDim), caching PNGs on disk under
// <root>/.tona/thumbs/<doc_id>_p<page>_<maxdim>.png with 0600 permissions for shared documents.
func (s *Store) RenderPDFPage(ctx context.Context, id string, page int, maxDim int, renderer parseclient.PDFRenderer) (*PreviewData, error) {
	if page < 1 || page > MaxViewerPage {
		return nil, ErrPageOutOfRange
	}
	d, err := s.Get(id)
	if err != nil {
		return nil, err
	}
	if !isPDFName(d.OrigName) {
		return nil, ErrNotPDF
	}
	if d.State == StateFailed {
		return nil, ErrPreviewUnavailable
	}
	return s.renderPDFPageForDoc(ctx, d, page, maxDim, renderer)
}

func (s *Store) renderPDFPageForDoc(ctx context.Context, d Document, page, maxDim int, renderer parseclient.PDFRenderer) (*PreviewData, error) {
	if page < 1 || page > MaxViewerPage {
		return nil, ErrPageOutOfRange
	}
	if d.PageCount > 0 && page > d.PageCount {
		return nil, ErrPageOutOfRange
	}
	dim := normalizeRenderDim(maxDim)
	if !d.IsLocal() {
		if cached, ok := s.readThumbCache(d.ID, page, dim); ok {
			return &PreviewData{Data: cached, Mime: "image/png", Page: page, PageCount: d.PageCount}, nil
		}
	}
	if renderer == nil {
		return nil, ErrPreviewUnavailable
	}
	raw, _, err := s.FileBytes(d.ID)
	if err != nil {
		return nil, err
	}
	rendered, err := renderer.RenderPDFPage(ctx, raw, page, dim)
	if err != nil {
		return nil, classifyRenderError(err)
	}
	if !validRasterBytes(rendered.ImageMime, rendered.ImageData) {
		return nil, errors.New("rendered PDF page failed image validation")
	}
	if rendered.PageCount > 0 && rendered.PageCount != d.PageCount {
		_, _ = s.db.Exec(`UPDATE documents SET page_count = ? WHERE id = ?`, rendered.PageCount, d.ID)
	}
	if !d.IsLocal() && rendered.ImageMime == "image/png" {
		_ = s.writeThumbCache(d.ID, page, dim, rendered.ImageData)
	}
	return &PreviewData{
		Data:      rendered.ImageData,
		Mime:      rendered.ImageMime,
		Page:      rendered.Page,
		PageCount: rendered.PageCount,
		Width:     rendered.Width,
		Height:    rendered.Height,
	}, nil
}

func (s *Store) readValidatedRasterPreview(d Document, expectedMime string) (*PreviewData, error) {
	raw, _, err := s.FileBytes(d.ID)
	if err != nil {
		return nil, err
	}
	if !validRasterBytes(expectedMime, raw) {
		return nil, ErrNoPreview
	}
	return &PreviewData{Data: raw, Mime: expectedMime, Page: 1, PageCount: 1}, nil
}

// PurgeThumbCache deletes every cached thumbnail and rendered page PNG for docID under .tona/thumbs/.
func (s *Store) PurgeThumbCache(docID string) {
	if !isSafeCacheID(docID) {
		return
	}
	dir := s.thumbsDir()
	entries, err := os.ReadDir(dir)
	if err != nil {
		return
	}
	prefix := docID + "_p"
	for _, entry := range entries {
		name := entry.Name()
		if !entry.IsDir() && strings.HasPrefix(name, prefix) && strings.HasSuffix(name, ".png") {
			_ = os.Remove(filepath.Join(dir, name))
		}
	}
}

func (s *Store) thumbsDir() string {
	return filepath.Join(s.root, ".tona", "thumbs")
}

func (s *Store) thumbCachePath(docID string, page, maxDim int) (string, error) {
	if !isSafeCacheID(docID) || page < 1 || maxDim < parseclient.MinRenderDim {
		return "", errors.New("invalid thumbnail cache key")
	}
	dir := s.thumbsDir()
	name := fmt.Sprintf("%s_p%d_%d.png", docID, page, maxDim)
	full := filepath.Join(dir, name)
	rel, err := filepath.Rel(dir, full)
	if err != nil || rel != name || strings.Contains(rel, "..") {
		return "", errors.New("thumbnail cache path escapes thumbs directory")
	}
	return full, nil
}

func (s *Store) readThumbCache(docID string, page, maxDim int) ([]byte, bool) {
	p, err := s.thumbCachePath(docID, page, maxDim)
	if err != nil {
		return nil, false
	}
	data, err := os.ReadFile(p)
	if err != nil || !bytes.HasPrefix(data, pngHeader) {
		return nil, false
	}
	return data, true
}

func (s *Store) writeThumbCache(docID string, page, maxDim int, pngBytes []byte) error {
	target, err := s.thumbCachePath(docID, page, maxDim)
	if err != nil {
		return err
	}
	dir := s.thumbsDir()
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return err
	}
	if runtime.GOOS != "windows" {
		_ = os.Chmod(dir, 0o700)
	}
	tmp, err := os.CreateTemp(dir, ".thumb-*.tmp")
	if err != nil {
		return err
	}
	tmpPath := tmp.Name()
	if runtime.GOOS != "windows" {
		_ = tmp.Chmod(0o600)
	}
	_, werr := tmp.Write(pngBytes)
	cerr := tmp.Close()
	if werr != nil || cerr != nil {
		_ = os.Remove(tmpPath)
		if werr != nil {
			return werr
		}
		return cerr
	}
	if err := os.Rename(tmpPath, target); err != nil {
		_ = os.Remove(tmpPath)
		return err
	}
	if runtime.GOOS != "windows" {
		_ = os.Chmod(target, 0o600)
	}
	return nil
}

func normalizeRenderDim(maxDim int) int {
	if maxDim <= 0 {
		return ViewerMaxDim
	}
	return min(max(maxDim, parseclient.MinRenderDim), parseclient.MaxRenderDim)
}

func classifyRenderError(err error) error {
	if err == nil {
		return nil
	}
	low := strings.ToLower(err.Error())
	if strings.Contains(low, "out of range") || strings.Contains(low, "invalid page") {
		return fmt.Errorf("%w: %v", ErrPageOutOfRange, err)
	}
	return err
}

func populatePreviewMeta(d *Document) {
	d.FileExt = strings.TrimPrefix(strings.ToLower(filepath.Ext(d.OrigName)), ".")
	if d.PageCount < len(d.Pages) {
		d.PageCount = len(d.Pages)
	}
	if d.PageCount == 0 && d.State != StateFailed {
		if _, ok := safeRasterPreviewMime(d.OrigName); ok {
			d.PageCount = 1
		}
	}
	_, isImg := safeRasterPreviewMime(d.OrigName)
	d.HasPreview = d.State != StateFailed && (isPDFName(d.OrigName) || isImg)
}

func isPDFName(name string) bool {
	return strings.EqualFold(filepath.Ext(strings.TrimSpace(name)), ".pdf")
}

func safeRasterPreviewMime(name string) (string, bool) {
	switch strings.ToLower(filepath.Ext(strings.TrimSpace(name))) {
	case ".png":
		return "image/png", true
	case ".jpg", ".jpeg":
		return "image/jpeg", true
	case ".webp":
		return "image/webp", true
	default:
		return "", false
	}
}

func validRasterBytes(mime string, data []byte) bool {
	if len(data) == 0 {
		return false
	}
	switch mime {
	case "image/png":
		return bytes.HasPrefix(data, pngHeader)
	case "image/jpeg":
		return bytes.HasPrefix(data, jpegHeader)
	case "image/webp":
		return len(data) >= 12 && bytes.HasPrefix(data, riffHeader) && bytes.Equal(data[8:12], webpHeader)
	default:
		return false
	}
}

func isSafeCacheID(id string) bool {
	if id == "" || len(id) > 64 {
		return false
	}
	for _, r := range id {
		ok := (r >= 'a' && r <= 'z') || (r >= 'A' && r <= 'Z') || (r >= '0' && r <= '9') || r == '_' || r == '-'
		if !ok {
			return false
		}
	}
	return true
}
