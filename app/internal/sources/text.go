// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package sources

import (
	"bytes"
	"context"
	"errors"
	"path/filepath"
	"strings"
	"unicode/utf8"

	"github.com/tobias-nawa/tona/app/internal/charts"
	"github.com/tobias-nawa/tona/app/internal/extract"
	"github.com/tobias-nawa/tona/app/internal/parseclient"
)

// TranscribeFunc transcribes an uploaded audio source into searchable text.
type TranscribeFunc func(ctx context.Context, filename, mime string, data []byte) (string, error)

// Parser abstracts tona-parse so Sources reads Office, ODF, EPUB, RTF, PDF, and spreadsheets in the sandbox.
type Parser interface {
	Parse(ctx context.Context, kind parseclient.Kind, data []byte) (*parseclient.Result, error)
}

// extractSourceText extracts a Markdown text version and page count for PDFs, spreadsheets, Office/ODF/RTF/EPUB/EML
// documents, structured data/HTML/XML/code, SVG text, and audio transcripts (when configured).
// Password-protected archives and ZIP bombs return an error so the caller reports a clear message.
func extractSourceText(ctx context.Context, name string, data []byte, transcribe TranscribeFunc, parser Parser) (string, int, bool, error) {
	if txt, ok := plainMarkdownSource(name, data); ok {
		return txt, 0, true, nil
	}
	if extract.IsEncryptedOffice(data) {
		return "", 0, false, extract.ErrPasswordProtected
	}
	if parser != nil {
		if kind, ok := parseclient.KindOf(name); ok {
			if txt, pages, hasText, handled, err := parseSourceWithSandbox(ctx, kind, data, parser); handled {
				return txt, pages, hasText, err
			}
		}
	}
	if charts.IsSpreadsheet(name) {
		txt, ok, err := extractSpreadsheetSource(name, data)
		return txt, 0, ok, err
	}
	if extract.IsAudio(name) {
		txt, ok, err := extractAudioSource(ctx, name, data, transcribe)
		return txt, 0, ok, err
	}
	txt, ok, err := extractUniversalSource(ctx, name, data)
	return txt, 0, ok, err
}

func parseSourceWithSandbox(ctx context.Context, kind parseclient.Kind, data []byte, parser Parser) (string, int, bool, bool, error) {
	res, err := parser.Parse(ctx, kind, data)
	if err != nil {
		if errors.Is(err, parseclient.ErrNoSandbox) {
			return "", 0, false, false, nil
		}
		if hard := mapSandboxSourceError(err); hard != nil {
			return "", 0, false, true, hard
		}
		return "", 0, false, true, nil
	}
	if res == nil {
		return "", 0, false, true, nil
	}
	pages := len(res.Pages)
	if md := strings.TrimSpace(res.Markdown()); md != "" {
		return clipUTF8(md, maxTextBytes), pages, true, true, nil
	}
	return "", pages, false, true, nil
}

func mapSandboxSourceError(err error) error {
	if isHardExtractError(err) {
		return err
	}
	low := strings.ToLower(err.Error())
	if strings.Contains(low, "password-protected") {
		return extract.ErrPasswordProtected
	}
	if strings.Contains(low, "inflates too much") {
		return extract.ErrZipBomb
	}
	return nil
}

func plainMarkdownSource(name string, data []byte) (string, bool) {
	switch strings.ToLower(filepath.Ext(name)) {
	case ".md", ".markdown", ".txt":
		if !extract.HasUTF16BOM(data) && bytes.IndexByte(data, 0) >= 0 {
			return "", false
		}
		return clipUTF8(extract.DecodeTextBytes(data), maxTextBytes), true
	default:
		return "", false
	}
}

func extractSpreadsheetSource(name string, data []byte) (string, bool, error) {
	wb, err := charts.ParseWorkbook(name, data)
	if err != nil {
		if isHardExtractError(err) {
			return "", false, err
		}
		return "", false, nil
	}
	if md := wb.Markdown(500); md != "" {
		return clipUTF8(md, maxTextBytes), true, nil
	}
	return "", false, nil
}

func extractAudioSource(ctx context.Context, name string, data []byte, transcribe TranscribeFunc) (string, bool, error) {
	if transcribe == nil {
		return "", false, nil
	}
	txt, err := transcribe(ctx, name, extract.MimeOf(name), data)
	if err != nil || strings.TrimSpace(txt) == "" {
		return "", false, nil
	}
	return clipUTF8(strings.TrimSpace(txt), maxTextBytes), true, nil
}

func extractUniversalSource(ctx context.Context, name string, data []byte) (string, bool, error) {
	cat := extract.CategoryOfBytes(name, data)
	if cat == extract.CategoryArchive {
		// Archives are stored untouched as read-only attachments and never extracted.
		return "", false, nil
	}
	if cat != extract.CategoryOffice && cat != extract.CategoryStructured && !strings.EqualFold(filepath.Ext(name), ".svg") {
		return "", false, nil
	}
	res, err := extract.Extract(ctx, name, data)
	if err != nil {
		if isHardExtractError(err) {
			return "", false, err
		}
		return "", false, nil
	}
	if md := res.Markdown(); md != "" {
		return clipUTF8(md, maxTextBytes), true, nil
	}
	return "", false, nil
}

func isHardExtractError(err error) bool {
	return errors.Is(err, extract.ErrPasswordProtected) || errors.Is(err, extract.ErrZipBomb)
}

func clipUTF8(s string, limit int) string {
	if !utf8.ValidString(s) {
		s = strings.ToValidUTF8(s, "\uFFFD")
	}
	if limit <= 0 {
		return ""
	}
	if len(s) <= limit {
		return s
	}
	cut := limit
	for cut > 0 && !utf8.RuneStart(s[cut]) {
		cut--
	}
	return s[:cut]
}

var mediaTypes = map[string][2]string{
	".png": {"image", "image/png"}, ".jpg": {"image", "image/jpeg"}, ".jpeg": {"image", "image/jpeg"},
	".gif": {"image", "image/gif"}, ".webp": {"image", "image/webp"},
	".mp3": {"audio", "audio/mpeg"}, ".wav": {"audio", "audio/wav"}, ".ogg": {"audio", "audio/ogg"},
	".oga": {"audio", "audio/ogg"}, ".opus": {"audio", "audio/ogg"}, ".m4a": {"audio", "audio/mp4"},
	".aac": {"audio", "audio/aac"}, ".flac": {"audio", "audio/flac"}, ".webm": {"audio", "audio/webm"},
}

// MediaType says whether a file name is an image or audio the page may show or play, and its content type. The list
// is short on purpose: no SVG (it can carry script), nothing else.
func MediaType(name string) (kind, mime string) {
	m := mediaTypes[strings.ToLower(filepath.Ext(name))]
	return m[0], m[1]
}
