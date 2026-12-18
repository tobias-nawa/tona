// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package documents

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"path/filepath"
	"strings"
	"time"

	"github.com/tobias-nawa/tona/app/internal/engine"
	"github.com/tobias-nawa/tona/app/internal/extract"
	"github.com/tobias-nawa/tona/app/internal/parseclient"
)

// AudioTranscriber converts uploaded audio bytes into searchable text using the local transcription engine.
type AudioTranscriber interface {
	TranscribeAudio(ctx context.Context, filename, mime string, data []byte) (string, error)
}

// languageTranscriber is implemented by transcribers that also report the language the engine detected.
type languageTranscriber interface {
	TranscribeAudioLanguage(ctx context.Context, filename, mime string, data []byte) (text, language string, err error)
}

// ModelTranscriber calls tona-server's OpenAI-compatible POST /v1/audio/transcriptions endpoint.
type ModelTranscriber struct {
	Client *engine.Client
}

// TranscribeAudio submits audio bytes to /v1/audio/transcriptions and formats the transcript cleanly.
func (m *ModelTranscriber) TranscribeAudio(ctx context.Context, filename, mime string, data []byte) (string, error) {
	text, _, err := m.TranscribeAudioLanguage(ctx, filename, mime, data)
	return text, err
}

// TranscribeAudioLanguage is TranscribeAudio plus the language code from the transcription result (empty if the
// speech model reports none).
func (m *ModelTranscriber) TranscribeAudioLanguage(ctx context.Context, filename, mime string, data []byte) (string, string, error) {
	if m == nil || m.Client == nil {
		return "", "", engine.ErrAudioUnavailable
	}
	res, err := m.Client.Transcribe(ctx, engine.TranscribeRequest{
		Filename:       filename,
		ContentType:    mime,
		Body:           bytes.NewReader(data),
		ResponseFormat: "verbose_json",
	})
	if err != nil {
		return "", "", err
	}
	lang := ""
	if res != nil {
		lang = strings.TrimSpace(res.Language)
	}
	return formatAudioTranscript(filename, res), lang, nil
}

func formatAudioTranscript(filename string, res *engine.Transcript) string {
	if res == nil {
		return ""
	}
	title := strings.TrimSuffix(filepath.Base(filename), filepath.Ext(filename))
	var sb strings.Builder
	if title != "" {
		fmt.Fprintf(&sb, "# Transcript: %s\n", title)
	}
	// An empty "Language:" label would render as a blank row in the preview.
	var info []string
	if res.Language != "" {
		info = append(info, "Language: "+res.Language)
	}
	if res.Duration > 0 {
		info = append(info, fmt.Sprintf("Duration: %.1fs", res.Duration))
	}
	if len(info) > 0 {
		sb.WriteString(strings.Join(info, " | ") + "\n")
	}
	sb.WriteByte('\n')
	if len(res.Segments) > 0 {
		for _, seg := range res.Segments {
			txt := strings.TrimSpace(seg.Text)
			if txt == "" {
				continue
			}
			ts := formatSecStamp(seg.Start)
			if seg.Speaker != "" {
				fmt.Fprintf(&sb, "- %s (%s): %s\n", seg.Speaker, ts, txt)
			} else {
				fmt.Fprintf(&sb, "- (%s) %s\n", ts, txt)
			}
		}
		return strings.TrimSpace(sb.String())
	}
	sb.WriteString(strings.TrimSpace(res.Text))
	return strings.TrimSpace(sb.String())
}

func formatSecStamp(sec float64) string {
	total := max(0, int(sec))
	h := total / 3600
	m := (total % 3600) / 60
	s := total % 60
	if h > 0 {
		return fmt.Sprintf("%d:%02d:%02d", h, m, s)
	}
	return fmt.Sprintf("%d:%02d", m, s)
}

func (s *Store) extractDocPages(ctx context.Context, origName string, data []byte, parser Parser) ([]parseclient.Page, int, *extract.StructuredMeta, error) {
	if extract.IsEncryptedOffice(data) {
		return nil, 0, nil, errors.New("Password-protected file")
	}
	if extract.IsAudio(origName) {
		pages, meta, err := s.transcribeAudioPages(ctx, origName, data)
		return pages, len(pages), meta, err
	}
	if parser != nil {
		if kind, ok := parseclient.KindOf(origName); ok {
			res, err := parser.Parse(ctx, kind, data)
			if err == nil {
				pages := pagesFromParseResult(res)
				return pages, max(res.PageCount, len(pages)), nil, nil
			}
			if !errors.Is(err, parseclient.ErrNoSandbox) {
				return nil, 0, nil, normalizeParserError(err)
			}
			if kind == parseclient.PDF || kind == parseclient.XLSX {
				return nil, 0, nil, err
			}
		}
	}
	cat := extract.CategoryOfBytes(origName, data)
	if cat == extract.CategoryOffice || cat == extract.CategoryStructured || cat == extract.CategoryImage || cat == extract.CategoryArchive {
		res, err := extract.Extract(ctx, origName, data)
		if err != nil {
			if errors.Is(err, extract.ErrPasswordProtected) {
				return nil, 0, nil, errors.New("Password-protected file")
			}
			return nil, 0, nil, err
		}
		pages := pagesFromExtract(res)
		return pages, len(pages), res.Meta, nil
	}
	pages, err := extractPages(ctx, origName, data, parser)
	return pages, len(pages), nil, err
}

func pagesFromParseResult(res *parseclient.Result) []parseclient.Page {
	if res == nil {
		return nil
	}
	if len(res.Pages) > 0 {
		return res.Pages
	}
	return parseclient.PagesFromPlainText(res.Markdown())
}

func normalizeParserError(err error) error {
	if errors.Is(err, extract.ErrPasswordProtected) || strings.Contains(strings.ToLower(err.Error()), "password-protected") {
		return errors.New("Password-protected file")
	}
	return err
}

func (s *Store) transcribeAudioPages(ctx context.Context, origName string, data []byte) ([]parseclient.Page, *extract.StructuredMeta, error) {
	if s.Transcriber == nil {
		return nil, nil, errors.New("Audio transcription engine is offline or unavailable. Start Tona with a speech model and click Try again.")
	}
	var txt, lang string
	var err error
	if lt, ok := s.Transcriber.(languageTranscriber); ok {
		txt, lang, err = lt.TranscribeAudioLanguage(ctx, origName, extract.MimeOf(origName), data)
	} else {
		txt, err = s.Transcriber.TranscribeAudio(ctx, origName, extract.MimeOf(origName), data)
	}
	if err != nil {
		if errors.Is(err, engine.ErrNotRunning) || errors.Is(err, engine.ErrAudioUnavailable) {
			return nil, nil, errors.New("Audio transcription engine is offline or unavailable. Start Tona with a speech model and click Try again.")
		}
		return nil, nil, fmt.Errorf("audio transcription failed: %w", err)
	}
	if strings.TrimSpace(txt) == "" {
		return nil, nil, errors.New("audio transcription returned empty text")
	}
	meta := &extract.StructuredMeta{
		Title: firstTitle(origName, txt),
		Tags:  []string{"audio", "transcript"},
	}
	if lang != "" {
		meta.Structured = map[string]any{"language": lang}
	}
	return parseclient.PagesFromPlainText(txt), meta, nil
}

func pagesFromExtract(res *extract.Result) []parseclient.Page {
	out := make([]parseclient.Page, 0, len(res.Pages))
	for _, ep := range res.Pages {
		if ep.NeedsOCR {
			out = append(out, parseclient.Page{
				N:           ep.N,
				Text:        ep.Text,
				Width:       595,
				Height:      842,
				NeedsOCR:    true,
				ImageMime:   ep.ImageMime,
				ImageBase64: ep.ImageBase64,
				OCRContext:  ep.OCRContext,
			})
			continue
		}
		plain := parseclient.PagesFromPlainText(ep.Text)
		if len(plain) == 0 {
			out = append(out, parseclient.Page{N: ep.N, Text: ep.Text, Width: 595, Height: 842})
			continue
		}
		p := plain[0]
		p.N = ep.N
		out = append(out, p)
	}
	return out
}

func applyStructuredMeta(d *Document, raw map[string]string, meta *extract.StructuredMeta) {
	if meta == nil {
		return
	}
	if meta.DocType != "" {
		d.DocType = meta.DocType
	}
	if meta.Title != "" {
		d.Title = meta.Title
	}
	if meta.Sender != "" {
		d.Sender = meta.Sender
		raw["sender"] = meta.Sender
	}
	if meta.InvoiceID != "" {
		raw["invoice_number"] = meta.InvoiceID
	}
	if meta.DocDate != "" {
		d.DocDate = meta.DocDate
		raw["date"] = meta.DocDate
	}
	if meta.DueDate != "" {
		d.Deadline = meta.DueDate
		raw["due_date"] = meta.DueDate
		raw["deadline"] = meta.DueDate
	}
	if meta.Amount != "" {
		d.Amount = meta.Amount
		raw["amount"] = meta.Amount
	}
	if meta.Currency != "" {
		d.Currency = meta.Currency
		raw["currency"] = meta.Currency
	}
	if len(meta.Tags) > 0 {
		d.Tags = cleanList(append(d.Tags, meta.Tags...))
	}
	if len(meta.Structured) > 0 {
		if b, err := json.Marshal(meta.Structured); err == nil {
			d.StructuredJSON = MergeStructuredJSON(d.StructuredJSON, b)
		}
	}
}

func parseTabularODS(data []byte) ([][]string, error) {
	sheets, err := extract.ExtractODSSheets(data)
	if err != nil {
		return nil, err
	}
	for _, sh := range sheets {
		if bounded := boundTabularRows(sh.Rows); len(bounded) > 0 {
			return bounded, nil
		}
	}
	return nil, errors.New("ods contains no data rows")
}

func applyPatch(d *Document, p FieldPatch) error {
	if p.Title != nil {
		d.Title = strings.TrimSpace(*p.Title)
	}
	if p.Sender != nil {
		d.Sender = strings.TrimSpace(*p.Sender)
	}
	if p.DocType != nil && strings.TrimSpace(*p.DocType) != "" {
		d.DocType = strings.TrimSpace(*p.DocType)
	}
	if p.Folder != nil {
		clean, err := SanitizeFolderPath(*p.Folder)
		if err != nil {
			return err
		}
		d.Folder = clean
	}
	if p.Summary != nil {
		d.Summary = trimSummary(*p.Summary)
	}
	if p.Amount != nil {
		d.Amount = strings.TrimSpace(*p.Amount)
	}
	if p.Currency != nil {
		d.Currency = strings.TrimSpace(*p.Currency)
	}
	if err := applyDatePatch(d, p); err != nil {
		return err
	}
	if p.HasTags {
		d.Tags = cleanList(p.Tags)
	}
	if p.HasUncert {
		d.Uncertain = cleanList(p.Uncertain)
	}
	return nil
}

// ErrBadDate means a doc_date or deadline edit was not empty and not an ISO date.
var ErrBadDate = errors.New("dates must use YYYY-MM-DD")

// cleanISODate accepts an empty value (clears the field) or a real calendar date. Anything else
// would silently drop the deadline reminder and the document from todos and the ICS export.
func cleanISODate(raw string) (string, error) {
	s := strings.TrimSpace(raw)
	if s == "" {
		return "", nil
	}
	if _, err := time.Parse("2006-01-02", s); err != nil {
		return "", ErrBadDate
	}
	return s, nil
}

func applyDatePatch(d *Document, p FieldPatch) error {
	if p.DocDate != nil {
		date, err := cleanISODate(*p.DocDate)
		if err != nil {
			return err
		}
		d.DocDate = date
	}
	if p.Deadline != nil {
		date, err := cleanISODate(*p.Deadline)
		if err != nil {
			return err
		}
		d.Deadline = date
	}
	return nil
}
