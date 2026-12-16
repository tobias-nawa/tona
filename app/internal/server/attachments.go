// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"bytes"
	"encoding/base64"
	"errors"
	"fmt"
	"io"
	"path"
	"strings"
	"unicode/utf8"

	"github.com/tobias-nawa/tona/app/internal/charts"
	"github.com/tobias-nawa/tona/app/internal/chats"
	"github.com/tobias-nawa/tona/app/internal/engine"
	"github.com/tobias-nawa/tona/app/internal/extract"
	"github.com/tobias-nawa/tona/app/internal/sources"
)

const (
	maxAttachments     = 4
	maxImageBytes      = 8 << 20  // 8 MiB decoded per image (engine cap is 20 MiB)
	maxTextAttachBytes = 64 << 10 // 64 KiB per plain-text or code file
	maxInlineDocBytes  = 12 << 10 // inline full extracted text for short PDFs/documents
	maxPreviewDocBytes = 4 << 10  // preview length for longer attached documents
	maxAttachNameRunes = 120
	// maxMessageBodyEnvelope covers the prompt, history ids, and JSON framing.
	maxMessageBodyEnvelope = 1 << 20
)

// maxMessageBody covers maxAttachments images sent as base64 data URLs (4/3 of
// the decoded size), plus text attachments and the JSON envelope. The WebUI
// composer allows exactly maxAttachments images of maxImageBytes each.
var maxMessageBody = int64(base64.StdEncoding.EncodedLen(maxAttachments*maxImageBytes) +
	maxAttachments*maxTextAttachBytes + maxMessageBodyEnvelope)

type rawAttachment struct {
	Name     string `json:"name"`
	Kind     string `json:"kind"` // "image", "text", "spreadsheet", or "document"
	Mime     string `json:"mime"`
	DataURL  string `json:"data_url,omitempty"`
	Text     string `json:"text,omitempty"`
	SourceID string `json:"source_id,omitempty"`
	Scope    string `json:"scope,omitempty"`
}

type validatedAttachments struct {
	meta      []chats.Attachment
	imageURLs []string
	images    []validatedImage
	textNotes []string
	sourceIDs []string
}

var allowedImageMimes = map[string]bool{
	"image/png":  true,
	"image/jpeg": true,
	"image/gif":  true,
	"image/webp": true,
}

func validateAttachments(items []rawAttachment, srcStore *sources.Store, chatID, msgScope string) (validatedAttachments, error) {
	if len(items) > maxAttachments {
		return validatedAttachments{}, fmt.Errorf("at most %d attachments per message", maxAttachments)
	}
	var out validatedAttachments
	for _, it := range items {
		scope, err := effectiveAttachmentScope(it, msgScope)
		if err != nil {
			return validatedAttachments{}, err
		}
		switch it.Kind {
		case "image":
			if err := appendImageAttachment(&out, it, scope, srcStore, chatID); err != nil {
				return validatedAttachments{}, err
			}
		case "text":
			meta, note, err := validateTextFile(it)
			if err != nil {
				return validatedAttachments{}, err
			}
			meta.Scope = scope
			out.meta = append(out.meta, meta)
			out.textNotes = append(out.textNotes, note)
		case "spreadsheet":
			if err := appendValidatedSource(&out, it, scope, validateSpreadsheet, srcStore, chatID); err != nil {
				return validatedAttachments{}, err
			}
		case "document", "source":
			if err := appendValidatedSource(&out, it, scope, validateDocument, srcStore, chatID); err != nil {
				return validatedAttachments{}, err
			}
		default:
			return validatedAttachments{}, errors.New("unsupported attachment kind")
		}
	}
	return out, nil
}

func isInlineAttachment(it rawAttachment) bool {
	switch it.Kind {
	case "text":
		return strings.TrimSpace(it.SourceID) == ""
	case "image":
		return strings.TrimSpace(it.DataURL) != "" || strings.TrimSpace(it.SourceID) == ""
	default:
		return false
	}
}

func effectiveAttachmentScope(it rawAttachment, msgScope string) (string, error) {
	scope, err := chats.NormalizeScope(it.Scope)
	if err != nil {
		return "", errors.New("attachment scope must be shared or local")
	}
	if scope == chats.ScopeShared {
		scope = ""
	}
	// Newly uploaded inline content inherits local scope from a local turn without downgrading referenced shared sources.
	if scope == "" && msgScope == chats.ScopeLocal && isInlineAttachment(it) {
		return chats.ScopeLocal, nil
	}
	return scope, nil
}

type sourceValidator func(rawAttachment, *sources.Store, string) (chats.Attachment, string, error)

func appendValidatedSource(out *validatedAttachments, it rawAttachment, scope string, fn sourceValidator, srcStore *sources.Store, chatID string) error {
	meta, note, err := fn(it, srcStore, chatID)
	if err != nil {
		return err
	}
	if scope != "" {
		meta.Scope = scope
	}
	out.meta = append(out.meta, meta)
	out.textNotes = append(out.textNotes, note)
	if meta.SourceID != "" {
		out.sourceIDs = append(out.sourceIDs, meta.SourceID)
	}
	return nil
}

func validateDocument(it rawAttachment, srcStore *sources.Store, chatID string) (chats.Attachment, string, error) {
	if srcStore == nil {
		return chats.Attachment{}, "", errors.New("sources store is required for document attachments")
	}
	id := strings.TrimSpace(it.SourceID)
	if id == "" {
		return chats.Attachment{}, "", errors.New("document attachment requires a source_id from Sources")
	}
	src, err := srcStore.Get(id)
	if err != nil {
		return chats.Attachment{}, "", errors.New("attached document was not found in Sources")
	}
	if !src.VisibleTo(chatID) {
		return chats.Attachment{}, "", errors.New("attached document is restricted to another chat")
	}
	mime := cleanMimeFallback(it.Mime, extract.MimeOf(src.Name))
	meta := chats.Attachment{
		Name:     src.Name,
		Kind:     "document",
		Mime:     mime,
		Size:     int(src.Size),
		SourceID: src.ID,
	}
	if src.IsLocal() {
		meta.Scope = chats.ScopeLocal
	}
	return meta, formatDocumentNote(src, srcStore), nil
}

func formatDocumentNote(src sources.Source, srcStore *sources.Store) string {
	if extract.IsArchive(src.Name) {
		return fmt.Sprintf(
			"Attached archive `%s` (source_id: `%s`, stored read-only without extraction). "+
				"Do not extract it; tell the user it is filed in their library and ask for brief details about its contents.",
			src.Name, src.ID,
		)
	}
	if !src.HasText {
		if cat := extract.CategoryOf(src.Name); cat == extract.CategoryPDF || cat == extract.CategoryOffice {
			// The store keeps no extraction error, so the model gets both causes and must not guess the content.
			return fmt.Sprintf(
				"Attached document `%s` (source_id: `%s`, stored in Sources). Reading it failed or it has no text; "+
					"tell the user the document could not be read and do not guess its content.",
				src.Name, src.ID,
			)
		}
		return fmt.Sprintf(
			"Attached file `%s` (source_id: `%s`, stored in Sources; no extracted text is available for this file).",
			src.Name, src.ID,
		)
	}
	text, err := srcStore.Text(src.ID)
	if err != nil || strings.TrimSpace(text) == "" {
		return fmt.Sprintf(
			"Attached document `%s` (source_id: `%s`, stored in Sources; call read_source with id=%q to inspect it).",
			src.Name, src.ID, src.ID,
		)
	}
	if len(text) <= maxInlineDocBytes {
		return fmt.Sprintf(
			"Attached document `%s` (source_id: `%s`, stored in Sources):\n%s",
			src.Name, src.ID, strings.TrimRight(text, "\n"),
		)
	}
	preview := clipUTF8Bytes(text, maxPreviewDocBytes)
	return fmt.Sprintf(
		"Attached document `%s` (source_id: `%s`, stored in Sources, %d bytes of extracted text; preview below, call read_source with id=%q for full text):\n%s\n[...]",
		src.Name, src.ID, len(text), src.ID, strings.TrimRight(preview, "\n"),
	)
}

func clipUTF8Bytes(s string, limit int) string {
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

func cleanMimeFallback(raw, fallback string) string {
	s := strings.ToLower(strings.TrimSpace(raw))
	if s == "" || len(s) > 80 || strings.ContainsAny(s, " \t\r\n;") {
		if fallback != "" {
			return fallback
		}
		return "application/octet-stream"
	}
	return s
}

func validateSpreadsheet(it rawAttachment, srcStore *sources.Store, chatID string) (chats.Attachment, string, error) {
	if srcStore == nil {
		return chats.Attachment{}, "", errors.New("sources store is required for spreadsheet attachments")
	}
	id := strings.TrimSpace(it.SourceID)
	if id == "" {
		return chats.Attachment{}, "", errors.New("spreadsheet attachment requires a source_id from Sources")
	}
	f, src, err := srcStore.Original(id)
	if err != nil {
		return chats.Attachment{}, "", errors.New("attached spreadsheet was not found in Sources")
	}
	defer f.Close()
	if !src.VisibleTo(chatID) {
		return chats.Attachment{}, "", errors.New("attached spreadsheet is restricted to another chat")
	}
	if !charts.IsSpreadsheet(src.Name) {
		return chats.Attachment{}, "", errors.New("attached source is not a spreadsheet (.xlsx, .csv, or .tsv)")
	}
	data, err := io.ReadAll(io.LimitReader(f, sources.MaxFileBytes+1))
	if err != nil {
		return chats.Attachment{}, "", errors.New("could not read attached spreadsheet")
	}
	wb, err := charts.ParseWorkbook(src.Name, data)
	if err != nil {
		return chats.Attachment{}, "", fmt.Errorf("could not parse spreadsheet %s: %w", src.Name, err)
	}
	note := fmt.Sprintf(
		"Attached spreadsheet `%s` (source_id: `%s`, stored in Sources):\n%s\n"+
			"Use create_chart or update_chart with source=%q; tona-app computes all values exactly.",
		src.Name, src.ID, wb.Summary(3), src.ID,
	)
	meta := chats.Attachment{
		Name:     src.Name,
		Kind:     "spreadsheet",
		Mime:     cleanMime(it.Mime),
		Size:     int(src.Size),
		SourceID: src.ID,
	}
	if src.IsLocal() {
		meta.Scope = chats.ScopeLocal
	}
	return meta, note, nil
}

func validateImage(it rawAttachment) (chats.Attachment, string, []byte, error) {
	mime := strings.ToLower(strings.TrimSpace(it.Mime))
	if !allowedImageMimes[mime] {
		return chats.Attachment{}, "", nil, errors.New("only PNG, JPEG, GIF, and WebP images are supported")
	}
	prefix := "data:" + mime + ";base64,"
	if !strings.HasPrefix(it.DataURL, prefix) {
		return chats.Attachment{}, "", nil, errors.New("image must be a base64 data URI matching its MIME type")
	}
	b64 := strings.TrimSpace(it.DataURL[len(prefix):])
	if len(b64) == 0 || (len(b64)/4)*3 > maxImageBytes+3 {
		return chats.Attachment{}, "", nil, errors.New("image is empty or exceeds the 8 MB limit")
	}
	raw, err := base64.StdEncoding.DecodeString(b64)
	if err != nil || len(raw) == 0 || len(raw) > maxImageBytes {
		return chats.Attachment{}, "", nil, errors.New("invalid base64 image data")
	}
	if !matchesImageMagic(mime, raw) {
		return chats.Attachment{}, "", nil, errors.New("image bytes do not match declared file type")
	}
	name := cleanAttachName(it.Name, "image."+strings.TrimPrefix(mime, "image/"))
	return chats.Attachment{Name: name, Kind: "image", Mime: mime, Size: len(raw)}, prefix + b64, raw, nil
}

func matchesImageMagic(mime string, raw []byte) bool {
	switch mime {
	case "image/png":
		return len(raw) >= 8 && bytes.Equal(raw[:8], []byte{0x89, 'P', 'N', 'G', '\r', '\n', 0x1a, '\n'})
	case "image/jpeg":
		return len(raw) >= 3 && raw[0] == 0xff && raw[1] == 0xd8 && raw[2] == 0xff
	case "image/gif":
		return len(raw) >= 6 && (bytes.HasPrefix(raw, []byte("GIF87a")) || bytes.HasPrefix(raw, []byte("GIF89a")))
	case "image/webp":
		return len(raw) >= 12 && bytes.Equal(raw[:4], []byte("RIFF")) && bytes.Equal(raw[8:12], []byte("WEBP"))
	default:
		return false
	}
}

func validateTextFile(it rawAttachment) (chats.Attachment, string, error) {
	if len(it.Text) == 0 || len(it.Text) > maxTextAttachBytes {
		return chats.Attachment{}, "", errors.New("text file is empty or exceeds the 64 KB limit")
	}
	if !utf8.ValidString(it.Text) || strings.IndexByte(it.Text, 0) >= 0 {
		return chats.Attachment{}, "", errors.New("attached file must be valid UTF-8 text")
	}
	name := cleanAttachName(it.Name, "file.txt")
	mime := cleanMime(it.Mime)
	block := fmt.Sprintf("Attached file `%s`:\n```\n%s\n```", name, strings.TrimRight(it.Text, "\n"))
	return chats.Attachment{Name: name, Kind: "text", Mime: mime, Size: len(it.Text)}, block, nil
}

func cleanAttachName(raw, fallback string) string {
	s := strings.ReplaceAll(raw, "\\", "/")
	s = path.Base(strings.TrimSpace(s))
	s = strings.Map(func(r rune) rune {
		if r < ' ' || r == 0x7f || r == '/' || r == '\\' || r == '`' {
			return -1
		}
		return r
	}, s)
	if r := []rune(s); len(r) > maxAttachNameRunes {
		s = string(r[:maxAttachNameRunes])
	}
	if s == "" || s == "." || s == ".." {
		return fallback
	}
	return s
}

func cleanMime(raw string) string {
	s := strings.ToLower(strings.TrimSpace(raw))
	if s == "" || len(s) > 80 || strings.ContainsAny(s, " \t\r\n;") {
		return "text/plain"
	}
	return s
}

func composeEngineHistory(c chats.Chat, att validatedAttachments, srcStore *sources.Store) []engine.Message {
	msgs := historyWithAttachments(c, srcStore, len(att.textNotes) > 0, len(att.imageURLs) > 0)
	if len(msgs) == 0 || (len(att.imageURLs) == 0 && len(att.textNotes) == 0) {
		return msgs
	}
	last := &msgs[len(msgs)-1]
	fullText := last.Content
	if len(att.textNotes) > 0 {
		joined := strings.Join(att.textNotes, "\n\n")
		if strings.TrimSpace(fullText) != "" {
			fullText = fullText + "\n\n" + joined
		} else {
			fullText = joined
		}
	}
	if len(att.imageURLs) == 0 {
		last.Content = fullText
		return msgs
	}
	last.Parts = buildMultimodalParts(fullText, att.imageURLs)
	return msgs
}

// historyWithAttachments builds the prompt window, re-attaches up to maxHistoryImages recent chat images on their
// turns, and re-emits compact source_id references for earlier documents and spreadsheets.
func historyWithAttachments(c chats.Chat, srcStore *sources.Store, hasCurrentNotes, hasCurrentImages bool) []engine.Message {
	win := chats.ActiveWindow(c)
	out := make([]engine.Message, 0, len(win.Messages)+1)
	if win.Summary != "" {
		out = append(out, engine.Message{
			Role:    "system",
			Content: "Summary of earlier conversation:\n" + win.Summary,
		})
	}
	histImages := collectHistoryImages(c.ID, win.Messages, srcStore, hasCurrentImages)
	lastIdx := len(win.Messages) - 1
	for i, m := range win.Messages {
		content := m.Content
		if m.Role == "user" && len(m.Attachments) > 0 && !(i == lastIdx && hasCurrentNotes) {
			if refs := formatHistoryAttachmentRefs(c.ID, m.Attachments, srcStore); refs != "" {
				if strings.TrimSpace(content) != "" {
					content += "\n\n" + refs
				} else {
					content = refs
				}
			}
		}
		imgs := histImages[i]
		if content == "" && len(imgs) == 0 {
			continue
		}
		msg := engine.Message{Role: m.Role, Content: content}
		if len(imgs) > 0 {
			msg.Parts = buildMultimodalParts(content, imgs)
		}
		out = append(out, msg)
	}
	return out
}

func formatHistoryAttachmentRefs(chatID string, atts []chats.Attachment, srcStore *sources.Store) string {
	var lines []string
	for _, a := range atts {
		if a.SourceID == "" || a.Kind == "image" {
			continue
		}
		if srcStore != nil {
			src, err := srcStore.Get(a.SourceID)
			if err != nil || !src.VisibleTo(chatID) {
				continue
			}
		}
		if a.Kind == "spreadsheet" {
			lines = append(lines, fmt.Sprintf("[Attached spreadsheet: %s (source_id: %s) - call inspect_spreadsheet or create_chart]", a.Name, a.SourceID))
		} else {
			lines = append(lines, fmt.Sprintf("[Attached file: %s (source_id: %s) - call read_source to read it]", a.Name, a.SourceID))
		}
	}
	return strings.Join(lines, "\n")
}
