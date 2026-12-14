// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"bytes"
	"encoding/base64"
	"errors"
	"io"
	"strings"

	"github.com/tobias-nawa/tona/app/internal/chats"
	"github.com/tobias-nawa/tona/app/internal/engine"
	"github.com/tobias-nawa/tona/app/internal/extract"
	"github.com/tobias-nawa/tona/app/internal/sources"
)

const maxHistoryImages = 2

type validatedImage struct {
	metaIdx int
	raw     []byte
}

func appendImageAttachment(out *validatedAttachments, it rawAttachment, scope string, srcStore *sources.Store, chatID string) error {
	var (
		meta chats.Attachment
		url  string
		raw  []byte
		err  error
	)
	if strings.TrimSpace(it.DataURL) == "" && strings.TrimSpace(it.SourceID) != "" {
		meta, url, err = validateImageSource(it, srcStore, chatID)
	} else {
		meta, url, raw, err = validateImage(it)
	}
	if err != nil {
		return err
	}
	if scope != "" {
		meta.Scope = scope
	}
	out.meta = append(out.meta, meta)
	out.imageURLs = append(out.imageURLs, url)
	if len(raw) > 0 {
		out.images = append(out.images, validatedImage{metaIdx: len(out.meta) - 1, raw: raw})
	} else if meta.SourceID != "" {
		out.sourceIDs = append(out.sourceIDs, meta.SourceID)
	}
	return nil
}

func validateImageSource(it rawAttachment, srcStore *sources.Store, chatID string) (chats.Attachment, string, error) {
	if srcStore == nil {
		return chats.Attachment{}, "", errors.New("sources store is required for image source attachments")
	}
	id := strings.TrimSpace(it.SourceID)
	dataURL, src, mime, size, ok := loadImageSource(srcStore, chatID, id, it.Mime)
	if !ok {
		return chats.Attachment{}, "", errors.New("attached image was not found or is restricted to another chat")
	}
	meta := chats.Attachment{
		Name:     cleanAttachName(src.Name, "image."+strings.TrimPrefix(mime, "image/")),
		Kind:     "image",
		Mime:     mime,
		Size:     size,
		SourceID: src.ID,
	}
	if src.IsLocal() {
		meta.Scope = chats.ScopeLocal
	}
	return meta, dataURL, nil
}

func persistImageAttachments(chatID string, att *validatedAttachments, srcStore *sources.Store) {
	if srcStore == nil || len(att.images) == 0 {
		return
	}
	for _, img := range att.images {
		meta := &att.meta[img.metaIdx]
		if meta.SourceID != "" || len(img.raw) == 0 {
			continue
		}
		scope, owner := "", ""
		if meta.Scope == chats.ScopeLocal {
			scope, owner = sources.ScopeLocal, chatID
		}
		src, err := srcStore.AddScoped(meta.Name, sources.Uploaded, "Attached in chat", bytes.NewReader(img.raw), scope, owner)
		if err != nil {
			continue
		}
		meta.SourceID = src.ID
		att.sourceIDs = append(att.sourceIDs, src.ID)
	}
}

func collectHistoryImages(chatID string, msgs []chats.Message, srcStore *sources.Store, skipLast bool) map[int][]string {
	if srcStore == nil || len(msgs) == 0 {
		return nil
	}
	end := len(msgs) - 1
	if skipLast {
		end--
	}
	byTurn := map[int][]string{}
	count := 0
	for i := end; i >= 0 && count < maxHistoryImages; i-- {
		if msgs[i].Role != "user" || len(msgs[i].Attachments) == 0 {
			continue
		}
		var turnURLs []string
		for j := len(msgs[i].Attachments) - 1; j >= 0 && count < maxHistoryImages; j-- {
			a := msgs[i].Attachments[j]
			if a.Kind != "image" || a.SourceID == "" {
				continue
			}
			url, _, _, _, ok := loadImageSource(srcStore, chatID, a.SourceID, a.Mime)
			if !ok {
				continue
			}
			turnURLs = append([]string{url}, turnURLs...)
			count++
		}
		if len(turnURLs) > 0 {
			byTurn[i] = turnURLs
		}
	}
	return byTurn
}

func loadImageSource(srcStore *sources.Store, chatID, sourceID, hintMime string) (string, sources.Source, string, int, bool) {
	if srcStore == nil || sourceID == "" {
		return "", sources.Source{}, "", 0, false
	}
	f, src, err := srcStore.Media(sourceID)
	if err != nil {
		return "", sources.Source{}, "", 0, false
	}
	defer f.Close()
	if !src.VisibleTo(chatID) {
		return "", sources.Source{}, "", 0, false
	}
	raw, err := io.ReadAll(io.LimitReader(f, maxImageBytes+1))
	if err != nil || len(raw) == 0 || len(raw) > maxImageBytes {
		return "", sources.Source{}, "", 0, false
	}
	mime := strings.ToLower(strings.TrimSpace(hintMime))
	if !allowedImageMimes[mime] {
		mime = strings.ToLower(strings.TrimSpace(extract.MimeOf(src.Name)))
	}
	if !allowedImageMimes[mime] || !matchesImageMagic(mime, raw) {
		return "", sources.Source{}, "", 0, false
	}
	url := "data:" + mime + ";base64," + base64.StdEncoding.EncodeToString(raw)
	return url, src, mime, len(raw), true
}

func buildMultimodalParts(text string, imageURLs []string) []engine.ContentPart {
	parts := make([]engine.ContentPart, 0, 1+len(imageURLs))
	if strings.TrimSpace(text) != "" {
		parts = append(parts, engine.ContentPart{Type: "text", Text: text})
	}
	for _, u := range imageURLs {
		parts = append(parts, engine.ContentPart{Type: "image_url", ImageURL: &engine.ImageURL{URL: u}})
	}
	return parts
}
