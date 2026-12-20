// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package engine

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
)

// maxOCRResponseBytes caps the answer of POST /v1/ocr; one page of blocks is far below it.
const maxOCRResponseBytes = 16 << 20

// OCRBlock is one layout block of a page as POST /v1/ocr returns it (data/contracts/schemas/ocr.schema.json). The blocks
// come in reading order; BBox is [x0, y0, x1, y1] normalized to 0..1 of the page.
type OCRBlock struct {
	Type      string     `json:"type"`
	BBox      [4]float64 `json:"bbox"`
	Angle     int        `json:"angle"`
	Content   string     `json:"content"`
	MergePrev bool       `json:"merge_prev"`
}

// OCRResult is one page read by the document reader of tona-server.
type OCRResult struct {
	Model    string     `json:"model"`
	Page     int        `json:"page"`
	Width    int        `json:"width"`
	Height   int        `json:"height"`
	Markdown string     `json:"markdown"`
	Blocks   []OCRBlock `json:"blocks"`
}

// OCR reads one page image (a data URI of a PNG or JPEG) through POST /v1/ocr. page is the 1-based page number the
// server echoes back; language is an optional hint such as "de".
func (c *Client) OCR(ctx context.Context, dataURI string, page int, language string) (*OCRResult, error) {
	req := map[string]any{"image": dataURI, "page": max(page, 1)}
	if language != "" {
		req["language"] = language
	}
	body, err := json.Marshal(req)
	if err != nil {
		return nil, err
	}
	resp, err := c.do(ctx, http.MethodPost, "/v1/ocr", body)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	raw, err := io.ReadAll(io.LimitReader(resp.Body, maxOCRResponseBytes+1))
	if err != nil {
		return nil, err
	}
	if len(raw) > maxOCRResponseBytes {
		return nil, errors.New("the reading of the page is larger than 16 MiB")
	}
	var out OCRResult
	if err := json.Unmarshal(raw, &out); err != nil {
		return nil, fmt.Errorf("decode the reading of the page: %w", err)
	}
	return &out, nil
}
