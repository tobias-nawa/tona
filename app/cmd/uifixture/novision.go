// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package main

import (
	"io"
	"net/http"
	"strings"
)

// handleNoVisionChat refuses a prompt with an image the way tona-server does for a model without a vision tower
// (engine/server/prompt_images.cpp), so UI tests see the real error text.
func handleNoVisionChat(w http.ResponseWriter, r *http.Request) bool {
	if r.URL.Path != "/v1/chat/completions" {
		return false
	}
	raw, err := io.ReadAll(io.LimitReader(r.Body, 8<<20))
	if err != nil {
		return false
	}
	r.Body = io.NopCloser(strings.NewReader(string(raw)))
	if !strings.Contains(string(raw), `"image_url"`) {
		return false
	}
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(http.StatusBadRequest)
	_, _ = w.Write([]byte(`{"error":{"message":"this model cannot read images: it has no vision tower loaded"}}`))
	return true
}
