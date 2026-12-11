// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

// Package httpx provides pure HTTP helpers for JSON encoding/decoding, error envelopes,
// body size limits, per-request deadlines, SSE streaming, security headers, and origin parsing.
package httpx

import (
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"strings"
	"time"
)

// DefaultReadDeadline bounds reading a JSON request body so stalled clients cannot pin workers.
const DefaultReadDeadline = 30 * time.Second

// WithReadDeadline sets a per-request read deadline on w and returns a cleanup function that clears it.
// Unsupported writers (such as httptest.ResponseRecorder) are handled safely as a no-op.
func WithReadDeadline(w http.ResponseWriter, d time.Duration) func() {
	if d <= 0 {
		return func() {}
	}
	rc := http.NewResponseController(w)
	_ = rc.SetReadDeadline(time.Now().Add(d))
	return func() {
		_ = rc.SetReadDeadline(time.Time{})
	}
}

// WithWriteDeadline sets a per-request write deadline on w and returns a cleanup function that clears it.
func WithWriteDeadline(w http.ResponseWriter, d time.Duration) func() {
	if d <= 0 {
		return func() {}
	}
	rc := http.NewResponseController(w)
	_ = rc.SetWriteDeadline(time.Now().Add(d))
	return func() {
		_ = rc.SetWriteDeadline(time.Time{})
	}
}

// ClearWriteDeadline disables any write deadline on w for long-running streaming responses.
func ClearWriteDeadline(w http.ResponseWriter) {
	rc := http.NewResponseController(w)
	_ = rc.SetWriteDeadline(time.Time{})
}

// IsBodyTooLarge reports whether err is an http.MaxBytesError from http.MaxBytesReader.
func IsBodyTooLarge(err error) bool {
	var tooBig *http.MaxBytesError
	return errors.As(err, &tooBig)
}

// ReadJSON decodes a single application/json request body of at most limit bytes into v,
// rejecting unknown fields and trailing tokens. On failure it writes a standard error envelope
// and returns false.
func ReadJSON(w http.ResponseWriter, r *http.Request, v any, limit int64) bool {
	ct := r.Header.Get("Content-Type")
	if ct != "application/json" && !strings.HasPrefix(ct, "application/json;") {
		WriteError(w, http.StatusUnsupportedMediaType, "bad_request", "Send JSON.")
		return false
	}
	// Set the read deadline per request rather than server-wide so streaming handlers remain unbounded.
	defer WithReadDeadline(w, DefaultReadDeadline)()
	dec := json.NewDecoder(http.MaxBytesReader(w, r.Body, limit))
	dec.DisallowUnknownFields()
	if err := dec.Decode(v); err != nil {
		if IsBodyTooLarge(err) {
			WriteError(w, http.StatusRequestEntityTooLarge, "too_large", "The message is too long.")
		} else {
			WriteError(w, http.StatusBadRequest, "bad_request", "The request is not valid JSON.")
		}
		return false
	}
	if _, err := dec.Token(); !errors.Is(err, io.EOF) {
		WriteError(w, http.StatusBadRequest, "bad_request", "The request carries more than one JSON value.")
		return false
	}
	return true
}

// ReadOptionalJSON decodes an optional single JSON request body of at most limit bytes into v,
// allowing an empty body (EOF) while enforcing a per-request read deadline, unknown-field rejection,
// and single-value validation. On failure it writes a standard error envelope and returns false.
func ReadOptionalJSON(w http.ResponseWriter, r *http.Request, v any, limit int64) bool {
	if r.Body == nil {
		return true
	}
	defer WithReadDeadline(w, DefaultReadDeadline)()
	dec := json.NewDecoder(http.MaxBytesReader(w, r.Body, limit))
	dec.DisallowUnknownFields()
	if err := dec.Decode(v); err != nil {
		if errors.Is(err, io.EOF) {
			return true
		}
		if IsBodyTooLarge(err) {
			WriteError(w, http.StatusRequestEntityTooLarge, "too_large", "The message is too long.")
		} else {
			WriteError(w, http.StatusBadRequest, "bad_request", "Invalid JSON body.")
		}
		return false
	}
	if _, err := dec.Token(); !errors.Is(err, io.EOF) {
		WriteError(w, http.StatusBadRequest, "bad_request", "The request carries more than one JSON value.")
		return false
	}
	return true
}

// WriteJSON encodes v as UTF-8 JSON with the given HTTP status code.
func WriteJSON(w http.ResponseWriter, status int, v any) {
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(v)
}

// WriteError writes the standard JSON error envelope: a machine code and a user-facing message.
func WriteError(w http.ResponseWriter, status int, code, message string) {
	WriteJSON(w, status, map[string]string{"error": code, "message": message})
}
