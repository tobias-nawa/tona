// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package httpx

import (
	"encoding/json"
	"fmt"
	"io"
	"net/http"
)

// SSEContentType is the Content-Type header value for UTF-8 server-sent event streams.
const SSEContentType = "text/event-stream; charset=utf-8"

// SetSSEHeaders sets the response Content-Type for an SSE stream.
func SetSSEHeaders(w http.ResponseWriter) {
	w.Header().Set("Content-Type", SSEContentType)
}

// SSE writes JSON-encoded server-sent events and flushes each one.
// Once a write or flush fails (for example, when the client disconnects), later events are dropped.
type SSE struct {
	w  io.Writer
	rc *http.ResponseController
	ok bool
}

// NewSSE creates an SSE event writer backed by w.
func NewSSE(w http.ResponseWriter) *SSE {
	return &SSE{
		w:  w,
		rc: http.NewResponseController(w),
		ok: true,
	}
}

// OK reports whether the stream is still healthy and accepting events.
func (e *SSE) OK() bool { return e.ok }

// Send marshals v as one JSON line, writes an SSE frame, and flushes the response.
func (e *SSE) Send(event string, v any) bool {
	if !e.ok {
		return false
	}
	data, err := json.Marshal(v) // JSON escapes every newline so the payload stays on one data line
	if err == nil {
		_, err = fmt.Fprintf(e.w, "event: %s\ndata: %s\n\n", event, data)
	}
	if err == nil {
		err = e.rc.Flush()
	}
	e.ok = err == nil
	return e.ok
}
