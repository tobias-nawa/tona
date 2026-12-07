// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package engine

import (
	"io"
	"strings"
	"testing"
)

// FuzzStream feeds arbitrary engine output to the SSE reader: it must end with a delta, io.EOF or an error, never
// panic or loop. `go test` runs the seeds; `scripts/go.sh -C app test -fuzz FuzzStream ./internal/engine` searches.
func FuzzStream(f *testing.F) {
	f.Add("data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\ndata: [DONE]\n\n")
	f.Add(": parked\n\ndata: {\"error\":{\"message\":\"x\"}}\n\n")
	f.Add("data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"a\"}}]}\r\ndata: x\r\n\r\n")
	f.Add("data:\ndata:\n\n\n\ndata: [DONE]")
	f.Fuzz(func(t *testing.T, body string) {
		s := newStream(io.NopCloser(strings.NewReader(body)))
		for range len(body) + 2 {
			if _, err := s.Next(); err != nil {
				return
			}
		}
		t.Fatalf("more deltas than bytes in %q", body)
	})
}
