// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package engine

import (
	"errors"
	"io"
	"strings"
	"testing"
)

func usageOf(t *testing.T, last string) *Usage {
	t.Helper()
	body := "data: {\"choices\":[{\"delta\":{\"content\":\"Hi\"}}]}\n\n" + "data: " + last + "\n\n" + "data: [DONE]\n\n"
	s := newStream(io.NopCloser(strings.NewReader(body)))
	for {
		if _, err := s.Next(); errors.Is(err, io.EOF) {
			return s.Usage()
		} else if err != nil {
			t.Fatal(err)
		}
	}
}

func TestStreamReadsContextUseAndSpeed(t *testing.T) {
	got := usageOf(t, `{"choices":[{"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":1200,"completion_tokens":80},"timings":{"predicted_per_second":61.5}}`)
	if got == nil || got.Prompt != 1200 || got.Completion != 80 || got.PerSecond != 61.5 {
		t.Fatalf("usage %+v", got)
	}
	// No timings: the speed stays unknown, the tokens are kept
	got = usageOf(t, `{"choices":[{"delta":{}}],"usage":{"prompt_tokens":5,"completion_tokens":3}}`)
	if got == nil || got.Prompt != 5 || got.PerSecond != 0 {
		t.Fatalf("usage without timings %+v", got)
	}
	// Other servers send no numbers, or zeros: nothing is claimed
	if u := usageOf(t, `{"choices":[{"delta":{},"finish_reason":"stop"}]}`); u != nil {
		t.Fatalf("usage from nothing: %+v", u)
	}
	if u := usageOf(t, `{"choices":[],"usage":{"prompt_tokens":0,"completion_tokens":0}}`); u != nil {
		t.Fatalf("usage from zeros: %+v", u)
	}
}
