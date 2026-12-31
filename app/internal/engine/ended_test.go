// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package engine

import (
	"errors"
	"io"
	"strings"
	"testing"
)

func endOf(t *testing.T, last string) string {
	t.Helper()
	body := "data: {\"choices\":[{\"delta\":{\"content\":\"Hi\"}}]}\n\n" +
		"data: " + last + "\n\n" + "data: [DONE]\n\n"
	s := newStream(io.NopCloser(strings.NewReader(body)))
	for {
		if _, err := s.Next(); errors.Is(err, io.EOF) {
			return s.Ended()
		} else if err != nil {
			t.Fatal(err)
		}
	}
}

func TestStreamSaysHowACutOffAnswerEnded(t *testing.T) {
	cases := []struct{ name, last, want string }{
		{"length limit", `{"choices":[{"delta":{},"finish_reason":"length"}]}`, EndedLength},
		{"loop guard", `{"choices":[{"delta":{},"finish_reason":"length"}],"tona_stop":"loop"}`, EndedLoop},
		{"finished", `{"choices":[{"delta":{},"finish_reason":"stop"}]}`, ""},
		{"function calls", `{"choices":[{"delta":{},"finish_reason":"tool_calls"}]}`, ""},
		{"loop field without a length end", `{"choices":[{"delta":{},"finish_reason":"stop"}],"tona_stop":"loop"}`, ""},
		{"unknown value", `{"choices":[{"delta":{},"finish_reason":"length"}],"tona_stop":"other"}`, EndedLength},
	}
	for _, c := range cases {
		if got := endOf(t, c.last); got != c.want {
			t.Errorf("%s: ended %q, want %q", c.name, got, c.want)
		}
	}
}
